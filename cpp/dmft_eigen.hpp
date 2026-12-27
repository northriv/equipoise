// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// dmft_eigen.hpp — Multi-core C++20 + Eigen + kamestm/kamepoolalloc engine for:
//   1. Finite-Temperature Multi-Sector Spinful Fermion + Heisenberg-Exchange Green's Functions
//      (`solve_fermion_sector_greens_cpp`):
//      - Real-symmetric Kronecker `(N_up, N_dn)` Fock-sector representation (`double` arithmetic,
//        4x faster LAPACK/Eigen diagonalization and 2x lower RAM than complex128 Pauli matrices),
//        parallelized across all `(N_orb + 1)^2` conserved sectors via `parallel_for_std_threads`.
//      - Supports both exact multi-sector Lehmann (`method = "exact_sector_lehmann"`, `is_exact = true`)
//        and matrix-free deflated two-sector Finite-Temperature Lanczos (`method = "sector_ftlm"`,
//        `is_exact = false` with Leave-One-Out Jackknife 1-sigma error bars and Krylov truncation audit).
//      - Evaluates Matsubara `G_{ab}(i w_n; T)`, retarded `G^R_{ab}(w + i eta; T)`, imaginary-time
//        `G_{ab}(tau; T)`, occupancies `<n_{a,s}>_T`, double occupancies `<n_{a,up} n_{a,dn}>_T`,
//        partition-function thermodynamics (`ln Z`, `u`, `f`, `S`, `C_V`, `chi_tot^zz`), local
//        f-orbital Kubo susceptibility `chi_{f,loc}^{Kubo}(T)`, and 2-site bilayer-rung cluster
//        observables (`<S_0 . S_1>_T`, `<n_+>_T`, `<n_->_T`, `<Delta_perp^dag Delta_perp>_T`,
//        `chi_{pair,perp}^{Kubo}(T)`).
//   2. Analytic-Jacobian Multi-Start Levenberg-Marquardt Star-Bath Fitter (`fit_star_bath_cpp`) &
//      Full Single-Call Finite-Temperature ED-DMFT Loop (`run_ed_dmft_cpp`), comfortably solving
//      `n_bath = 6` (`4^7 = 16,384` states / iteration) in ~1 s.
//   3. Lock-free `kamestm` (`CampsFieldStmNode`) cooperative multi-point `(U, T, mu)` DMFT parameter
//      continuation (`scan_ed_dmft_stm_cpp`) warm-starting adjacent bath parameters `(eps_bath, V_bath)`.
#pragma once

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "kame_concurrency.hpp"

namespace equipoise {

namespace dmft_detail {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kMevToJ = 1.602176634e-22;
constexpr double kKbJPerK = 1.380649e-23;
constexpr double kNaPerMol = 6.02214076e23;
constexpr double kMubJPerT = 9.2740100783e-24;
constexpr double kKbMeVPerK = kKbJPerK / kMevToJ;
constexpr double kRGasJPerMolK = kNaPerMol * kKbJPerK;
constexpr double kChiIonMeVToEmuPerMol = kNaPerMol * (0.1 * (kMubJPerT * kMubJPerT) / kMevToJ);

using cd = std::complex<double>;

// Overflow- and cancellation-safe `(1 - exp(x)) / (-x)` for `x <= 0`, matching `single_ion._expm1c`:
// `x = -beta * |dE| <= 0`: returns `1` as `x -> 0`, `(1 - exp(x)) / (-x)` for `x < 0`.
inline double expm1c_neg(double neg_x) noexcept {
    if (neg_x >= -1.0e-9) {
        return 1.0 + 0.5 * neg_x + (neg_x * neg_x) / 6.0;
    }
    if (neg_x < -700.0) {
        return 1.0 / (-neg_x);
    }
    return -std::expm1(neg_x) / (-neg_x);
}

struct DmftSplitMix64 {
    uint64_t state;
    explicit DmftSplitMix64(uint64_t seed) noexcept : state(seed) {}
    inline uint64_t next_u64() noexcept {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    inline double next_uniform() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
    inline double next_uniform_range(double lo, double hi) noexcept {
        return lo + (hi - lo) * next_uniform();
    }
    inline double next_normal() noexcept {
        const double u1 = std::max(1.0e-300, next_uniform());
        const double u2 = next_uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * kPi * u2);
    }
};

struct HopBondCpp {
    int a = 0;
    int b = 0;
    double v_meV = 0.0;
};

struct HeisBondCpp {
    int a = 0;
    int b = 0;
    double j_meV = 0.0;
};

struct FermionClusterInputCpp {
    int n_orb = 1;
    std::vector<double> onsite_up_meV;     // [n_orb]
    std::vector<double> onsite_dn_meV;     // [n_orb]
    std::vector<double> hubbard_u_meV;     // [n_orb]
    std::vector<HopBondCpp> hop_up;        // +v * (c_{a,up}^dag c_{b,up} + h.c.)
    std::vector<HopBondCpp> hop_dn;        // +v * (c_{a,dn}^dag c_{b,dn} + h.c.)
    std::vector<HeisBondCpp> heis_bonds;   // +J * S_a . S_b
};

// Precomputed single-spin Fock sector tables for `N_s` particles on `n_orb` orbitals.
struct SpinSubSectorTable {
    int n_orb = 0;
    int n_part = 0;
    int dim = 0;
    std::vector<uint32_t> masks;       // sorted ascending bitmasks of popcount == n_part
    std::vector<int32_t> mask_to_idx;  // [1 << n_orb], -1 if not in sector

    // Sparse single-spin hopping transitions `(col -> row, val)` for `sum v_{ab} (c_a^dag c_b + h.c.)`
    std::vector<int32_t> hop_row;
    std::vector<int32_t> hop_col;
    std::vector<double> hop_val;
    std::vector<double> diag_1p;       // [dim] sum_{i in mask} onsite[i]
};

// Precomputed creation transitions `c_a^dag : SpinSubSector(n) -> SpinSubSector(n + 1)`:
// For each source index `s in 0..dim_src-1`, if bit `a` is 0 in `masks_src[s]`, maps to
// `dst_idx[s]` with fermionic Jordan-Wigner sign `sign_val[s] in {+1, -1}` (does NOT include `(-1)^{N_up}`!).
struct CreationMap1Spin {
    std::vector<int32_t> src_indices;
    std::vector<int32_t> dst_indices;
    std::vector<double> signs;
};

// Single-spin hop `c_a^dag c_b` (`a != b`) within the SAME `SpinSubSector(n)` (used for `S_a^+ S_b^-`):
struct IntraSpinTransfer {
    std::vector<int32_t> src_indices;
    std::vector<int32_t> dst_indices;
    std::vector<double> signs;  // <dst | c_a^dag c_b | src>
};

inline SpinSubSectorTable build_spin_subsector(
    int n_orb,
    int n_part,
    const std::vector<double>& onsite,
    const std::vector<HopBondCpp>& hops
) {
    SpinSubSectorTable tab;
    tab.n_orb = n_orb;
    tab.n_part = n_part;
    const uint32_t full = 1U << static_cast<unsigned>(n_orb);
    tab.mask_to_idx.assign(static_cast<std::size_t>(full), -1);
    for (uint32_t m = 0; m < full; ++m) {
        if (std::popcount(m) == n_part) {
            tab.mask_to_idx[m] = static_cast<int32_t>(tab.masks.size());
            tab.masks.push_back(m);
        }
    }
    tab.dim = static_cast<int>(tab.masks.size());
    tab.diag_1p.assign(static_cast<std::size_t>(tab.dim), 0.0);
    for (int idx = 0; idx < tab.dim; ++idx) {
        const uint32_t m = tab.masks[static_cast<std::size_t>(idx)];
        double e = 0.0;
        for (int i = 0; i < n_orb; ++i) {
            if ((m >> static_cast<unsigned>(i)) & 1U) {
                e += onsite[static_cast<std::size_t>(i)];
            }
        }
        tab.diag_1p[static_cast<std::size_t>(idx)] = e;
    }

    // Build hopping entries `v * (c_a^dag c_b + c_b^dag c_a)`
    for (const auto& hb : hops) {
        if (hb.a == hb.b || std::abs(hb.v_meV) <= 1.0e-15) continue;
        const int lo = std::min(hb.a, hb.b);
        const int hi = std::max(hb.a, hb.b);
        const uint32_t bit_a = 1U << static_cast<unsigned>(hb.a);
        const uint32_t bit_b = 1U << static_cast<unsigned>(hb.b);
        const uint32_t between_mask = ((1U << static_cast<unsigned>(hi)) - 1U) ^ ((1U << static_cast<unsigned>(lo + 1)) - 1U);
        for (int col = 0; col < tab.dim; ++col) {
            const uint32_t m = tab.masks[static_cast<std::size_t>(col)];
            const bool has_a = (m & bit_a) != 0U;
            const bool has_b = (m & bit_b) != 0U;
            if (has_a == has_b) continue;  // covers both c_a^dag c_b and c_b^dag c_a!
            const uint32_t m_dst = m ^ bit_a ^ bit_b;
            const int32_t row = tab.mask_to_idx[m_dst];
            const double sgn = (std::popcount(m & between_mask) & 1) ? -1.0 : +1.0;
            tab.hop_row.push_back(row);
            tab.hop_col.push_back(col);
            tab.hop_val.push_back(sgn * hb.v_meV);
        }
    }
    return tab;
}

inline CreationMap1Spin build_creation_map_1spin(
    const SpinSubSectorTable& src,
    const SpinSubSectorTable& dst,
    int orb
) {
    CreationMap1Spin cmap;
    const uint32_t bit = 1U << static_cast<unsigned>(orb);
    const uint32_t below = bit - 1U;
    for (int s = 0; s < src.dim; ++s) {
        const uint32_t m = src.masks[static_cast<std::size_t>(s)];
        if ((m & bit) != 0U) continue;
        const uint32_t m_new = m | bit;
        const int32_t d = dst.mask_to_idx[m_new];
        const double sgn = (std::popcount(m & below) & 1) ? -1.0 : +1.0;
        cmap.src_indices.push_back(s);
        cmap.dst_indices.push_back(d);
        cmap.signs.push_back(sgn);
    }
    return cmap;
}

// Matrix elements of `c_a^dag c_b` (`a != b`) within `sec`: annihilates `b`, creates `a`.
inline IntraSpinTransfer build_intraspin_transfer(const SpinSubSectorTable& sec, int a, int b) {
    IntraSpinTransfer tr;
    if (a == b) return tr;
    const uint32_t bit_a = 1U << static_cast<unsigned>(a);
    const uint32_t bit_b = 1U << static_cast<unsigned>(b);
    const int lo = std::min(a, b);
    const int hi = std::max(a, b);
    const uint32_t between_mask = ((1U << static_cast<unsigned>(hi)) - 1U) ^ ((1U << static_cast<unsigned>(lo + 1)) - 1U);
    for (int s = 0; s < sec.dim; ++s) {
        const uint32_t m = sec.masks[static_cast<std::size_t>(s)];
        if (((m & bit_b) == 0U) || ((m & bit_a) != 0U)) continue;
        const uint32_t m_dst = (m ^ bit_b) | bit_a;
        const int32_t d = sec.mask_to_idx[m_dst];
        // Sign of c_a^dag c_b |m>: removing bit_b gives (-1)^{pop(m < b)}, then inserting bit_a in (m ^ bit_b)
        // gives (-1)^{pop((m ^ bit_b) < a)}. Their product is simply (-1)^{popcount(m & between_mask)}!
        const double sgn = (std::popcount(m & between_mask) & 1) ? -1.0 : +1.0;
        tr.src_indices.push_back(s);
        tr.dst_indices.push_back(d);
        tr.signs.push_back(sgn);
    }
    return tr;
}

// Precompiled Kronecker sector data across all `(n_up, n_dn) in [0..n_orb]^2`.
struct CompiledKroneckerCluster {
    FermionClusterInputCpp model;
    std::vector<SpinSubSectorTable> up_tabs;  // [n_orb + 1]
    std::vector<SpinSubSectorTable> dn_tabs;  // [n_orb + 1]
    // creation_up[n_up][orb]: n_up -> n_up + 1 (for n_up = 0 .. n_orb - 1)
    std::vector<std::vector<CreationMap1Spin>> creation_up;
    std::vector<std::vector<CreationMap1Spin>> creation_dn;
    // Intra-spin transfers for Heisenberg exchange bonds: heis_xfers_up[bond_idx][n_up] for (a<-b and b<-a)
    struct HeisBondXfer {
        int a = 0;
        int b = 0;
        double j_meV = 0.0;
        std::vector<IntraSpinTransfer> up_a_from_b;  // [n_orb + 1] c_{a,up}^dag c_{b,up}
        std::vector<IntraSpinTransfer> dn_b_from_a;  // [n_orb + 1] c_{b,dn}^dag c_{a,dn}
    };
    std::vector<HeisBondXfer> heis_xfers;

    explicit CompiledKroneckerCluster(const FermionClusterInputCpp& m_in) : model(m_in) {
        const int n = model.n_orb;
        up_tabs.resize(static_cast<std::size_t>(n + 1));
        dn_tabs.resize(static_cast<std::size_t>(n + 1));
        for (int np = 0; np <= n; ++np) {
            up_tabs[static_cast<std::size_t>(np)] = build_spin_subsector(n, np, model.onsite_up_meV, model.hop_up);
            dn_tabs[static_cast<std::size_t>(np)] = build_spin_subsector(n, np, model.onsite_dn_meV, model.hop_dn);
        }
        creation_up.resize(static_cast<std::size_t>(n));
        creation_dn.resize(static_cast<std::size_t>(n));
        for (int np = 0; np < n; ++np) {
            creation_up[static_cast<std::size_t>(np)].resize(static_cast<std::size_t>(n));
            creation_dn[static_cast<std::size_t>(np)].resize(static_cast<std::size_t>(n));
            for (int orb = 0; orb < n; ++orb) {
                creation_up[static_cast<std::size_t>(np)][static_cast<std::size_t>(orb)] =
                    build_creation_map_1spin(up_tabs[static_cast<std::size_t>(np)], up_tabs[static_cast<std::size_t>(np + 1)], orb);
                creation_dn[static_cast<std::size_t>(np)][static_cast<std::size_t>(orb)] =
                    build_creation_map_1spin(dn_tabs[static_cast<std::size_t>(np)], dn_tabs[static_cast<std::size_t>(np + 1)], orb);
            }
        }
        for (const auto& hb : model.heis_bonds) {
            if (hb.a == hb.b || std::abs(hb.j_meV) <= 1.0e-15) continue;
            HeisBondXfer hx;
            hx.a = hb.a;
            hx.b = hb.b;
            hx.j_meV = hb.j_meV;
            hx.up_a_from_b.resize(static_cast<std::size_t>(n + 1));
            hx.dn_b_from_a.resize(static_cast<std::size_t>(n + 1));
            for (int np = 0; np <= n; ++np) {
                hx.up_a_from_b[static_cast<std::size_t>(np)] =
                    build_intraspin_transfer(up_tabs[static_cast<std::size_t>(np)], hb.a, hb.b);
                hx.dn_b_from_a[static_cast<std::size_t>(np)] =
                    build_intraspin_transfer(dn_tabs[static_cast<std::size_t>(np)], hb.b, hb.a);
            }
            heis_xfers.push_back(std::move(hx));
        }
    }

    int sector_index(int n_up, int n_dn) const noexcept {
        return n_up * (model.n_orb + 1) + n_dn;
    }

    int sector_dim(int n_up, int n_dn) const noexcept {
        return up_tabs[static_cast<std::size_t>(n_up)].dim * dn_tabs[static_cast<std::size_t>(n_dn)].dim;
    }

    // Matrix-free action `y = H_{(n_up, n_dn)} x` (`x, y` of length `d_up * d_dn`, row-major `(i_up, i_dn)`).
    void apply_sector_h(int n_up, int n_dn, const double* x, double* y) const noexcept {
        const auto& tu = up_tabs[static_cast<std::size_t>(n_up)];
        const auto& td = dn_tabs[static_cast<std::size_t>(n_dn)];
        const int du = tu.dim;
        const int dd = td.dim;
        const int n = model.n_orb;

        // 1. Diagonal: onsite_up + onsite_dn + Hubbard U + Heisenberg S_a^z S_b^z
        for (int iu = 0; iu < du; ++iu) {
            const uint32_t mu = tu.masks[static_cast<std::size_t>(iu)];
            const double eu = tu.diag_1p[static_cast<std::size_t>(iu)];
            double* y_row = y + static_cast<std::size_t>(iu * dd);
            const double* x_row = x + static_cast<std::size_t>(iu * dd);
            for (int id = 0; id < dd; ++id) {
                const uint32_t md = td.masks[static_cast<std::size_t>(id)];
                double diag = eu + td.diag_1p[static_cast<std::size_t>(id)];
                uint32_t doubly = mu & md;
                while (doubly != 0U) {
                    const int bit = std::countr_zero(doubly);
                    diag += model.hubbard_u_meV[static_cast<std::size_t>(bit)];
                    doubly &= (doubly - 1U);
                }
                for (const auto& hx : heis_xfers) {
                    const int nau = static_cast<int>((mu >> static_cast<unsigned>(hx.a)) & 1U);
                    const int nad = static_cast<int>((md >> static_cast<unsigned>(hx.a)) & 1U);
                    const int nbu = static_cast<int>((mu >> static_cast<unsigned>(hx.b)) & 1U);
                    const int nbd = static_cast<int>((md >> static_cast<unsigned>(hx.b)) & 1U);
                    const int sza2 = nau - nad;
                    const int szb2 = nbu - nbd;
                    diag += 0.25 * hx.j_meV * static_cast<double>(sza2 * szb2);
                }
                y_row[id] = diag * x_row[id];
            }
        }
        (void)n;

        // 2. Spin-up hopping: H_up (x) I_dn
        const std::size_t n_hu = tu.hop_row.size();
        for (std::size_t k = 0; k < n_hu; ++k) {
            const int ru = tu.hop_row[k];
            const int cu = tu.hop_col[k];
            const double v = tu.hop_val[k];
            double* y_r = y + static_cast<std::size_t>(ru * dd);
            const double* x_c = x + static_cast<std::size_t>(cu * dd);
            for (int id = 0; id < dd; ++id) {
                y_r[id] += v * x_c[id];
            }
        }

        // 3. Spin-down hopping: I_up (x) H_dn
        const std::size_t n_hd = td.hop_row.size();
        for (int iu = 0; iu < du; ++iu) {
            double* y_r = y + static_cast<std::size_t>(iu * dd);
            const double* x_r = x + static_cast<std::size_t>(iu * dd);
            for (std::size_t k = 0; k < n_hd; ++k) {
                y_r[td.hop_row[k]] += td.hop_val[k] * x_r[td.hop_col[k]];
            }
        }

        // 4. Heisenberg spin-flip: 0.5 * J * (S_a^+ S_b^- + S_a^- S_b^+)
        //    Recall S_a^+ S_b^- = -(c_{a,up}^dag c_{b,up}) (x) (c_{b,dn}^dag c_{a,dn})!
        for (const auto& hx : heis_xfers) {
            const auto& xu = hx.up_a_from_b[static_cast<std::size_t>(n_up)];
            const auto& xd = hx.dn_b_from_a[static_cast<std::size_t>(n_dn)];
            if (xu.src_indices.empty() || xd.src_indices.empty()) continue;
            const double coeff = -0.5 * hx.j_meV;
            for (std::size_t ku = 0; ku < xu.src_indices.size(); ++ku) {
                const int su = xu.src_indices[ku];
                const int ru = xu.dst_indices[ku];
                const double vu = coeff * xu.signs[ku];
                for (std::size_t kd = 0; kd < xd.src_indices.size(); ++kd) {
                    const int sd = xd.src_indices[kd];
                    const int rd = xd.dst_indices[kd];
                    const double v = vu * xd.signs[kd];
                    const int idx_dst = ru * dd + rd;
                    const int idx_src = su * dd + sd;
                    y[idx_dst] += v * x[idx_src];
                    y[idx_src] += v * x[idx_dst];  // Hermitian conjugate S_a^- S_b^+
                }
            }
        }
    }

    Eigen::MatrixXd build_dense_sector_h(int n_up, int n_dn) const {
        const auto& tu = up_tabs[static_cast<std::size_t>(n_up)];
        const auto& td = dn_tabs[static_cast<std::size_t>(n_dn)];
        const int du = tu.dim;
        const int dd = td.dim;
        const int dim = du * dd;
        Eigen::MatrixXd h = Eigen::MatrixXd::Zero(dim, dim);

        for (int iu = 0; iu < du; ++iu) {
            const uint32_t mu = tu.masks[static_cast<std::size_t>(iu)];
            const double eu = tu.diag_1p[static_cast<std::size_t>(iu)];
            for (int id = 0; id < dd; ++id) {
                const uint32_t md = td.masks[static_cast<std::size_t>(id)];
                double diag = eu + td.diag_1p[static_cast<std::size_t>(id)];
                uint32_t doubly = mu & md;
                while (doubly != 0U) {
                    const int bit = std::countr_zero(doubly);
                    diag += model.hubbard_u_meV[static_cast<std::size_t>(bit)];
                    doubly &= (doubly - 1U);
                }
                for (const auto& hx : heis_xfers) {
                    const int nau = static_cast<int>((mu >> static_cast<unsigned>(hx.a)) & 1U);
                    const int nad = static_cast<int>((md >> static_cast<unsigned>(hx.a)) & 1U);
                    const int nbu = static_cast<int>((mu >> static_cast<unsigned>(hx.b)) & 1U);
                    const int nbd = static_cast<int>((md >> static_cast<unsigned>(hx.b)) & 1U);
                    diag += 0.25 * hx.j_meV * static_cast<double>((nau - nad) * (nbu - nbd));
                }
                const int idx = iu * dd + id;
                h(idx, idx) = diag;
            }
        }

        for (std::size_t k = 0; k < tu.hop_row.size(); ++k) {
            const int ru = tu.hop_row[k];
            const int cu = tu.hop_col[k];
            const double v = tu.hop_val[k];
            for (int id = 0; id < dd; ++id) {
                h(ru * dd + id, cu * dd + id) += v;
            }
        }
        for (int iu = 0; iu < du; ++iu) {
            const int base = iu * dd;
            for (std::size_t k = 0; k < td.hop_row.size(); ++k) {
                h(base + td.hop_row[k], base + td.hop_col[k]) += td.hop_val[k];
            }
        }
        for (const auto& hx : heis_xfers) {
            const auto& xu = hx.up_a_from_b[static_cast<std::size_t>(n_up)];
            const auto& xd = hx.dn_b_from_a[static_cast<std::size_t>(n_dn)];
            if (xu.src_indices.empty() || xd.src_indices.empty()) continue;
            const double coeff = -0.5 * hx.j_meV;
            for (std::size_t ku = 0; ku < xu.src_indices.size(); ++ku) {
                const int su = xu.src_indices[ku];
                const int ru = xu.dst_indices[ku];
                const double vu = coeff * xu.signs[ku];
                for (std::size_t kd = 0; kd < xd.src_indices.size(); ++kd) {
                    const int sd = xd.src_indices[kd];
                    const int rd = xd.dst_indices[kd];
                    const double v = vu * xd.signs[kd];
                    const int idx_dst = ru * dd + rd;
                    const int idx_src = su * dd + sd;
                    h(idx_dst, idx_src) += v;
                    h(idx_src, idx_dst) += v;
                }
            }
        }
        return h;
    }

    // Applies `c_{orb, spin}^dag : H_{(n_up, n_dn)} -> H_{(n_up', n_dn')}` onto matrix `V_src` (`d_src x K`),
    // returning `W_dst` (`d_dst x K`).
    Eigen::MatrixXd apply_creation_to_cols(
        int n_up,
        int n_dn,
        int orb,
        bool is_up,
        const Eigen::MatrixXd& v_src
    ) const {
        const int k_cols = static_cast<int>(v_src.cols());
        if (is_up) {
            if (n_up >= model.n_orb) return Eigen::MatrixXd::Zero(0, k_cols);
            const int dd = dn_tabs[static_cast<std::size_t>(n_dn)].dim;
            const int du_dst = up_tabs[static_cast<std::size_t>(n_up + 1)].dim;
            Eigen::MatrixXd out = Eigen::MatrixXd::Zero(du_dst * dd, k_cols);
            const auto& cmap = creation_up[static_cast<std::size_t>(n_up)][static_cast<std::size_t>(orb)];
            for (std::size_t idx = 0; idx < cmap.src_indices.size(); ++idx) {
                const int su = cmap.src_indices[idx];
                const int du = cmap.dst_indices[idx];
                const double sgn = cmap.signs[idx];
                out.middleRows(du * dd, dd).noalias() += sgn * v_src.middleRows(su * dd, dd);
            }
            return out;
        } else {
            if (n_dn >= model.n_orb) return Eigen::MatrixXd::Zero(0, k_cols);
            const int du = up_tabs[static_cast<std::size_t>(n_up)].dim;
            const int dd_src = dn_tabs[static_cast<std::size_t>(n_dn)].dim;
            const int dd_dst = dn_tabs[static_cast<std::size_t>(n_dn + 1)].dim;
            Eigen::MatrixXd out = Eigen::MatrixXd::Zero(du * dd_dst, k_cols);
            const auto& cmap = creation_dn[static_cast<std::size_t>(n_dn)][static_cast<std::size_t>(orb)];
            const double parity_up = (n_up & 1) ? -1.0 : +1.0;
            for (int iu = 0; iu < du; ++iu) {
                const int src_base = iu * dd_src;
                const int dst_base = iu * dd_dst;
                for (std::size_t idx = 0; idx < cmap.src_indices.size(); ++idx) {
                    const int sd = cmap.src_indices[idx];
                    const int dd = cmap.dst_indices[idx];
                    const double sgn = parity_up * cmap.signs[idx];
                    out.row(dst_base + dd).noalias() += sgn * v_src.row(src_base + sd);
                }
            }
            return out;
        }
    }

    // Applies `c_{orb, spin} : H_{(n_up, n_dn)} -> H_{(n_up', n_dn')}` onto vector `v_src` (`d_src x 1`).
    Eigen::VectorXd apply_annihilation_to_vec(
        int n_up,
        int n_dn,
        int orb,
        bool is_up,
        const Eigen::VectorXd& v_src
    ) const {
        if (is_up) {
            if (n_up <= 0) return Eigen::VectorXd();
            const int dd = dn_tabs[static_cast<std::size_t>(n_dn)].dim;
            const int du_dst = up_tabs[static_cast<std::size_t>(n_up - 1)].dim;
            Eigen::VectorXd out = Eigen::VectorXd::Zero(du_dst * dd);
            // <s_dst | c_up | d_src> == <d_src | c_up^dag | s_dst>
            const auto& cmap = creation_up[static_cast<std::size_t>(n_up - 1)][static_cast<std::size_t>(orb)];
            for (std::size_t idx = 0; idx < cmap.src_indices.size(); ++idx) {
                const int su_dst = cmap.src_indices[idx];
                const int du_src = cmap.dst_indices[idx];
                const double sgn = cmap.signs[idx];
                out.segment(su_dst * dd, dd).noalias() += sgn * v_src.segment(du_src * dd, dd);
            }
            return out;
        } else {
            if (n_dn <= 0) return Eigen::VectorXd();
            const int du = up_tabs[static_cast<std::size_t>(n_up)].dim;
            const int dd_src = dn_tabs[static_cast<std::size_t>(n_dn)].dim;
            const int dd_dst = dn_tabs[static_cast<std::size_t>(n_dn - 1)].dim;
            Eigen::VectorXd out = Eigen::VectorXd::Zero(du * dd_dst);
            const auto& cmap = creation_dn[static_cast<std::size_t>(n_dn - 1)][static_cast<std::size_t>(orb)];
            const double parity_up = (n_up & 1) ? -1.0 : +1.0;
            for (int iu = 0; iu < du; ++iu) {
                const int src_base = iu * dd_src;
                const int dst_base = iu * dd_dst;
                for (std::size_t idx = 0; idx < cmap.src_indices.size(); ++idx) {
                    const int sd_dst = cmap.src_indices[idx];
                    const int dd_s = cmap.dst_indices[idx];
                    out(dst_base + sd_dst) += (parity_up * cmap.signs[idx]) * v_src(src_base + dd_s);
                }
            }
            return out;
        }
    }

    Eigen::VectorXd apply_creation_to_vec(
        int n_up,
        int n_dn,
        int orb,
        bool is_up,
        const Eigen::VectorXd& v_src
    ) const {
        if (is_up) {
            if (n_up >= model.n_orb) return Eigen::VectorXd();
            const int dd = dn_tabs[static_cast<std::size_t>(n_dn)].dim;
            const int du_dst = up_tabs[static_cast<std::size_t>(n_up + 1)].dim;
            Eigen::VectorXd out = Eigen::VectorXd::Zero(du_dst * dd);
            const auto& cmap = creation_up[static_cast<std::size_t>(n_up)][static_cast<std::size_t>(orb)];
            for (std::size_t idx = 0; idx < cmap.src_indices.size(); ++idx) {
                const int su = cmap.src_indices[idx];
                const int du = cmap.dst_indices[idx];
                out.segment(du * dd, dd).noalias() += cmap.signs[idx] * v_src.segment(su * dd, dd);
            }
            return out;
        } else {
            if (n_dn >= model.n_orb) return Eigen::VectorXd();
            const int du = up_tabs[static_cast<std::size_t>(n_up)].dim;
            const int dd_src = dn_tabs[static_cast<std::size_t>(n_dn)].dim;
            const int dd_dst = dn_tabs[static_cast<std::size_t>(n_dn + 1)].dim;
            Eigen::VectorXd out = Eigen::VectorXd::Zero(du * dd_dst);
            const auto& cmap = creation_dn[static_cast<std::size_t>(n_dn)][static_cast<std::size_t>(orb)];
            const double parity_up = (n_up & 1) ? -1.0 : +1.0;
            for (int iu = 0; iu < du; ++iu) {
                const int src_base = iu * dd_src;
                const int dst_base = iu * dd_dst;
                for (std::size_t idx = 0; idx < cmap.src_indices.size(); ++idx) {
                    const int sd = cmap.src_indices[idx];
                    const int dd = cmap.dst_indices[idx];
                    out(dst_base + dd) += (parity_up * cmap.signs[idx]) * v_src(src_base + sd);
                }
            }
            return out;
        }
    }

    // Applies bilayer rung singlet annihilation `Delta_perp = (1/sqrt(2)) (c_{0,up} c_{1,dn} - c_{0,dn} c_{1,up})`
    // from `(n_up, n_dn)` (`n_up >= 1, n_dn >= 1`) into `(n_up - 1, n_dn - 1)` onto columns `V_src` (`d_src x K`).
    Eigen::MatrixXd apply_bilayer_rung_pair_annihilation(
        int n_up,
        int n_dn,
        const Eigen::MatrixXd& v_src
    ) const {
        if (n_up < 1 || n_dn < 1 || model.n_orb < 2) {
            return Eigen::MatrixXd::Zero(0, v_src.cols());
        }
        // Term 1: c_{0,up} (c_{1,dn} V_src), Term 2: -c_{0,dn} (c_{1,up} V_src)
        const int k_cols = static_cast<int>(v_src.cols());
        const int du_dst = up_tabs[static_cast<std::size_t>(n_up - 1)].dim;
        const int dd_src = dn_tabs[static_cast<std::size_t>(n_dn)].dim;
        const int dd_dst = dn_tabs[static_cast<std::size_t>(n_dn - 1)].dim;
        Eigen::MatrixXd out = Eigen::MatrixXd::Zero(du_dst * dd_dst, k_cols);
        const double inv_rt2 = 1.0 / std::sqrt(2.0);
        // Remember: in Kronecker basis |mu_up> (x) |nu_dn>,
        // (c_{0,up} c_{1,dn} - c_{0,dn} c_{1,up}) = (-1)^{n_up} [ (c_{0,up}) (x) (c_{1,dn}) + (c_{1,up}) (x) (c_{0,dn}) ]!
        const double parity_up = ((n_up & 1) ? -1.0 : +1.0) * inv_rt2;

        const auto& cu0 = creation_up[static_cast<std::size_t>(n_up - 1)][0];
        const auto& cd1 = creation_dn[static_cast<std::size_t>(n_dn - 1)][1];
        for (std::size_t ku = 0; ku < cu0.src_indices.size(); ++ku) {
            const int su_dst = cu0.src_indices[ku];
            const int du_s = cu0.dst_indices[ku];
            const double s_u = parity_up * cu0.signs[ku];
            for (std::size_t kd = 0; kd < cd1.src_indices.size(); ++kd) {
                const int sd_dst = cd1.src_indices[kd];
                const int dd_s = cd1.dst_indices[kd];
                out.row(su_dst * dd_dst + sd_dst).noalias() += (s_u * cd1.signs[kd]) * v_src.row(du_s * dd_src + dd_s);
            }
        }
        const auto& cu1 = creation_up[static_cast<std::size_t>(n_up - 1)][1];
        const auto& cd0 = creation_dn[static_cast<std::size_t>(n_dn - 1)][0];
        for (std::size_t ku = 0; ku < cu1.src_indices.size(); ++ku) {
            const int su_dst = cu1.src_indices[ku];
            const int du_s = cu1.dst_indices[ku];
            const double s_u = parity_up * cu1.signs[ku];
            for (std::size_t kd = 0; kd < cd0.src_indices.size(); ++kd) {
                const int sd_dst = cd0.src_indices[kd];
                const int dd_s = cd0.dst_indices[kd];
                out.row(su_dst * dd_dst + sd_dst).noalias() += (s_u * cd0.signs[kd]) * v_src.row(du_s * dd_src + dd_s);
            }
        }
        return out;
    }
};

// Full-reorthogonalized real-symmetric Lanczos returning `(ritz_evals, ritz_vecs_in_ambient, first_col_weights)`.
inline void reorth_lanczos_real_sector(
    const CompiledKroneckerCluster& cluster,
    int n_up,
    int n_dn,
    const Eigen::VectorXd& start_vec,
    int max_steps,
    Eigen::VectorXd& evals_out,
    Eigen::MatrixXd& ritz_vecs_out
) {
    const int dim = static_cast<int>(start_vec.size());
    const double nrm0 = start_vec.norm();
    if (dim == 0 || nrm0 <= 1.0e-15 || max_steps <= 0) {
        evals_out.resize(0);
        ritz_vecs_out.resize(dim, 0);
        return;
    }
    const int m_max = std::min(dim, max_steps);
    Eigen::MatrixXd q_mat(dim, m_max);
    q_mat.col(0) = start_vec / nrm0;
    std::vector<double> alphas;
    std::vector<double> betas;
    alphas.reserve(static_cast<std::size_t>(m_max));
    betas.reserve(static_cast<std::size_t>(m_max));

    Eigen::VectorXd w(dim);
    int m_act = 0;
    for (int j = 0; j < m_max; ++j) {
        cluster.apply_sector_h(n_up, n_dn, q_mat.col(j).data(), w.data());
        if (j > 0) {
            w.noalias() -= betas[static_cast<std::size_t>(j - 1)] * q_mat.col(j - 1);
        }
        const double alpha = q_mat.col(j).dot(w);
        w.noalias() -= alpha * q_mat.col(j);
        // Two-pass Gram-Schmidt reorthogonalization
        for (int pass = 0; pass < 2 && j >= 0; ++pass) {
            Eigen::VectorXd ov = q_mat.leftCols(j + 1).transpose() * w;
            w.noalias() -= q_mat.leftCols(j + 1) * ov;
        }
        alphas.push_back(alpha);
        m_act = j + 1;
        const double beta = w.norm();
        if (j + 1 == m_max || beta <= 1.0e-12) {
            break;
        }
        betas.push_back(beta);
        q_mat.col(j + 1) = w / beta;
    }

    Eigen::MatrixXd t_mat = Eigen::MatrixXd::Zero(m_act, m_act);
    for (int j = 0; j < m_act; ++j) {
        t_mat(j, j) = alphas[static_cast<std::size_t>(j)];
        if (j + 1 < m_act) {
            t_mat(j, j + 1) = betas[static_cast<std::size_t>(j)];
            t_mat(j + 1, j) = betas[static_cast<std::size_t>(j)];
        }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(t_mat);
    evals_out = es.eigenvalues();
    ritz_vecs_out.noalias() = q_mat.leftCols(m_act) * es.eigenvectors();
}

// Deflates `k_deflate` lowest eigenpairs of `(n_up, n_dn)` via thick-restart Lanczos.
inline void deflate_lowest_eigenpairs_real(
    const CompiledKroneckerCluster& cluster,
    int n_up,
    int n_dn,
    int k_deflate,
    int krylov_dim,
    uint64_t seed,
    Eigen::VectorXd& evals_out,
    Eigen::MatrixXd& vecs_out
) {
    const int dim = cluster.sector_dim(n_up, n_dn);
    const int k_want = std::min(dim, std::max(0, k_deflate));
    if (k_want == 0) {
        evals_out.resize(0);
        vecs_out.resize(dim, 0);
        return;
    }
    if (dim <= std::max(64, 2 * k_want + 8)) {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(cluster.build_dense_sector_h(n_up, n_dn));
        evals_out = es.eigenvalues().head(k_want);
        vecs_out = es.eigenvectors().leftCols(k_want);
        return;
    }
    DmftSplitMix64 rng(seed);
    Eigen::VectorXd v0(dim);
    for (int i = 0; i < dim; ++i) v0(i) = rng.next_normal();
    const int m_kry = std::min(dim, std::max(krylov_dim, 3 * k_want + 12));
    Eigen::VectorXd ew;
    Eigen::MatrixXd rv;
    reorth_lanczos_real_sector(cluster, n_up, n_dn, v0, m_kry, ew, rv);
    const int got = std::min(k_want, static_cast<int>(ew.size()));
    evals_out = ew.head(got);
    vecs_out = rv.leftCols(got);
}

inline cd bethe_hilbert_transform_scalar(cd z, double d_bw) noexcept {
    if (d_bw <= 1.0e-15) return cd(1.0, 0.0) / z;
    cd s = std::sqrt(z * z - cd(d_bw * d_bw, 0.0));
    const double im_z = std::imag(z);
    if ((std::imag(s) * im_z < 0.0) || (std::abs(im_z) <= 1.0e-15 && std::real(s) * std::real(z) < 0.0)) {
        s = -s;
    }
    return cd(2.0, 0.0) / (z + s);
}

inline Eigen::VectorXcd star_hybridization_eval_cpp(
    const Eigen::VectorXd& wn,
    const Eigen::VectorXd& eps_bath,
    const Eigen::VectorXd& v_bath
) {
    const int n_iw = static_cast<int>(wn.size());
    const int nb = static_cast<int>(eps_bath.size());
    Eigen::VectorXcd out = Eigen::VectorXcd::Zero(n_iw);
    for (int k = 0; k < nb; ++k) {
        const double v2 = v_bath(k) * v_bath(k);
        const double ek = eps_bath(k);
        for (int n = 0; n < n_iw; ++n) {
            out(n) += v2 / cd(-ek, wn(n));
        }
    }
    return out;
}

struct BathFitResultCpp {
    Eigen::VectorXd eps_bath;
    Eigen::VectorXd v_bath;
    double best_cost = 0.0;
    double multistart_spread = 0.0;
};

// Analytic-Jacobian multi-start Levenberg-Marquardt star-bath fitter matching `dmft._fit_star_bath_multistart`.
inline BathFitResultCpp fit_star_bath_multistart_cpp(
    const Eigen::VectorXd& omegas_n_meV,
    const Eigen::VectorXcd& delta_target,
    int n_bath,
    double half_bandwidth_meV,
    bool enforce_ph_symmetry,
    double weight_power,
    const std::string& fit_target,
    double eps_imp_rel_meV,
    const Eigen::VectorXd* prev_eps,
    const Eigen::VectorXd* prev_v,
    int n_fit_matsubara,
    int n_multistart,
    int max_lm_iter,
    uint64_t seed
) {
    if (n_bath < 1) {
        throw std::invalid_argument("n_bath must be >= 1");
    }
    const int n_all = static_cast<int>(omegas_n_meV.size());
    const int n_fit = std::min(n_all, (n_fit_matsubara > 0) ? n_fit_matsubara : n_all);
    Eigen::VectorXd wn = omegas_n_meV.head(n_fit);
    Eigen::VectorXcd dt = delta_target.head(n_fit);
    const double d_scale = std::max(0.25, half_bandwidth_meV);

    BathFitResultCpp res;
    if (dt.cwiseAbs().maxCoeff() <= 1.0e-15) {
        res.eps_bath = Eigen::VectorXd::Zero(n_bath);
        res.v_bath = Eigen::VectorXd::Zero(n_bath);
        return res;
    }

    Eigen::VectorXd rw(n_fit);
    for (int i = 0; i < n_fit; ++i) {
        rw(i) = 1.0 / std::pow(std::max(1.0e-8, wn(i)), 0.5 * weight_power);
    }
    const bool use_g0 = (fit_target == "weiss_g0" || fit_target == "g0" || fit_target == "weiss");
    Eigen::VectorXcd g0_tgt(n_fit);
    if (use_g0) {
        for (int i = 0; i < n_fit; ++i) {
            g0_tgt(i) = cd(1.0, 0.0) / (cd(-eps_imp_rel_meV, wn(i)) - dt(i));
        }
    }

    const double m2_est = std::max(1.0e-4, -wn(n_fit - 1) * std::imag(dt(n_fit - 1)));
    const double v_rms = std::sqrt(m2_est / static_cast<double>(n_bath));
    const double inv_sqrt_n = 1.0 / std::sqrt(static_cast<double>(n_fit));
    DmftSplitMix64 rng(seed ^ 0x5A17B47F12349876ULL);

    std::vector<Eigen::VectorXd> seeds;
    const int n_pairs = n_bath / 2;
    const bool has_zero = (n_bath % 2) == 1;

    if (enforce_ph_symmetry) {
        const int n_par = 2 * n_pairs + (has_zero ? 1 : 0);
        if (prev_eps && prev_v && prev_eps->size() == n_bath && prev_v->size() == n_bath) {
            std::vector<int> idx_abs(static_cast<std::size_t>(n_bath));
            std::iota(idx_abs.begin(), idx_abs.end(), 0);
            std::sort(idx_abs.begin(), idx_abs.end(), [&](int a, int b) {
                return std::abs((*prev_eps)(a)) < std::abs((*prev_eps)(b));
            });
            Eigen::VectorXd th_p(n_par);
            int p_pos = 0;
            for (int k = (has_zero ? 1 : 0); k < n_bath && p_pos < n_pairs; k += 2) {
                th_p(p_pos) = std::abs((*prev_eps)(idx_abs[static_cast<std::size_t>(k)]));
                th_p(n_pairs + p_pos) = std::max(1.0e-3, std::abs((*prev_v)(idx_abs[static_cast<std::size_t>(k)])));
                ++p_pos;
            }
            if (has_zero) {
                th_p(2 * n_pairs) = std::max(1.0e-3, std::abs((*prev_v)(idx_abs[0])));
            }
            if (p_pos == n_pairs) seeds.push_back(th_p);
        }
        if (n_pairs > 0) {
            Eigen::VectorXd s_met(n_par), s_ins(n_par), s_lin(n_par);
            for (int r = 0; r < n_pairs; ++r) {
                const double frac = (n_pairs > 1) ? (static_cast<double>(r) / static_cast<double>(n_pairs - 1)) : 0.0;
                s_met(r) = (n_pairs > 1) ? (d_scale * 0.08 * std::pow(6.5, frac)) : (0.38 * d_scale);
                s_met(n_pairs + r) = v_rms;
                s_ins(r) = d_scale * (0.45 + 0.40 * frac);
                s_ins(n_pairs + r) = v_rms;
                s_lin(r) = d_scale * (static_cast<double>(r + 1) / static_cast<double>(n_pairs + 1));
                s_lin(n_pairs + r) = v_rms;
            }
            if (has_zero) {
                s_met(2 * n_pairs) = v_rms;
                s_ins(2 * n_pairs) = 0.02 * v_rms;
                s_lin(2 * n_pairs) = 0.7 * v_rms;
            }
            seeds.push_back(s_met);
            seeds.push_back(s_ins);
            seeds.push_back(s_lin);
        } else if (has_zero) {
            Eigen::VectorXd s0(1);
            s0(0) = v_rms;
            seeds.push_back(s0);
        }
        while (static_cast<int>(seeds.size()) < std::max(3, n_multistart)) {
            Eigen::VectorXd sr(n_par);
            std::vector<double> ep_r(static_cast<std::size_t>(n_pairs));
            for (int r = 0; r < n_pairs; ++r) ep_r[static_cast<std::size_t>(r)] = d_scale * rng.next_uniform_range(0.03, 0.95);
            std::sort(ep_r.begin(), ep_r.end());
            for (int r = 0; r < n_pairs; ++r) {
                sr(r) = ep_r[static_cast<std::size_t>(r)];
                sr(n_pairs + r) = v_rms * rng.next_uniform_range(0.35, 1.65);
            }
            if (has_zero) sr(2 * n_pairs) = v_rms * rng.next_uniform_range(0.1, 1.4);
            seeds.push_back(sr);
        }
    } else {
        const int n_par = 2 * n_bath;
        const double e_center = std::clamp(
            -std::real(dt(n_fit - 1)) * (wn(n_fit - 1) * wn(n_fit - 1)) / std::max(1.0e-6, m2_est),
            -2.5 * d_scale,
            +2.5 * d_scale
        );
        if (prev_eps && prev_v && prev_eps->size() == n_bath && prev_v->size() == n_bath) {
            Eigen::VectorXd sp(n_par);
            sp.head(n_bath) = *prev_eps;
            sp.tail(n_bath) = prev_v->cwiseAbs().cwiseMax(1.0e-3);
            seeds.push_back(sp);
        }
        if (n_bath == 1) {
            Eigen::VectorXd s1(2), s2(2);
            s1 << e_center, v_rms;
            s2 << 0.0, v_rms;
            seeds.push_back(s1);
            seeds.push_back(s2);
        } else {
            Eigen::VectorXd s_lin(n_par), s_nar(n_par), s_sym(n_par);
            for (int k = 0; k < n_bath; ++k) {
                const double u = -1.0 + 2.0 * static_cast<double>(k) / static_cast<double>(n_bath - 1);
                s_lin(k) = e_center + 0.65 * d_scale * u;
                s_nar(k) = e_center + 0.22 * d_scale * u;
                s_sym(k) = 0.75 * d_scale * u;
                s_lin(n_bath + k) = v_rms;
                s_nar(n_bath + k) = v_rms;
                s_sym(n_bath + k) = v_rms;
            }
            seeds.push_back(s_lin);
            seeds.push_back(s_nar);
            seeds.push_back(s_sym);
        }
        while (static_cast<int>(seeds.size()) < std::max(4, n_multistart)) {
            Eigen::VectorXd sr(n_par);
            std::vector<double> eb_r(static_cast<std::size_t>(n_bath));
            for (int k = 0; k < n_bath; ++k) eb_r[static_cast<std::size_t>(k)] = e_center + d_scale * rng.next_uniform_range(-0.95, 0.95);
            std::sort(eb_r.begin(), eb_r.end());
            for (int k = 0; k < n_bath; ++k) {
                sr(k) = eb_r[static_cast<std::size_t>(k)];
                sr(n_bath + k) = v_rms * rng.next_uniform_range(0.35, 1.65);
            }
            seeds.push_back(sr);
        }
    }

    auto eval_res_jac = [&](const Eigen::VectorXd& th, Eigen::VectorXd& r_vec, Eigen::MatrixXd& j_mat) {
        const int n_par = static_cast<int>(th.size());
        r_vec.resize(2 * n_fit);
        j_mat.setZero(2 * n_fit, n_par);

        if (enforce_ph_symmetry) {
            Eigen::VectorXd im_mod = Eigen::VectorXd::Zero(n_fit);
            Eigen::MatrixXd d_im = Eigen::MatrixXd::Zero(n_fit, n_par);
            for (int i = 0; i < n_fit; ++i) {
                const double w = wn(i);
                const double w2 = w * w;
                for (int r = 0; r < n_pairs; ++r) {
                    const double ep = th(r);
                    const double vp = th(n_pairs + r);
                    const double den = w2 + ep * ep;
                    im_mod(i) -= (2.0 * w * vp * vp) / den;
                    d_im(i, r) = (4.0 * w * vp * vp * ep) / (den * den);
                    d_im(i, n_pairs + r) = -(4.0 * w * vp) / den;
                }
                if (has_zero) {
                    const double v0 = th(2 * n_pairs);
                    im_mod(i) -= (v0 * v0) / w;
                    d_im(i, 2 * n_pairs) = -(2.0 * v0) / w;
                }
                const double sc = rw(i) * inv_sqrt_n;
                if (!use_g0) {
                    r_vec(i) = -std::real(dt(i)) * sc;
                    r_vec(n_fit + i) = (im_mod(i) - std::imag(dt(i))) * sc;
                    j_mat.row(n_fit + i) = d_im.row(i) * sc;
                } else {
                    const cd g0_m = cd(1.0, 0.0) / cd(-eps_imp_rel_meV, w - im_mod(i));
                    const cd diff = (g0_m - g0_tgt(i)) * sc;
                    const cd dg_dim = (g0_m * g0_m) * cd(0.0, sc);
                    r_vec(i) = std::real(diff);
                    r_vec(n_fit + i) = std::imag(diff);
                    j_mat.row(i) = std::real(dg_dim) * d_im.row(i);
                    j_mat.row(n_fit + i) = std::imag(dg_dim) * d_im.row(i);
                }
            }
        } else {
            for (int i = 0; i < n_fit; ++i) {
                const double w = wn(i);
                const double sc = rw(i) * inv_sqrt_n;
                cd d_mod(0.0, 0.0);
                Eigen::VectorXcd jc_row(n_par);
                for (int k = 0; k < n_bath; ++k) {
                    const double eb = th(k);
                    const double vb = th(n_bath + k);
                    const cd inv_d = cd(1.0, 0.0) / cd(-eb, w);
                    d_mod += (vb * vb) * inv_d;
                    jc_row(k) = (vb * vb) * (inv_d * inv_d);
                    jc_row(n_bath + k) = (2.0 * vb) * inv_d;
                }
                if (!use_g0) {
                    const cd diff = (d_mod - dt(i)) * sc;
                    r_vec(i) = std::real(diff);
                    r_vec(n_fit + i) = std::imag(diff);
                    for (int p = 0; p < n_par; ++p) {
                        j_mat(i, p) = std::real(jc_row(p)) * sc;
                        j_mat(n_fit + i, p) = std::imag(jc_row(p)) * sc;
                    }
                } else {
                    const cd g0_m = cd(1.0, 0.0) / (cd(-eps_imp_rel_meV, w) - d_mod);
                    const cd diff = (g0_m - g0_tgt(i)) * sc;
                    const cd mult = (g0_m * g0_m) * sc;
                    r_vec(i) = std::real(diff);
                    r_vec(n_fit + i) = std::imag(diff);
                    for (int p = 0; p < n_par; ++p) {
                        const cd jp = mult * jc_row(p);
                        j_mat(i, p) = std::real(jp);
                        j_mat(n_fit + i, p) = std::imag(jp);
                    }
                }
            }
        }
    };

    const double bound = std::max(6.0 * d_scale + 10.0, 6.0 * std::max(d_scale, std::sqrt(m2_est) + 1.0));
    if (!wn.allFinite() || !dt.allFinite() || !std::isfinite(d_scale) || !std::isfinite(weight_power)) {
        throw std::invalid_argument("fit_star_bath_multistart_cpp: non-finite input encountered.");
    }
    double best_cost = std::numeric_limits<double>::infinity();
    double max_cost = 0.0;
    Eigen::VectorXd best_th = seeds.front();

    Eigen::VectorXd r_vec, r_cand;
    Eigen::MatrixXd j_mat, j_cand;
    for (const auto& th0 : seeds) {
        Eigen::VectorXd th = th0;
        const int n_par = static_cast<int>(th.size());
        eval_res_jac(th, r_vec, j_mat);
        double cost = r_vec.squaredNorm();
        double lam = 1.0e-3;
        for (int it = 0; it < max_lm_iter; ++it) {
            Eigen::MatrixXd jtj = j_mat.transpose() * j_mat;
            Eigen::VectorXd g_vec = j_mat.transpose() * r_vec;
            if (g_vec.cwiseAbs().maxCoeff() <= 1.0e-12) break;
            Eigen::MatrixXd lhs = jtj;
            for (int p = 0; p < n_par; ++p) {
                lhs(p, p) += lam * std::max(1.0e-6, jtj(p, p)) + 1.0e-12;
            }
            Eigen::VectorXd step = -lhs.ldlt().solve(g_vec);
            if (!step.allFinite()) {
                lam *= 10.0;
                continue;
            }
            if (step.norm() <= 1.0e-12 * (1.0 + th.norm())) break;
            Eigen::VectorXd th_cand = (th + step).cwiseMax(-bound).cwiseMin(+bound);
            eval_res_jac(th_cand, r_cand, j_cand);
            const double c_cand = r_cand.squaredNorm();
            if (c_cand < cost) {
                const double rel_imp = (cost - c_cand) / std::max(1.0e-15, cost);
                th = std::move(th_cand);
                r_vec = std::move(r_cand);
                j_mat = std::move(j_cand);
                cost = c_cand;
                lam = std::max(1.0e-8, 0.35 * lam);
                if (rel_imp < 1.0e-11) break;
            } else {
                lam = std::min(1.0e8, 4.0 * lam);
            }
        }
        if (cost < best_cost) {
            best_cost = cost;
            best_th = th;
        }
        max_cost = std::max(max_cost, cost);
    }

    std::vector<std::pair<double, double>> pairs_ev;
    pairs_ev.reserve(static_cast<std::size_t>(n_bath));
    if (enforce_ph_symmetry) {
        for (int r = 0; r < n_pairs; ++r) {
            const double ep = std::abs(best_th(r));
            const double vp = std::abs(best_th(n_pairs + r));
            pairs_ev.emplace_back(-ep, vp);
            pairs_ev.emplace_back(+ep, vp);
        }
        if (has_zero) {
            pairs_ev.emplace_back(0.0, std::abs(best_th(2 * n_pairs)));
        }
    } else {
        for (int k = 0; k < n_bath; ++k) {
            pairs_ev.emplace_back(best_th(k), std::abs(best_th(n_bath + k)));
        }
    }
    std::stable_sort(pairs_ev.begin(), pairs_ev.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    res.eps_bath.resize(n_bath);
    res.v_bath.resize(n_bath);
    for (int k = 0; k < n_bath; ++k) {
        res.eps_bath(k) = pairs_ev[static_cast<std::size_t>(k)].first;
        res.v_bath(k) = pairs_ev[static_cast<std::size_t>(k)].second;
    }
    res.best_cost = best_cost;
    res.multistart_spread = (seeds.size() >= 2) ? (max_cost - best_cost) : 0.0;
    return res;
}

}  // namespace dmft_detail

struct FermionSectorGreensResultCpp {
    std::string method_used = "exact_sector_lehmann";
    bool is_exact = true;
    int n_orb = 1;
    int active_transition_blocks = 0;
    double global_ground_energy_meV = 0.0;
    double bandwidth_meV = 2.0;

    Eigen::VectorXd temperatures_K;                 // [n_T]
    Eigen::MatrixXd matsubara_omegas_meV;           // [n_T, n_iw]
    Eigen::VectorXd omegas_meV;                     // [n_w]
    double eta_broadening_meV = 0.08;
    Eigen::VectorXd tau_rel_grid;                   // [n_tau]

    std::vector<std::complex<double>> greens_matsubara;  // [n_T * n_iw * n_sel * n_sel]
    std::vector<std::complex<double>> greens_retarded;   // [n_T * n_w * n_sel * n_sel]
    std::vector<std::complex<double>> greens_tau;        // [n_T * n_tau * n_sel * n_sel]
    std::vector<double> greens_matsubara_err;            // [n_T * n_iw * n_sel * n_sel]
    std::vector<double> spectral_diag_err;               // [n_T * n_w * n_sel]

    Eigen::MatrixXd occupancies;                    // [n_T, n_sel] <n_{orb, spin}>_T
    Eigen::MatrixXd occupancies_opposite_spin;      // [n_T, n_sel] <n_{orb, -spin}>_T
    Eigen::MatrixXd double_occupancies;             // [n_T, n_sel] <n_{orb, up} n_{orb, dn}>_T

    // Grand-canonical thermodynamics & Kubo susceptibilities
    Eigen::VectorXd log_partition_function;         // [n_T]
    Eigen::VectorXd internal_energy_per_site_meV;   // [n_T]
    Eigen::VectorXd free_energy_per_site_meV;       // [n_T]
    Eigen::VectorXd entropy_J_per_mol_K;            // [n_T]
    Eigen::VectorXd specific_heat_J_per_mol_K;      // [n_T]
    Eigen::VectorXd chi_tot_zz_emu_per_mol;         // [n_T] total cluster+bath zz susceptibility (not divided by N_orb)
    Eigen::VectorXd chi_orb0_local_kubo_emu_per_mol;// [n_T] local orbital-0 Kubo zz spin susceptibility

    // Optional bilayer rung observables (orbitals 0 and 1 when `compute_bilayer_rung_obs == true`)
    Eigen::VectorXd rung_s0_dot_s1;                 // [n_T]
    Eigen::VectorXd rung_n_bonding;                 // [n_T]
    Eigen::VectorXd rung_n_antibonding;             // [n_T]
    Eigen::VectorXd rung_pair_weight_eq;            // [n_T]
    Eigen::VectorXd rung_chi_pair_kubo_per_meV;     // [n_T]
    Eigen::VectorXd rung_chi_spin_per_site_emu_per_mol; // [n_T] cluster-only rung spin Kubo chi per site

    double pole_sum_rule_max_abs_error = 0.0;
    double quadrature_sum_rule_max_abs_error = 0.0;
    double kms_tau_boundary_max_abs_error = 0.0;
    double matsubara_high_freq_tail_error = 0.0;
    double krylov_truncation_rel_audit = 0.0;
    double elapsed_s = 0.0;
};

inline FermionSectorGreensResultCpp solve_fermion_sector_greens_cpp(
    const dmft_detail::FermionClusterInputCpp& model_in,
    const Eigen::VectorXd& temperatures_K,
    const std::vector<int>& orbitals_sel,
    bool spin_is_up,
    const std::string& method_req,
    int n_matsubara,
    const Eigen::VectorXd& omegas_in,  // empty => auto grid
    double eta_broadening_meV,
    const Eigen::VectorXd& u_tau_in,
    bool compute_orb0_kubo_chi,
    bool compute_bilayer_rung_obs,
    int exact_max_total_dim = 65536,
    int exact_sector_dim_cutoff = 256,
    int krylov_dim = 40,
    int n_samples_per_sector = 10,
    int n_deflate = 4,
    uint64_t seed = 42ULL
) {
    using namespace dmft_detail;
    const auto t_start = std::chrono::steady_clock::now();
    const int n_orb = model_in.n_orb;
    if (n_orb < 1 || n_orb > 12) {
        throw std::invalid_argument("solve_fermion_sector_greens_cpp supports 1 <= n_orb <= 12");
    }
    const int n_t = static_cast<int>(temperatures_K.size());
    if (n_t < 1) {
        throw std::invalid_argument("temperatures_K must be non-empty");
    }
    const int n_sel = static_cast<int>(orbitals_sel.size());
    if (n_sel < 1) {
        throw std::invalid_argument("orbitals_sel must be non-empty");
    }
    const int n_iw = std::max(4, n_matsubara);
    const double eta = std::max(1.0e-5, eta_broadening_meV);
    const int n_tau = static_cast<int>(u_tau_in.size());

    Eigen::VectorXd kbt(n_t), betas(n_t);
    for (int ti = 0; ti < n_t; ++ti) {
        if (!(temperatures_K(ti) > 0.0)) {
            throw std::invalid_argument("temperatures_K must be strictly positive");
        }
        kbt(ti) = kKbMeVPerK * temperatures_K(ti);
        betas(ti) = 1.0 / kbt(ti);
    }

    CompiledKroneckerCluster cluster(model_in);
    const int n_sec_1d = n_orb + 1;
    const int n_sec = n_sec_1d * n_sec_1d;
    const uint64_t total_hilbert_dim = 1ULL << static_cast<unsigned>(2 * n_orb);

    bool use_exact = true;
    if (method_req == "exact_sector_lehmann" || method_req == "exact") {
        use_exact = true;
    } else if (method_req == "sector_ftlm" || method_req == "ftlm") {
        use_exact = false;
    } else if (method_req == "auto" || method_req.empty()) {
        use_exact = (total_hilbert_dim <= static_cast<uint64_t>(std::max(16, exact_max_total_dim)));
    } else {
        throw std::invalid_argument("Unsupported fermion sector Green's method: " + method_req);
    }

    FermionSectorGreensResultCpp out;
    out.method_used = use_exact ? "exact_sector_lehmann" : "sector_ftlm";
    out.is_exact = use_exact;
    out.n_orb = n_orb;
    out.temperatures_K = temperatures_K;
    out.eta_broadening_meV = eta;
    out.tau_rel_grid = u_tau_in;
    out.matsubara_omegas_meV.resize(n_t, n_iw);
    for (int ti = 0; ti < n_t; ++ti) {
        for (int n = 0; n < n_iw; ++n) {
            out.matsubara_omegas_meV(ti, n) = (2.0 * static_cast<double>(n) + 1.0) * kPi * kbt(ti);
        }
    }

    // -------------------------------------------------------------------------
    // Branch 1: Exact Multi-Sector Parallel Real-Symmetric Lehmann
    // -------------------------------------------------------------------------
    if (use_exact) {
        std::vector<Eigen::VectorXd> evals_sec(static_cast<std::size_t>(n_sec));
        std::vector<Eigen::MatrixXd> evecs_sec(static_cast<std::size_t>(n_sec));

        parallel_for_std_threads(n_sec, [&](int q_idx) {
            if (tls_stop_requested()) return;
            const int n_up = q_idx / n_sec_1d;
            const int n_dn = q_idx % n_sec_1d;
            const int dim = cluster.sector_dim(n_up, n_dn);
            if (dim == 1) {
                Eigen::MatrixXd h1 = cluster.build_dense_sector_h(n_up, n_dn);
                evals_sec[static_cast<std::size_t>(q_idx)] = Eigen::VectorXd::Constant(1, h1(0, 0));
                evecs_sec[static_cast<std::size_t>(q_idx)] = Eigen::MatrixXd::Ones(1, 1);
                return;
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(cluster.build_dense_sector_h(n_up, n_dn));
            evals_sec[static_cast<std::size_t>(q_idx)] = es.eigenvalues();
            evecs_sec[static_cast<std::size_t>(q_idx)] = es.eigenvectors();
        });
        {
            auto rh = current_thread_run_handle();
            if (rh && !rh->in_worker_pool()) rh->check_or_throw_stopped();
        }

        double e_min = std::numeric_limits<double>::infinity();
        double e_max = -std::numeric_limits<double>::infinity();
        for (int q = 0; q < n_sec; ++q) {
            const auto& ew = evals_sec[static_cast<std::size_t>(q)];
            if (ew.size() > 0) {
                e_min = std::min(e_min, ew(0));
                e_max = std::max(e_max, ew(ew.size() - 1));
            }
        }
        out.global_ground_energy_meV = e_min;
        out.bandwidth_meV = std::max(2.0, e_max - e_min);
        if (omegas_in.size() > 0) {
            out.omegas_meV = omegas_in;
        } else {
            const double w_lim = 1.2 * out.bandwidth_meV + 6.0 * eta;
            out.omegas_meV = Eigen::VectorXd::LinSpaced(401, -w_lim, +w_lim);
        }
        const int n_w = static_cast<int>(out.omegas_meV.size());

        // Partition function & exact grand-canonical thermodynamics
        Eigen::MatrixXd log_z_sec(n_t, n_sec);
        for (int q = 0; q < n_sec; ++q) {
            const Eigen::VectorXd de = evals_sec[static_cast<std::size_t>(q)].array() - e_min;
            for (int ti = 0; ti < n_t; ++ti) {
                const Eigen::VectorXd bw = -betas(ti) * de;
                const double sh = bw.maxCoeff();
                log_z_sec(ti, q) = sh + std::log((bw.array() - sh).exp().sum());
            }
        }
        Eigen::VectorXd log_z_rel(n_t);
        out.log_partition_function.resize(n_t);
        out.internal_energy_per_site_meV.resize(n_t);
        out.free_energy_per_site_meV.resize(n_t);
        out.entropy_J_per_mol_K.resize(n_t);
        out.specific_heat_J_per_mol_K.resize(n_t);
        out.chi_tot_zz_emu_per_mol.resize(n_t);

        for (int ti = 0; ti < n_t; ++ti) {
            const double max_lz = log_z_sec.row(ti).maxCoeff();
            log_z_rel(ti) = max_lz + std::log((log_z_sec.row(ti).array() - max_lz).exp().sum());
            // Match Python SectorThermalResult convention: log Z shifted relative to global ground energy E_0.
            out.log_partition_function(ti) = log_z_rel(ti);

            double e1 = 0.0, e2 = 0.0, mz1 = 0.0, mz2 = 0.0;
            for (int q = 0; q < n_sec; ++q) {
                const int n_up = q / n_sec_1d;
                const int n_dn = q % n_sec_1d;
                const double mz_q = static_cast<double>(n_up - n_dn);  // g = 2 => M_z = N_up - N_dn
                const Eigen::VectorXd de = evals_sec[static_cast<std::size_t>(q)].array() - e_min;
                const Eigen::VectorXd p_q = (-betas(ti) * de.array() - log_z_rel(ti)).exp();
                const double p_sum = p_q.sum();
                e1 += p_q.dot(de);
                e2 += p_q.dot(de.cwiseProduct(de));
                mz1 += mz_q * p_sum;
                mz2 += (mz_q * mz_q) * p_sum;
            }
            const double var_e = std::max(0.0, e2 - e1 * e1);
            const double var_mz = std::max(0.0, mz2 - mz1 * mz1);
            const double inv_n = 1.0 / static_cast<double>(n_orb);
            out.internal_energy_per_site_meV(ti) = (e_min + e1) * inv_n;
            out.free_energy_per_site_meV(ti) = (e_min - log_z_rel(ti) / betas(ti)) * inv_n;
            out.entropy_J_per_mol_K(ti) = kRGasJPerMolK * (betas(ti) * e1 + log_z_rel(ti)) * inv_n;
            out.specific_heat_J_per_mol_K(ti) = kRGasJPerMolK * (betas(ti) * betas(ti) * var_e) * inv_n;
            out.chi_tot_zz_emu_per_mol(ti) = kChiIonMeVToEmuPerMol * betas(ti) * var_mz;
        }

        // Occupancies (<n_{orb, spin}>, <n_{orb, -spin}>, <n_{orb, up} n_{orb, dn}>)
        out.occupancies = Eigen::MatrixXd::Zero(n_t, n_sel);
        out.occupancies_opposite_spin = Eigen::MatrixXd::Zero(n_t, n_sel);
        out.double_occupancies = Eigen::MatrixXd::Zero(n_t, n_sel);

        for (int q = 0; q < n_sec; ++q) {
            const int n_up = q / n_sec_1d;
            const int n_dn = q % n_sec_1d;
            const auto& tu = cluster.up_tabs[static_cast<std::size_t>(n_up)];
            const auto& td = cluster.dn_tabs[static_cast<std::size_t>(n_dn)];
            const int du = tu.dim;
            const int dd = td.dim;
            const Eigen::MatrixXd& ev = evecs_sec[static_cast<std::size_t>(q)];
            const Eigen::VectorXd de = evals_sec[static_cast<std::size_t>(q)].array() - e_min;

            Eigen::MatrixXd p_by_t(ev.cols(), n_t);
            for (int ti = 0; ti < n_t; ++ti) {
                p_by_t.col(ti) = (-betas(ti) * de.array() - log_z_rel(ti)).exp().matrix();
            }
            // prob_basis[idx, ti] = sum_m ev(idx, m)^2 * p_m(ti)
            const Eigen::MatrixXd prob_basis = ev.cwiseAbs2() * p_by_t;  // (dim, n_t)

            for (int io = 0; io < n_sel; ++io) {
                const uint32_t bit = 1U << static_cast<unsigned>(orbitals_sel[static_cast<std::size_t>(io)]);
                for (int iu = 0; iu < du; ++iu) {
                    const bool hu = (tu.masks[static_cast<std::size_t>(iu)] & bit) != 0U;
                    for (int id = 0; id < dd; ++id) {
                        const bool hd = (td.masks[static_cast<std::size_t>(id)] & bit) != 0U;
                        if (!hu && !hd) continue;
                        const int row = iu * dd + id;
                        const bool h_sp = spin_is_up ? hu : hd;
                        const bool h_opp = spin_is_up ? hd : hu;
                        for (int ti = 0; ti < n_t; ++ti) {
                            const double pr = prob_basis(row, ti);
                            if (h_sp) out.occupancies(ti, io) += pr;
                            if (h_opp) out.occupancies_opposite_spin(ti, io) += pr;
                            if (hu && hd) out.double_occupancies(ti, io) += pr;
                        }
                    }
                }
            }
        }

        // Parallel Lehmann Green's function evaluation across all source sectors `(n_up, n_dn)`
        const std::size_t g_iw_sz = static_cast<std::size_t>(n_t * n_iw * n_sel * n_sel);
        const std::size_t g_ret_sz = static_cast<std::size_t>(n_t * n_w * n_sel * n_sel);
        const std::size_t g_tau_sz = static_cast<std::size_t>(n_t * n_tau * n_sel * n_sel);
        const std::size_t pw_sz = static_cast<std::size_t>(n_t * n_sel * n_sel);

        out.greens_matsubara.assign(g_iw_sz, cd(0.0, 0.0));
        out.greens_retarded.assign(g_ret_sz, cd(0.0, 0.0));
        out.greens_tau.assign(g_tau_sz, cd(0.0, 0.0));
        out.greens_matsubara_err.assign(g_iw_sz, 0.0);
        out.spectral_diag_err.assign(static_cast<std::size_t>(n_t * n_w * n_sel), 0.0);

        std::vector<int> valid_srcs;
        for (int q = 0; q < n_sec; ++q) {
            const int n_up = q / n_sec_1d;
            const int n_dn = q % n_sec_1d;
            if ((spin_is_up && n_up < n_orb) || (!spin_is_up && n_dn < n_orb)) {
                valid_srcs.push_back(q);
            }
        }
        out.active_transition_blocks = static_cast<int>(valid_srcs.size());

        std::mutex accum_mtx;
        std::vector<double> pole_weights_re(pw_sz, 0.0);

        parallel_for_std_threads(static_cast<int>(valid_srcs.size()), [&](int v_i) {
            if (tls_stop_requested()) return;
            const int sq = valid_srcs[static_cast<std::size_t>(v_i)];
            const int n_up = sq / n_sec_1d;
            const int n_dn = sq % n_sec_1d;
            const int dq = spin_is_up ? cluster.sector_index(n_up + 1, n_dn) : cluster.sector_index(n_up, n_dn + 1);

            const Eigen::VectorXd de_s = evals_sec[static_cast<std::size_t>(sq)].array() - e_min;
            const Eigen::VectorXd de_d = evals_sec[static_cast<std::size_t>(dq)].array() - e_min;
            const Eigen::MatrixXd& ev_s = evecs_sec[static_cast<std::size_t>(sq)];
            const Eigen::MatrixXd& ev_d = evecs_sec[static_cast<std::size_t>(dq)];
            const int ds = static_cast<int>(de_s.size());
            const int dd = static_cast<int>(de_d.size());

            // Quick Boltzmann cutoff check before matrix multiplies
            double max_th = 0.0;
            for (int ti = 0; ti < n_t; ++ti) {
                max_th = std::max(max_th, std::exp(-betas(ti) * de_s(0) - log_z_rel(ti)) + std::exp(-betas(ti) * de_d(0) - log_z_rel(ti)));
            }
            if (max_th <= 1.0e-19) return;

            std::vector<Eigen::MatrixXd> m_eig(static_cast<std::size_t>(n_sel));
            for (int b_i = 0; b_i < n_sel; ++b_i) {
                Eigen::MatrixXd c_evs = cluster.apply_creation_to_cols(
                    n_up, n_dn, orbitals_sel[static_cast<std::size_t>(b_i)], spin_is_up, ev_s
                );
                m_eig[static_cast<std::size_t>(b_i)].noalias() = ev_d.transpose() * c_evs;  // (dd, ds)
            }

            std::vector<cd> loc_giw(g_iw_sz, cd(0.0, 0.0));
            std::vector<cd> loc_gret(g_ret_sz, cd(0.0, 0.0));
            std::vector<cd> loc_gtau(g_tau_sz, cd(0.0, 0.0));
            std::vector<double> loc_pw(pw_sz, 0.0);

            std::vector<double> poles_nz;
            std::vector<double> th_nz;
            std::vector<double> des_nz;
            std::vector<double> ded_nz;
            std::vector<int> flat_idx_nz;

            for (int ti = 0; ti < n_t; ++ti) {
                const double beta = betas(ti);
                const Eigen::VectorXd ps = (-beta * de_s.array() - log_z_rel(ti)).exp();
                const Eigen::VectorXd pd = (-beta * de_d.array() - log_z_rel(ti)).exp();

                poles_nz.clear();
                th_nz.clear();
                des_nz.clear();
                ded_nz.clear();
                flat_idx_nz.clear();
                for (int n = 0; n < dd; ++n) {
                    const double pd_n = pd(n);
                    const double ed_n = de_d(n);
                    for (int m = 0; m < ds; ++m) {
                        const double th = pd_n + ps(m);
                        if (th > 1.0e-18) {
                            poles_nz.push_back(ed_n - de_s(m));
                            th_nz.push_back(th);
                            des_nz.push_back(de_s(m));
                            ded_nz.push_back(ed_n);
                            // Eigen MatrixXd is column-major: element (n, m) is at m * dd + n
                            flat_idx_nz.push_back(m * dd + n);
                        }
                    }
                }
                const int n_p = static_cast<int>(poles_nz.size());
                if (n_p == 0) continue;

                Eigen::Map<const Eigen::VectorXd> p_vec(poles_nz.data(), n_p);
                Eigen::Map<const Eigen::VectorXd> th_vec(th_nz.data(), n_p);

                // Precompute frequency and tau kernels (`n_iw x n_p`, `n_w x n_p`, `n_tau x n_p`)
                Eigen::MatrixXcd kern_iw(n_iw, n_p);
                for (int p = 0; p < n_p; ++p) {
                    const double pl = p_vec(p);
                    for (int iw_i = 0; iw_i < n_iw; ++iw_i) {
                        kern_iw(iw_i, p) = cd(1.0, 0.0) / cd(-pl, out.matsubara_omegas_meV(ti, iw_i));
                    }
                }
                Eigen::MatrixXcd kern_ret(n_w, n_p);
                for (int p = 0; p < n_p; ++p) {
                    const double pl = p_vec(p);
                    for (int w_i = 0; w_i < n_w; ++w_i) {
                        kern_ret(w_i, p) = cd(1.0, 0.0) / cd(out.omegas_meV(w_i) - pl, eta);
                    }
                }
                Eigen::MatrixXd kern_tau(n_tau, n_p);
                for (int p = 0; p < n_p; ++p) {
                    const double es_p = des_nz[static_cast<std::size_t>(p)];
                    const double ed_p = ded_nz[static_cast<std::size_t>(p)];
                    for (int tau_i = 0; tau_i < n_tau; ++tau_i) {
                        const double u = u_tau_in(tau_i);
                        const double arg = std::max(-700.0, -beta * ((1.0 - u) * es_p + u * ed_p) - log_z_rel(ti));
                        kern_tau(tau_i, p) = -std::exp(arg);
                    }
                }

                Eigen::VectorXd mel(n_p), wt(n_p);
                for (int a_i = 0; a_i < n_sel; ++a_i) {
                    const double* ma_ptr = m_eig[static_cast<std::size_t>(a_i)].data();
                    for (int b_i = 0; b_i < n_sel; ++b_i) {
                        const double* mb_ptr = m_eig[static_cast<std::size_t>(b_i)].data();
                        for (int p = 0; p < n_p; ++p) {
                            const int fidx = flat_idx_nz[static_cast<std::size_t>(p)];
                            mel(p) = ma_ptr[fidx] * mb_ptr[fidx];
                            wt(p) = th_vec(p) * mel(p);
                        }
                        loc_pw[static_cast<std::size_t>((ti * n_sel + a_i) * n_sel + b_i)] += wt.sum();
                        const Eigen::VectorXcd giw_ab = kern_iw * wt.cast<cd>();
                        const Eigen::VectorXcd gret_ab = kern_ret * wt.cast<cd>();
                        const Eigen::VectorXd gtau_ab = kern_tau * mel;

                        const std::size_t ab_off = static_cast<std::size_t>(a_i * n_sel + b_i);
                        const std::size_t stride_ab = static_cast<std::size_t>(n_sel * n_sel);
                        for (int iw_i = 0; iw_i < n_iw; ++iw_i) {
                            loc_giw[(static_cast<std::size_t>(ti * n_iw + iw_i)) * stride_ab + ab_off] += giw_ab(iw_i);
                        }
                        for (int w_i = 0; w_i < n_w; ++w_i) {
                            loc_gret[(static_cast<std::size_t>(ti * n_w + w_i)) * stride_ab + ab_off] += gret_ab(w_i);
                        }
                        for (int tau_i = 0; tau_i < n_tau; ++tau_i) {
                            loc_gtau[(static_cast<std::size_t>(ti * n_tau + tau_i)) * stride_ab + ab_off] += cd(gtau_ab(tau_i), 0.0);
                        }
                    }
                }
            }

            std::lock_guard<std::mutex> lk(accum_mtx);
            for (std::size_t i = 0; i < g_iw_sz; ++i) out.greens_matsubara[i] += loc_giw[i];
            for (std::size_t i = 0; i < g_ret_sz; ++i) out.greens_retarded[i] += loc_gret[i];
            for (std::size_t i = 0; i < g_tau_sz; ++i) out.greens_tau[i] += loc_gtau[i];
            for (std::size_t i = 0; i < pw_sz; ++i) pole_weights_re[i] += loc_pw[i];
        });

        // Optional local orbital-0 Kubo spin susceptibility `chi_{f,loc}^{Kubo}(T)` (`M_{0,z} = n_{0,up} - n_{0,dn}`)
        out.chi_orb0_local_kubo_emu_per_mol = Eigen::VectorXd::Constant(n_t, std::numeric_limits<double>::quiet_NaN());
        if (compute_orb0_kubo_chi) {
            std::vector<Eigen::MatrixXd> m0z_eig(static_cast<std::size_t>(n_sec));
            parallel_for_std_threads(n_sec, [&](int q) {
                const int n_up = q / n_sec_1d;
                const int n_dn = q % n_sec_1d;
                const auto& tu = cluster.up_tabs[static_cast<std::size_t>(n_up)];
                const auto& td = cluster.dn_tabs[static_cast<std::size_t>(n_dn)];
                const int du = tu.dim;
                const int dd = td.dim;
                Eigen::VectorXd m0_diag(du * dd);
                for (int iu = 0; iu < du; ++iu) {
                    const int nu = static_cast<int>(tu.masks[static_cast<std::size_t>(iu)] & 1U);
                    for (int id = 0; id < dd; ++id) {
                        const int nd = static_cast<int>(td.masks[static_cast<std::size_t>(id)] & 1U);
                        m0_diag(iu * dd + id) = static_cast<double>(nu - nd);
                    }
                }
                const Eigen::MatrixXd& ev = evecs_sec[static_cast<std::size_t>(q)];
                m0z_eig[static_cast<std::size_t>(q)].noalias() = ev.transpose() * (m0_diag.asDiagonal() * ev);
            });

            for (int ti = 0; ti < n_t; ++ti) {
                const double beta = betas(ti);
                double m0_mean = 0.0;
                for (int q = 0; q < n_sec; ++q) {
                    const Eigen::VectorXd de = evals_sec[static_cast<std::size_t>(q)].array() - e_min;
                    const Eigen::VectorXd pq = (-beta * de.array() - log_z_rel(ti)).exp();
                    m0_mean += pq.dot(m0z_eig[static_cast<std::size_t>(q)].diagonal());
                }
                double kubo_ion = 0.0;
                for (int q = 0; q < n_sec; ++q) {
                    const Eigen::VectorXd de = evals_sec[static_cast<std::size_t>(q)].array() - e_min;
                    if (std::exp(-beta * de(0) - log_z_rel(ti)) <= 1.0e-30) continue;
                    const Eigen::MatrixXd& me = m0z_eig[static_cast<std::size_t>(q)];
                    const int d = static_cast<int>(de.size());
                    for (int m = 0; m < d; ++m) {
                        for (int n = 0; n < d; ++n) {
                            const double val = (m == n) ? (me(n, m) - m0_mean) : me(n, m);
                            const double mod2 = val * val;
                            if (mod2 <= 1.0e-30) continue;
                            const double emin_pair = std::min(de(n), de(m));
                            const double adiff = std::abs(de(n) - de(m));
                            kubo_ion += mod2 * std::exp(-beta * emin_pair - log_z_rel(ti)) * beta * expm1c_neg(-beta * adiff);
                        }
                    }
                }
                out.chi_orb0_local_kubo_emu_per_mol(ti) = kChiIonMeVToEmuPerMol * kubo_ion;
            }
        }

        // Optional bilayer-rung cluster observables (orbitals 0 and 1)
        if (compute_bilayer_rung_obs && n_orb >= 2) {
            out.rung_s0_dot_s1 = Eigen::VectorXd::Zero(n_t);
            out.rung_n_bonding = Eigen::VectorXd::Zero(n_t);
            out.rung_n_antibonding = Eigen::VectorXd::Zero(n_t);
            out.rung_pair_weight_eq = Eigen::VectorXd::Zero(n_t);
            out.rung_chi_pair_kubo_per_meV = Eigen::VectorXd::Zero(n_t);
            out.rung_chi_spin_per_site_emu_per_mol = Eigen::VectorXd::Zero(n_t);
            Eigen::VectorXd rung_mz_mean = Eigen::VectorXd::Zero(n_t);
            Eigen::VectorXd rung_mz_kubo_raw = Eigen::VectorXd::Zero(n_t);

            std::vector<IntraSpinTransfer> xfer_01_up(static_cast<std::size_t>(n_orb + 1));
            std::vector<IntraSpinTransfer> xfer_10_dn(static_cast<std::size_t>(n_orb + 1));
            std::vector<IntraSpinTransfer> xfer_01_dn(static_cast<std::size_t>(n_orb + 1));
            for (int np = 0; np <= n_orb; ++np) {
                xfer_01_up[static_cast<std::size_t>(np)] = build_intraspin_transfer(cluster.up_tabs[static_cast<std::size_t>(np)], 0, 1);
                xfer_10_dn[static_cast<std::size_t>(np)] = build_intraspin_transfer(cluster.dn_tabs[static_cast<std::size_t>(np)], 1, 0);
                xfer_01_dn[static_cast<std::size_t>(np)] = build_intraspin_transfer(cluster.dn_tabs[static_cast<std::size_t>(np)], 0, 1);
            }

            for (int q = 0; q < n_sec; ++q) {
                const int n_up = q / n_sec_1d;
                const int n_dn = q % n_sec_1d;
                const auto& tu = cluster.up_tabs[static_cast<std::size_t>(n_up)];
                const auto& td = cluster.dn_tabs[static_cast<std::size_t>(n_dn)];
                const int du = tu.dim;
                const int dd = td.dim;
                const Eigen::VectorXd de = evals_sec[static_cast<std::size_t>(q)].array() - e_min;
                const Eigen::MatrixXd& ev = evecs_sec[static_cast<std::size_t>(q)];
                const int dim_q = static_cast<int>(de.size());

                Eigen::MatrixXd p_by_t(dim_q, n_t);
                double max_p = 0.0;
                for (int ti = 0; ti < n_t; ++ti) {
                    p_by_t.col(ti) = (-betas(ti) * de.array() - log_z_rel(ti)).exp().matrix();
                    max_p = std::max(max_p, p_by_t(0, ti));
                }

                // Check destination sector weight for pair annihilation (n_up, n_dn) -> (n_up - 1, n_dn - 1)
                double max_p_dst = 0.0;
                if (n_up >= 1 && n_dn >= 1) {
                    const int dq_pair_chk = cluster.sector_index(n_up - 1, n_dn - 1);
                    const double de_dst0 = evals_sec[static_cast<std::size_t>(dq_pair_chk)](0) - e_min;
                    for (int ti = 0; ti < n_t; ++ti) {
                        max_p_dst = std::max(max_p_dst, std::exp(-betas(ti) * de_dst0 - log_z_rel(ti)));
                    }
                }
                if (max_p <= 1.0e-20 && max_p_dst <= 1.0e-20) continue;

                if (max_p > 1.0e-20) {
                    const Eigen::MatrixXd prob_basis = ev.cwiseAbs2() * p_by_t;
                    Eigen::VectorXd n01_sum = Eigen::VectorXd::Zero(n_t);
                    Eigen::VectorXd m_rung_diag(dim_q);
                    for (int iu = 0; iu < du; ++iu) {
                        const uint32_t mu = tu.masks[static_cast<std::size_t>(iu)];
                        const int n0u = static_cast<int>(mu & 1U);
                        const int n1u = static_cast<int>((mu >> 1U) & 1U);
                        for (int id = 0; id < dd; ++id) {
                            const uint32_t md = td.masks[static_cast<std::size_t>(id)];
                            const int n0d = static_cast<int>(md & 1U);
                            const int n1d = static_cast<int>((md >> 1U) & 1U);
                            const double sz01 = 0.25 * static_cast<double>((n0u - n0d) * (n1u - n1d));
                            const double ntot = static_cast<double>(n0u + n0d + n1u + n1d);
                            const double mr = static_cast<double>((n0u - n0d) + (n1u - n1d));
                            const int row = iu * dd + id;
                            m_rung_diag(row) = mr;
                            for (int ti = 0; ti < n_t; ++ti) {
                                out.rung_s0_dot_s1(ti) += sz01 * prob_basis(row, ti);
                                n01_sum(ti) += ntot * prob_basis(row, ti);
                                rung_mz_mean(ti) += mr * prob_basis(row, ti);
                            }
                        }
                    }

                    // Cluster-only rung spin Kubo susceptibility for M_rung_z = 2 * (S_{0z} + S_{1z})
                    const Eigen::MatrixXd m_ev = ev.transpose() * (m_rung_diag.asDiagonal() * ev);
                    for (int ti = 0; ti < n_t; ++ti) {
                        const double beta = betas(ti);
                        double acc_spin = 0.0;
                        for (int m = 0; m < dim_q; ++m) {
                            for (int n = 0; n < dim_q; ++n) {
                                const double mod2 = m_ev(n, m) * m_ev(n, m);
                                if (mod2 <= 1.0e-24) continue;
                                const double emin_p = std::min(de(n), de(m));
                                const double ad = std::abs(de(n) - de(m));
                                acc_spin += mod2 * std::exp(-beta * emin_p - log_z_rel(ti)) * beta * expm1c_neg(-beta * ad);
                            }
                        }
                        rung_mz_kubo_raw(ti) += acc_spin;
                    }

                    // Spin-flip 0.5 * (S_0^+ S_1^- + h.c.) and hopping sum_s (c_{0,s}^dag c_{1,s} + h.c.)
                    const auto& xu01 = xfer_01_up[static_cast<std::size_t>(n_up)];
                    const auto& xd10 = xfer_10_dn[static_cast<std::size_t>(n_dn)];
                    const auto& xd01 = xfer_01_dn[static_cast<std::size_t>(n_dn)];

                    Eigen::VectorXd diag_xy = Eigen::VectorXd::Zero(dim_q);
                    for (std::size_t ku = 0; ku < xu01.src_indices.size(); ++ku) {
                        const int su = xu01.src_indices[ku];
                        const int ru = xu01.dst_indices[ku];
                        const double vu = -xu01.signs[ku];
                        for (std::size_t kd = 0; kd < xd10.src_indices.size(); ++kd) {
                            const int sd = xd10.src_indices[kd];
                            const int rd = xd10.dst_indices[kd];
                            diag_xy.noalias() += (vu * xd10.signs[kd]) *
                                (ev.row(ru * dd + rd).cwiseProduct(ev.row(su * dd + sd))).transpose();
                        }
                    }

                    Eigen::VectorXd diag_hop = Eigen::VectorXd::Zero(dim_q);
                    for (std::size_t ku = 0; ku < xu01.src_indices.size(); ++ku) {
                        const int su = xu01.src_indices[ku];
                        const int ru = xu01.dst_indices[ku];
                        const double sgn = 2.0 * xu01.signs[ku];
                        for (int id = 0; id < dd; ++id) {
                            diag_hop.noalias() += sgn * (ev.row(ru * dd + id).cwiseProduct(ev.row(su * dd + id))).transpose();
                        }
                    }
                    for (int iu = 0; iu < du; ++iu) {
                        const int base = iu * dd;
                        for (std::size_t kd = 0; kd < xd01.src_indices.size(); ++kd) {
                            const int sd = xd01.src_indices[kd];
                            const int rd = xd01.dst_indices[kd];
                            const double sgn = 2.0 * xd01.signs[kd];
                            diag_hop.noalias() += sgn * (ev.row(base + rd).cwiseProduct(ev.row(base + sd))).transpose();
                        }
                    }

                    for (int ti = 0; ti < n_t; ++ti) {
                        out.rung_s0_dot_s1(ti) += p_by_t.col(ti).dot(diag_xy);
                        const double h01 = p_by_t.col(ti).dot(diag_hop);
                        out.rung_n_bonding(ti) += 0.5 * (n01_sum(ti) + h01);
                        out.rung_n_antibonding(ti) += 0.5 * (n01_sum(ti) - h01);
                    }
                }

                // Pair annihilation Delta_perp: (n_up, n_dn) -> (n_up - 1, n_dn - 1)
                if (n_up >= 1 && n_dn >= 1) {
                    const int dq_pair = cluster.sector_index(n_up - 1, n_dn - 1);
                    Eigen::MatrixXd dp_ev = cluster.apply_bilayer_rung_pair_annihilation(n_up, n_dn, ev);
                    if (max_p > 1.0e-20) {
                        const Eigen::VectorXd col_norm2 = dp_ev.colwise().squaredNorm().transpose();
                        for (int ti = 0; ti < n_t; ++ti) {
                            out.rung_pair_weight_eq(ti) += p_by_t.col(ti).dot(col_norm2);
                        }
                    }
                    const Eigen::MatrixXd be_pair = evecs_sec[static_cast<std::size_t>(dq_pair)].transpose() * dp_ev;
                    const Eigen::VectorXd de_dst = evals_sec[static_cast<std::size_t>(dq_pair)].array() - e_min;
                    for (int ti = 0; ti < n_t; ++ti) {
                        const double beta = betas(ti);
                        double acc_kubo = 0.0;
                        for (int m = 0; m < dim_q; ++m) {
                            for (int n = 0; n < de_dst.size(); ++n) {
                                const double mod2 = be_pair(n, m) * be_pair(n, m);
                                if (mod2 <= 1.0e-24) continue;
                                const double emin_p = std::min(de_dst(n), de(m));
                                const double ad = std::abs(de_dst(n) - de(m));
                                acc_kubo += mod2 * std::exp(-beta * emin_p - log_z_rel(ti)) * beta * expm1c_neg(-beta * ad);
                            }
                        }
                        out.rung_chi_pair_kubo_per_meV(ti) += acc_kubo;
                    }
                }
            }
            for (int ti = 0; ti < n_t; ++ti) {
                const double chi_conn = std::max(0.0, rung_mz_kubo_raw(ti) - betas(ti) * rung_mz_mean(ti) * rung_mz_mean(ti));
                out.rung_chi_spin_per_site_emu_per_mol(ti) = 0.5 * kChiIonMeVToEmuPerMol * chi_conn;
            }
        }

        // Sum-rule & KMS boundary checks
        double max_pw_err = 0.0;
        for (int ti = 0; ti < n_t; ++ti) {
            for (int a = 0; a < n_sel; ++a) {
                for (int b = 0; b < n_sel; ++b) {
                    const double target = (a == b) ? 1.0 : 0.0;
                    max_pw_err = std::max(max_pw_err, std::abs(pole_weights_re[static_cast<std::size_t>((ti * n_sel + a) * n_sel + b)] - target));
                }
            }
        }
        out.pole_sum_rule_max_abs_error = max_pw_err;

        if (n_w >= 2) {
            Eigen::VectorXd dw(n_w);
            dw(0) = out.omegas_meV(1) - out.omegas_meV(0);
            dw(n_w - 1) = out.omegas_meV(n_w - 1) - out.omegas_meV(n_w - 2);
            for (int w_i = 1; w_i + 1 < n_w; ++w_i) {
                dw(w_i) = 0.5 * (out.omegas_meV(w_i + 1) - out.omegas_meV(w_i - 1));
            }
            double q_err = 0.0;
            for (int ti = 0; ti < n_t; ++ti) {
                for (int a = 0; a < n_sel; ++a) {
                    double integral = 0.0;
                    for (int w_i = 0; w_i < n_w; ++w_i) {
                        const cd gr = out.greens_retarded[(static_cast<std::size_t>(ti * n_w + w_i)) * static_cast<std::size_t>(n_sel * n_sel) + static_cast<std::size_t>(a * n_sel + a)];
                        integral += (-std::imag(gr) / kPi) * dw(w_i);
                    }
                    q_err = std::max(q_err, std::abs(integral - 1.0));
                }
            }
            out.quadrature_sum_rule_max_abs_error = q_err;
        }

        if (n_tau >= 2 && std::abs(u_tau_in(0)) <= 1.0e-12 && std::abs(u_tau_in(n_tau - 1) - 1.0) <= 1.0e-12) {
            double kms_err = 0.0;
            const std::size_t stride_ab = static_cast<std::size_t>(n_sel * n_sel);
            for (int ti = 0; ti < n_t; ++ti) {
                for (int a = 0; a < n_sel; ++a) {
                    for (int b = 0; b < n_sel; ++b) {
                        const cd g0 = out.greens_tau[(static_cast<std::size_t>(ti * n_tau + 0)) * stride_ab + static_cast<std::size_t>(a * n_sel + b)];
                        const cd gb = out.greens_tau[(static_cast<std::size_t>(ti * n_tau + n_tau - 1)) * stride_ab + static_cast<std::size_t>(a * n_sel + b)];
                        const double tgt = (a == b) ? 1.0 : 0.0;
                        kms_err = std::max(kms_err, std::abs(-(g0 + gb) - cd(tgt, 0.0)));
                    }
                    const cd gba = out.greens_tau[(static_cast<std::size_t>(ti * n_tau + n_tau - 1)) * stride_ab + static_cast<std::size_t>(a * n_sel + a)];
                    kms_err = std::max(kms_err, std::abs(-std::real(gba) - out.occupancies(ti, a)));
                }
            }
            out.kms_tau_boundary_max_abs_error = kms_err;
        }

        double tail_err = 0.0;
        const std::size_t stride_ab = static_cast<std::size_t>(n_sel * n_sel);
        for (int ti = 0; ti < n_t; ++ti) {
            const cd iw_top(0.0, out.matsubara_omegas_meV(ti, n_iw - 1));
            for (int a = 0; a < n_sel; ++a) {
                for (int b = 0; b < n_sel; ++b) {
                    const cd g_top = out.greens_matsubara[(static_cast<std::size_t>(ti * n_iw + n_iw - 1)) * stride_ab + static_cast<std::size_t>(a * n_sel + b)];
                    const double tgt = (a == b) ? 1.0 : 0.0;
                    tail_err = std::max(tail_err, std::abs(iw_top * g_top - cd(tgt, 0.0)));
                }
            }
        }
        out.matsubara_high_freq_tail_error = tail_err;
        out.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return out;
    }

    // -------------------------------------------------------------------------
    // Branch 2: Matrix-Free Deflated Two-Sector FTLM (`sector_ftlm`, `is_exact = false`)
    // -------------------------------------------------------------------------
    const int r_samp = std::max(2, n_samples_per_sector);
    const int m_kry = std::max(8, krylov_dim);
    const int m_sub = std::max(6, (3 * m_kry) / 4);
    const int k_defl_req = std::max(0, n_deflate);

    struct StochSample {
        Eigen::VectorXd ew;
        Eigen::MatrixXd rvecs;
        Eigen::VectorXd w_amp;
        Eigen::VectorXd r_sc;
    };

    std::vector<Eigen::VectorXd> det_evals(static_cast<std::size_t>(n_sec));
    std::vector<Eigen::MatrixXd> det_vecs(static_cast<std::size_t>(n_sec));
    std::vector<std::vector<StochSample>> stoch_samples(static_cast<std::size_t>(n_sec));

    parallel_for_std_threads(n_sec, [&](int q_idx) {
        if (tls_stop_requested()) return;
        const int n_up = q_idx / n_sec_1d;
        const int n_dn = q_idx % n_sec_1d;
        const int d_q = cluster.sector_dim(n_up, n_dn);
        if (d_q <= exact_sector_dim_cutoff) {
            if (d_q == 1) {
                Eigen::MatrixXd h1 = cluster.build_dense_sector_h(n_up, n_dn);
                det_evals[static_cast<std::size_t>(q_idx)] = Eigen::VectorXd::Constant(1, h1(0, 0));
                det_vecs[static_cast<std::size_t>(q_idx)] = Eigen::MatrixXd::Ones(1, 1);
            } else {
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(cluster.build_dense_sector_h(n_up, n_dn));
                det_evals[static_cast<std::size_t>(q_idx)] = es.eigenvalues();
                det_vecs[static_cast<std::size_t>(q_idx)] = es.eigenvectors();
            }
            return;
        }
        Eigen::VectorXd ew_d;
        Eigen::MatrixXd ev_d;
        deflate_lowest_eigenpairs_real(
            cluster, n_up, n_dn, std::min(k_defl_req, d_q - 1), std::max(m_kry, 24),
            seed + static_cast<uint64_t>(7919 * q_idx), ew_d, ev_d
        );
        const int k_def = static_cast<int>(ew_d.size());
        const int rem_dim = d_q - k_def;
        det_evals[static_cast<std::size_t>(q_idx)] = ew_d;
        det_vecs[static_cast<std::size_t>(q_idx)] = ev_d;

        if (rem_dim <= 0) return;
        DmftSplitMix64 rng(seed ^ (static_cast<uint64_t>(q_idx + 1) * 0x94D049BB133111EBULL));
        auto& s_vec = stoch_samples[static_cast<std::size_t>(q_idx)];
        s_vec.reserve(static_cast<std::size_t>(r_samp));
        for (int s_i = 0; s_i < r_samp; ++s_i) {
            Eigen::VectorXd r_raw(d_q);
            for (int i = 0; i < d_q; ++i) {
                r_raw(i) = (rng.next_u64() >> 63) ? 1.0 : -1.0;
            }
            if (k_def > 0) {
                r_raw.noalias() -= ev_d * (ev_d.transpose() * r_raw);
            }
            const double nr = r_raw.norm();
            if (nr <= 1.0e-14) continue;
            Eigen::VectorXd r_unit = r_raw / nr;
            Eigen::VectorXd ew_k;
            Eigen::MatrixXd rv_k;
            reorth_lanczos_real_sector(cluster, n_up, n_dn, r_unit, std::min(m_kry, rem_dim), ew_k, rv_k);
            Eigen::VectorXd r_sc = std::sqrt(static_cast<double>(rem_dim)) * r_unit;
            Eigen::VectorXd w_amp = rv_k.transpose() * r_sc;
            s_vec.push_back({std::move(ew_k), std::move(rv_k), std::move(w_amp), std::move(r_sc)});
        }
    });

    double e_min = std::numeric_limits<double>::infinity();
    double e_max = -std::numeric_limits<double>::infinity();
    for (int q = 0; q < n_sec; ++q) {
        if (det_evals[static_cast<std::size_t>(q)].size() > 0) {
            e_min = std::min(e_min, det_evals[static_cast<std::size_t>(q)](0));
            e_max = std::max(e_max, det_evals[static_cast<std::size_t>(q)].tail(1)(0));
        }
        for (const auto& sm : stoch_samples[static_cast<std::size_t>(q)]) {
            if (sm.ew.size() > 0) {
                e_min = std::min(e_min, sm.ew(0));
                e_max = std::max(e_max, sm.ew.tail(1)(0));
            }
        }
    }
    out.global_ground_energy_meV = e_min;
    out.bandwidth_meV = std::max(2.0, e_max - e_min);
    if (omegas_in.size() > 0) {
        out.omegas_meV = omegas_in;
    } else {
        const double w_lim = 1.2 * out.bandwidth_meV + 6.0 * eta;
        out.omegas_meV = Eigen::VectorXd::LinSpaced(401, -w_lim, +w_lim);
    }
    const int n_w = static_cast<int>(out.omegas_meV.size());

    const std::size_t stride_ab = static_cast<std::size_t>(n_sel * n_sel);
    const std::size_t g_iw_sz = static_cast<std::size_t>(n_t * n_iw) * stride_ab;
    const std::size_t g_ret_sz = static_cast<std::size_t>(n_t * n_w) * stride_ab;
    const std::size_t g_tau_sz = static_cast<std::size_t>(n_t * n_tau) * stride_ab;

    Eigen::MatrixXd z_rep = Eigen::MatrixXd::Zero(r_samp, n_t);
    Eigen::MatrixXd e1_rep = Eigen::MatrixXd::Zero(r_samp, n_t);
    Eigen::MatrixXd e2_rep = Eigen::MatrixXd::Zero(r_samp, n_t);
    Eigen::MatrixXd mz1_rep = Eigen::MatrixXd::Zero(r_samp, n_t);
    Eigen::MatrixXd mz2_rep = Eigen::MatrixXd::Zero(r_samp, n_t);
    std::vector<Eigen::MatrixXd> occ_rep(static_cast<std::size_t>(r_samp), Eigen::MatrixXd::Zero(n_t, n_sel));
    std::vector<Eigen::MatrixXd> occ_opp_rep(static_cast<std::size_t>(r_samp), Eigen::MatrixXd::Zero(n_t, n_sel));
    std::vector<Eigen::MatrixXd> docc_rep(static_cast<std::size_t>(r_samp), Eigen::MatrixXd::Zero(n_t, n_sel));
    std::vector<std::vector<cd>> giw_rep(static_cast<std::size_t>(r_samp), std::vector<cd>(g_iw_sz, cd(0.0, 0.0)));
    std::vector<std::vector<cd>> gret_rep(static_cast<std::size_t>(r_samp), std::vector<cd>(g_ret_sz, cd(0.0, 0.0)));
    std::vector<std::vector<cd>> gtau_rep(static_cast<std::size_t>(r_samp), std::vector<cd>(g_tau_sz, cd(0.0, 0.0)));
    std::vector<std::vector<double>> pw_rep(static_cast<std::size_t>(r_samp), std::vector<double>(static_cast<std::size_t>(n_t) * stride_ab, 0.0));
    std::vector<cd> giw_sub_acc(static_cast<std::size_t>(n_t * n_iw), cd(0.0, 0.0));
    std::mutex ftlm_mtx;

    std::vector<int> all_rep_idxs(static_cast<std::size_t>(r_samp));
    std::iota(all_rep_idxs.begin(), all_rep_idxs.end(), 0);

    parallel_for_std_threads(n_sec, [&](int q_idx) {
        if (tls_stop_requested()) return;
        const int n_up = q_idx / n_sec_1d;
        const int n_dn = q_idx % n_sec_1d;
        const auto& tu = cluster.up_tabs[static_cast<std::size_t>(n_up)];
        const auto& td = cluster.dn_tabs[static_cast<std::size_t>(n_dn)];
        const int du = tu.dim;
        const int dd = td.dim;
        const double mz_q = static_cast<double>(n_up - n_dn);

        Eigen::MatrixXd loc_z = Eigen::MatrixXd::Zero(r_samp, n_t);
        Eigen::MatrixXd loc_e1 = Eigen::MatrixXd::Zero(r_samp, n_t);
        Eigen::MatrixXd loc_e2 = Eigen::MatrixXd::Zero(r_samp, n_t);
        Eigen::MatrixXd loc_mz1 = Eigen::MatrixXd::Zero(r_samp, n_t);
        Eigen::MatrixXd loc_mz2 = Eigen::MatrixXd::Zero(r_samp, n_t);
        std::vector<Eigen::MatrixXd> loc_occ(static_cast<std::size_t>(r_samp), Eigen::MatrixXd::Zero(n_t, n_sel));
        std::vector<Eigen::MatrixXd> loc_occ_opp(static_cast<std::size_t>(r_samp), Eigen::MatrixXd::Zero(n_t, n_sel));
        std::vector<Eigen::MatrixXd> loc_docc(static_cast<std::size_t>(r_samp), Eigen::MatrixXd::Zero(n_t, n_sel));
        std::vector<std::vector<cd>> loc_giw(static_cast<std::size_t>(r_samp), std::vector<cd>(g_iw_sz, cd(0.0, 0.0)));
        std::vector<std::vector<cd>> loc_gret(static_cast<std::size_t>(r_samp), std::vector<cd>(g_ret_sz, cd(0.0, 0.0)));
        std::vector<std::vector<cd>> loc_gtau(static_cast<std::size_t>(r_samp), std::vector<cd>(g_tau_sz, cd(0.0, 0.0)));
        std::vector<std::vector<double>> loc_pw(static_cast<std::size_t>(r_samp), std::vector<double>(static_cast<std::size_t>(n_t) * stride_ab, 0.0));
        std::vector<cd> loc_sub(static_cast<std::size_t>(n_t * n_iw), cd(0.0, 0.0));

        auto accum_state = [&](double e_init,
                               const Eigen::VectorXd& psi_ket,
                               const Eigen::VectorXd& bra_vec,
                               const std::vector<int>& reps,
                               double rep_scale,
                               bool audit_sub) {
            Eigen::VectorXd bwf(n_t);
            for (int ti = 0; ti < n_t; ++ti) {
                bwf(ti) = std::exp(-betas(ti) * (e_init - e_min)) * rep_scale;
            }
            if (bwf.cwiseAbs().maxCoeff() <= 1.0e-20) return;

            // 1) Particle addition `c_{b, spin}^dag |psi_ket>`
            if ((spin_is_up && n_up < n_orb) || (!spin_is_up && n_dn < n_orb)) {
                const int n_up_p = spin_is_up ? (n_up + 1) : n_up;
                const int n_dn_p = spin_is_up ? n_dn : (n_dn + 1);
                for (int b_i = 0; b_i < n_sel; ++b_i) {
                    Eigen::VectorXd phi_ket = cluster.apply_creation_to_vec(
                        n_up, n_dn, orbitals_sel[static_cast<std::size_t>(b_i)], spin_is_up, psi_ket
                    );
                    if (phi_ket.norm() <= 1.0e-15) continue;
                    Eigen::VectorXd ew2;
                    Eigen::MatrixXd rv2;
                    reorth_lanczos_real_sector(cluster, n_up_p, n_dn_p, phi_ket, m_kry, ew2, rv2);
                    if (ew2.size() == 0) continue;
                    const Eigen::VectorXd ov_ket = rv2.transpose() * phi_ket;
                    const Eigen::VectorXd poles = ew2.array() - e_init;

                    for (int a_i = 0; a_i < n_sel; ++a_i) {
                        Eigen::VectorXd phi_bra = cluster.apply_creation_to_vec(
                            n_up, n_dn, orbitals_sel[static_cast<std::size_t>(a_i)], spin_is_up, bra_vec
                        );
                        const Eigen::VectorXd ov_bra = rv2.transpose() * phi_bra;
                        const Eigen::VectorXd mel = ov_bra.cwiseProduct(ov_ket);
                        const std::size_t ab_off = static_cast<std::size_t>(a_i * n_sel + b_i);
                        for (int ti = 0; ti < n_t; ++ti) {
                            const Eigen::VectorXd wt = bwf(ti) * mel;
                            const double pw_sum = wt.sum();
                            for (int iw_i = 0; iw_i < n_iw; ++iw_i) {
                                const double wn_v = out.matsubara_omegas_meV(ti, iw_i);
                                cd acc(0.0, 0.0);
                                for (int p = 0; p < poles.size(); ++p) {
                                    acc += wt(p) / cd(-poles(p), wn_v);
                                }
                                for (int r_i : reps) {
                                    loc_giw[static_cast<std::size_t>(r_i)][(static_cast<std::size_t>(ti * n_iw + iw_i)) * stride_ab + ab_off] += acc;
                                }
                            }
                            for (int w_i = 0; w_i < n_w; ++w_i) {
                                const double w_v = out.omegas_meV(w_i);
                                cd acc(0.0, 0.0);
                                for (int p = 0; p < poles.size(); ++p) {
                                    acc += wt(p) / cd(w_v - poles(p), eta);
                                }
                                for (int r_i : reps) {
                                    loc_gret[static_cast<std::size_t>(r_i)][(static_cast<std::size_t>(ti * n_w + w_i)) * stride_ab + ab_off] += acc;
                                }
                            }
                            for (int tau_i = 0; tau_i < n_tau; ++tau_i) {
                                const double u = u_tau_in(tau_i);
                                double acc = 0.0;
                                for (int p = 0; p < poles.size(); ++p) {
                                    const double arg = std::max(-700.0, -betas(ti) * ((1.0 - u) * (e_init - e_min) + u * (ew2(p) - e_min)));
                                    acc += (-std::exp(arg) * rep_scale) * mel(p);
                                }
                                for (int r_i : reps) {
                                    loc_gtau[static_cast<std::size_t>(r_i)][(static_cast<std::size_t>(ti * n_tau + tau_i)) * stride_ab + ab_off] += cd(acc, 0.0);
                                }
                            }
                            for (int r_i : reps) {
                                loc_pw[static_cast<std::size_t>(r_i)][static_cast<std::size_t>(ti) * stride_ab + ab_off] += pw_sum;
                            }
                        }
                    }

                    if (audit_sub && b_i == 0) {
                        Eigen::VectorXd ew2_s;
                        Eigen::MatrixXd rv2_s;
                        reorth_lanczos_real_sector(cluster, n_up_p, n_dn_p, phi_ket, m_sub, ew2_s, rv2_s);
                        if (ew2_s.size() > 0) {
                            const Eigen::VectorXd ov_k_s = rv2_s.transpose() * phi_ket;
                            const Eigen::VectorXd ov_b_s = rv2_s.transpose() * cluster.apply_creation_to_vec(
                                n_up, n_dn, orbitals_sel[0], spin_is_up, bra_vec
                            );
                            const Eigen::VectorXd mel_s = ov_b_s.cwiseProduct(ov_k_s);
                            for (int ti = 0; ti < n_t; ++ti) {
                                const double sc_r = bwf(ti);
                                for (int iw_i = 0; iw_i < n_iw; ++iw_i) {
                                    cd acc(0.0, 0.0);
                                    for (int p = 0; p < ew2_s.size(); ++p) {
                                        acc += (sc_r * mel_s(p)) / cd(-(ew2_s(p) - e_init), out.matsubara_omegas_meV(ti, iw_i));
                                    }
                                    loc_sub[static_cast<std::size_t>(ti * n_iw + iw_i)] += acc;
                                }
                            }
                        }
                    }
                }
            }

            // 2) Hole removal `c_{a, spin} |psi_ket>`
            if ((spin_is_up && n_up > 0) || (!spin_is_up && n_dn > 0)) {
                const int n_up_m = spin_is_up ? (n_up - 1) : n_up;
                const int n_dn_m = spin_is_up ? n_dn : (n_dn - 1);
                for (int a_i = 0; a_i < n_sel; ++a_i) {
                    Eigen::VectorXd chi_ket = cluster.apply_annihilation_to_vec(
                        n_up, n_dn, orbitals_sel[static_cast<std::size_t>(a_i)], spin_is_up, psi_ket
                    );
                    if (chi_ket.norm() <= 1.0e-15) continue;
                    Eigen::VectorXd ew2;
                    Eigen::MatrixXd rv2;
                    reorth_lanczos_real_sector(cluster, n_up_m, n_dn_m, chi_ket, m_kry, ew2, rv2);
                    if (ew2.size() == 0) continue;
                    const Eigen::VectorXd ov_ket = rv2.transpose() * chi_ket;
                    const Eigen::VectorXd poles = e_init - ew2.array();

                    for (int b_i = 0; b_i < n_sel; ++b_i) {
                        Eigen::VectorXd chi_bra = cluster.apply_annihilation_to_vec(
                            n_up, n_dn, orbitals_sel[static_cast<std::size_t>(b_i)], spin_is_up, bra_vec
                        );
                        const Eigen::VectorXd ov_bra = rv2.transpose() * chi_bra;
                        const Eigen::VectorXd mel = ov_bra.cwiseProduct(ov_ket);
                        const std::size_t ab_off = static_cast<std::size_t>(a_i * n_sel + b_i);
                        for (int ti = 0; ti < n_t; ++ti) {
                            const Eigen::VectorXd wt = bwf(ti) * mel;
                            const double pw_sum = wt.sum();
                            for (int iw_i = 0; iw_i < n_iw; ++iw_i) {
                                const double wn_v = out.matsubara_omegas_meV(ti, iw_i);
                                cd acc(0.0, 0.0);
                                for (int p = 0; p < poles.size(); ++p) {
                                    acc += wt(p) / cd(-poles(p), wn_v);
                                }
                                for (int r_i : reps) {
                                    loc_giw[static_cast<std::size_t>(r_i)][(static_cast<std::size_t>(ti * n_iw + iw_i)) * stride_ab + ab_off] += acc;
                                }
                            }
                            for (int w_i = 0; w_i < n_w; ++w_i) {
                                const double w_v = out.omegas_meV(w_i);
                                cd acc(0.0, 0.0);
                                for (int p = 0; p < poles.size(); ++p) {
                                    acc += wt(p) / cd(w_v - poles(p), eta);
                                }
                                for (int r_i : reps) {
                                    loc_gret[static_cast<std::size_t>(r_i)][(static_cast<std::size_t>(ti * n_w + w_i)) * stride_ab + ab_off] += acc;
                                }
                            }
                            for (int tau_i = 0; tau_i < n_tau; ++tau_i) {
                                const double u = u_tau_in(tau_i);
                                double acc = 0.0;
                                for (int p = 0; p < poles.size(); ++p) {
                                    const double arg = std::max(-700.0, -betas(ti) * ((1.0 - u) * (ew2(p) - e_min) + u * (e_init - e_min)));
                                    acc += (-std::exp(arg) * rep_scale) * mel(p);
                                }
                                for (int r_i : reps) {
                                    loc_gtau[static_cast<std::size_t>(r_i)][(static_cast<std::size_t>(ti * n_tau + tau_i)) * stride_ab + ab_off] += cd(acc, 0.0);
                                }
                            }
                            for (int r_i : reps) {
                                loc_pw[static_cast<std::size_t>(r_i)][static_cast<std::size_t>(ti) * stride_ab + ab_off] += pw_sum;
                            }
                        }
                    }

                    if (audit_sub && a_i == 0) {
                        Eigen::VectorXd ew2_s;
                        Eigen::MatrixXd rv2_s;
                        reorth_lanczos_real_sector(cluster, n_up_m, n_dn_m, chi_ket, m_sub, ew2_s, rv2_s);
                        if (ew2_s.size() > 0) {
                            const Eigen::VectorXd ov_k_s = rv2_s.transpose() * chi_ket;
                            const Eigen::VectorXd ov_b_s = rv2_s.transpose() * cluster.apply_annihilation_to_vec(
                                n_up, n_dn, orbitals_sel[0], spin_is_up, bra_vec
                            );
                            const Eigen::VectorXd mel_s = ov_b_s.cwiseProduct(ov_k_s);
                            for (int ti = 0; ti < n_t; ++ti) {
                                const double sc_r = bwf(ti);
                                for (int iw_i = 0; iw_i < n_iw; ++iw_i) {
                                    cd acc(0.0, 0.0);
                                    for (int p = 0; p < ew2_s.size(); ++p) {
                                        acc += (sc_r * mel_s(p)) / cd(-(e_init - ew2_s(p)), out.matsubara_omegas_meV(ti, iw_i));
                                    }
                                    loc_sub[static_cast<std::size_t>(ti * n_iw + iw_i)] += acc;
                                }
                            }
                        }
                    }
                }
            }
        };

        const auto& ew_d = det_evals[static_cast<std::size_t>(q_idx)];
        const auto& ev_d = det_vecs[static_cast<std::size_t>(q_idx)];
        for (int j = 0; j < ew_d.size(); ++j) {
            const Eigen::VectorXd vj = ev_d.col(j);
            const double de_j = ew_d(j) - e_min;
            for (int ti = 0; ti < n_t; ++ti) {
                const double bw_j = std::exp(-betas(ti) * de_j);
                for (int r_i = 0; r_i < r_samp; ++r_i) {
                    loc_z(r_i, ti) += bw_j;
                    loc_e1(r_i, ti) += bw_j * de_j;
                    loc_e2(r_i, ti) += bw_j * de_j * de_j;
                    loc_mz1(r_i, ti) += bw_j * mz_q;
                    loc_mz2(r_i, ti) += bw_j * mz_q * mz_q;
                }
            }
            for (int io = 0; io < n_sel; ++io) {
                const uint32_t bit = 1U << static_cast<unsigned>(orbitals_sel[static_cast<std::size_t>(io)]);
                double n_sp = 0.0, n_opp = 0.0, d_v = 0.0;
                for (int iu = 0; iu < du; ++iu) {
                    const bool hu = (tu.masks[static_cast<std::size_t>(iu)] & bit) != 0U;
                    for (int id = 0; id < dd; ++id) {
                        const bool hd = (td.masks[static_cast<std::size_t>(id)] & bit) != 0U;
                        const double p2 = vj(iu * dd + id) * vj(iu * dd + id);
                        if (spin_is_up ? hu : hd) n_sp += p2;
                        if (spin_is_up ? hd : hu) n_opp += p2;
                        if (hu && hd) d_v += p2;
                    }
                }
                for (int ti = 0; ti < n_t; ++ti) {
                    const double bw_j = std::exp(-betas(ti) * de_j);
                    for (int r_i = 0; r_i < r_samp; ++r_i) {
                        loc_occ[static_cast<std::size_t>(r_i)](ti, io) += bw_j * n_sp;
                        loc_occ_opp[static_cast<std::size_t>(r_i)](ti, io) += bw_j * n_opp;
                        loc_docc[static_cast<std::size_t>(r_i)](ti, io) += bw_j * d_v;
                    }
                }
            }
            accum_state(ew_d(j), vj, vj, all_rep_idxs, 1.0, true);
        }

        const auto& s_list = stoch_samples[static_cast<std::size_t>(q_idx)];
        for (int s_i = 0; s_i < static_cast<int>(s_list.size()); ++s_i) {
            const auto& sm = s_list[static_cast<std::size_t>(s_i)];
            const std::vector<int> one_rep = {s_i};
            for (int j = 0; j < sm.ew.size(); ++j) {
                const Eigen::VectorXd psi_j = sm.rvecs.col(j);
                const double amp_j = sm.w_amp(j);
                const double w_sq = amp_j * amp_j;
                const double de_j = sm.ew(j) - e_min;
                for (int ti = 0; ti < n_t; ++ti) {
                    const double bw_j = std::exp(-betas(ti) * de_j);
                    loc_z(s_i, ti) += bw_j * w_sq;
                    loc_e1(s_i, ti) += bw_j * w_sq * de_j;
                    loc_e2(s_i, ti) += bw_j * w_sq * de_j * de_j;
                    loc_mz1(s_i, ti) += bw_j * w_sq * mz_q;
                    loc_mz2(s_i, ti) += bw_j * w_sq * mz_q * mz_q;
                }
                for (int io = 0; io < n_sel; ++io) {
                    const uint32_t bit = 1U << static_cast<unsigned>(orbitals_sel[static_cast<std::size_t>(io)]);
                    double dot_sp = 0.0, dot_opp = 0.0, dot_d = 0.0;
                    for (int iu = 0; iu < du; ++iu) {
                        const bool hu = (tu.masks[static_cast<std::size_t>(iu)] & bit) != 0U;
                        for (int id = 0; id < dd; ++id) {
                            const bool hd = (td.masks[static_cast<std::size_t>(id)] & bit) != 0U;
                            const int idx = iu * dd + id;
                            const double prod = psi_j(idx) * sm.r_sc(idx);
                            if (spin_is_up ? hu : hd) dot_sp += prod;
                            if (spin_is_up ? hd : hu) dot_opp += prod;
                            if (hu && hd) dot_d += prod;
                        }
                    }
                    for (int ti = 0; ti < n_t; ++ti) {
                        const double bw_j = std::exp(-betas(ti) * de_j);
                        loc_occ[static_cast<std::size_t>(s_i)](ti, io) += bw_j * amp_j * dot_sp;
                        loc_occ_opp[static_cast<std::size_t>(s_i)](ti, io) += bw_j * amp_j * dot_opp;
                        loc_docc[static_cast<std::size_t>(s_i)](ti, io) += bw_j * amp_j * dot_d;
                    }
                }
                accum_state(sm.ew(j), psi_j, sm.r_sc, one_rep, amp_j, (s_i == 0));
            }
        }

        std::lock_guard<std::mutex> lk(ftlm_mtx);
        z_rep += loc_z;
        e1_rep += loc_e1;
        e2_rep += loc_e2;
        mz1_rep += loc_mz1;
        mz2_rep += loc_mz2;
        for (int r_i = 0; r_i < r_samp; ++r_i) {
            const auto ru = static_cast<std::size_t>(r_i);
            occ_rep[ru] += loc_occ[ru];
            occ_opp_rep[ru] += loc_occ_opp[ru];
            docc_rep[ru] += loc_docc[ru];
            for (std::size_t i = 0; i < g_iw_sz; ++i) giw_rep[ru][i] += loc_giw[ru][i];
            for (std::size_t i = 0; i < g_ret_sz; ++i) gret_rep[ru][i] += loc_gret[ru][i];
            for (std::size_t i = 0; i < g_tau_sz; ++i) gtau_rep[ru][i] += loc_gtau[ru][i];
            for (std::size_t i = 0; i < loc_pw[ru].size(); ++i) pw_rep[ru][i] += loc_pw[ru][i];
        }
        for (std::size_t i = 0; i < loc_sub.size(); ++i) giw_sub_acc[i] += loc_sub[i];
    });

    // Ratio normalization & Leave-One-Out Jackknife errors
    const Eigen::VectorXd z_mean = z_rep.colwise().mean().transpose();
    out.log_partition_function.resize(n_t);
    out.internal_energy_per_site_meV.resize(n_t);
    out.free_energy_per_site_meV.resize(n_t);
    out.entropy_J_per_mol_K.resize(n_t);
    out.specific_heat_J_per_mol_K.resize(n_t);
    out.chi_tot_zz_emu_per_mol.resize(n_t);
    out.chi_orb0_local_kubo_emu_per_mol = Eigen::VectorXd::Constant(n_t, std::numeric_limits<double>::quiet_NaN());

    for (int ti = 0; ti < n_t; ++ti) {
        const double zm = std::max(1.0e-300, z_mean(ti));
        const double lzr = std::log(zm);
        const double e1 = e1_rep.col(ti).mean() / zm;
        const double e2 = e2_rep.col(ti).mean() / zm;
        const double mz1 = mz1_rep.col(ti).mean() / zm;
        const double mz2 = mz2_rep.col(ti).mean() / zm;
        const double var_e = std::max(0.0, e2 - e1 * e1);
        const double var_mz = std::max(0.0, mz2 - mz1 * mz1);
        const double inv_n = 1.0 / static_cast<double>(n_orb);
        // Match Python SectorThermalResult convention: log Z shifted relative to global ground energy E_0.
        out.log_partition_function(ti) = lzr;
        out.internal_energy_per_site_meV(ti) = (e_min + e1) * inv_n;
        out.free_energy_per_site_meV(ti) = (e_min - lzr / betas(ti)) * inv_n;
        out.entropy_J_per_mol_K(ti) = kRGasJPerMolK * (betas(ti) * e1 + lzr) * inv_n;
        out.specific_heat_J_per_mol_K(ti) = kRGasJPerMolK * (betas(ti) * betas(ti) * var_e) * inv_n;
        out.chi_tot_zz_emu_per_mol(ti) = kChiIonMeVToEmuPerMol * betas(ti) * var_mz;
    }

    out.occupancies = Eigen::MatrixXd::Zero(n_t, n_sel);
    out.occupancies_opposite_spin = Eigen::MatrixXd::Zero(n_t, n_sel);
    out.double_occupancies = Eigen::MatrixXd::Zero(n_t, n_sel);
    out.greens_matsubara.assign(g_iw_sz, cd(0.0, 0.0));
    out.greens_retarded.assign(g_ret_sz, cd(0.0, 0.0));
    out.greens_tau.assign(g_tau_sz, cd(0.0, 0.0));
    out.greens_matsubara_err.assign(g_iw_sz, 0.0);
    out.spectral_diag_err.assign(static_cast<std::size_t>(n_t * n_w * n_sel), 0.0);
    std::vector<double> pw_mean(static_cast<std::size_t>(n_t) * stride_ab, 0.0);

    for (int r_i = 0; r_i < r_samp; ++r_i) {
        const auto ru = static_cast<std::size_t>(r_i);
        out.occupancies += occ_rep[ru];
        out.occupancies_opposite_spin += occ_opp_rep[ru];
        out.double_occupancies += docc_rep[ru];
        for (std::size_t i = 0; i < g_iw_sz; ++i) out.greens_matsubara[i] += giw_rep[ru][i];
        for (std::size_t i = 0; i < g_ret_sz; ++i) out.greens_retarded[i] += gret_rep[ru][i];
        for (std::size_t i = 0; i < g_tau_sz; ++i) out.greens_tau[i] += gtau_rep[ru][i];
        for (std::size_t i = 0; i < pw_mean.size(); ++i) pw_mean[i] += pw_rep[ru][i];
    }
    const double inv_r = 1.0 / static_cast<double>(r_samp);
    for (int ti = 0; ti < n_t; ++ti) {
        const double inv_z = inv_r / std::max(1.0e-300, z_mean(ti));
        out.occupancies.row(ti) *= inv_z;
        out.occupancies_opposite_spin.row(ti) *= inv_z;
        out.double_occupancies.row(ti) *= inv_z;
        for (int iw_i = 0; iw_i < n_iw; ++iw_i) {
            for (std::size_t ab = 0; ab < stride_ab; ++ab) {
                out.greens_matsubara[(static_cast<std::size_t>(ti * n_iw + iw_i)) * stride_ab + ab] *= inv_z;
            }
        }
        for (int w_i = 0; w_i < n_w; ++w_i) {
            for (std::size_t ab = 0; ab < stride_ab; ++ab) {
                out.greens_retarded[(static_cast<std::size_t>(ti * n_w + w_i)) * stride_ab + ab] *= inv_z;
            }
        }
        for (int tau_i = 0; tau_i < n_tau; ++tau_i) {
            for (std::size_t ab = 0; ab < stride_ab; ++ab) {
                out.greens_tau[(static_cast<std::size_t>(ti * n_tau + tau_i)) * stride_ab + ab] *= inv_z;
            }
        }
        for (std::size_t ab = 0; ab < stride_ab; ++ab) {
            pw_mean[static_cast<std::size_t>(ti) * stride_ab + ab] *= inv_z;
        }
    }

    // Leave-One-Out Jackknife 1-sigma errors on G(i w_n) and A_aa(w)
    const double jk_pref = static_cast<double>(r_samp - 1) / static_cast<double>(r_samp);
    for (int ti = 0; ti < n_t; ++ti) {
        const double z_sum = z_rep.col(ti).sum();
        for (int iw_i = 0; iw_i < n_iw; ++iw_i) {
            for (std::size_t ab = 0; ab < stride_ab; ++ab) {
                const std::size_t idx = (static_cast<std::size_t>(ti * n_iw + iw_i)) * stride_ab + ab;
                cd g_sum(0.0, 0.0);
                for (int r_i = 0; r_i < r_samp; ++r_i) g_sum += giw_rep[static_cast<std::size_t>(r_i)][idx];
                const cd g_full = out.greens_matsubara[idx];
                double var_acc = 0.0;
                for (int r_i = 0; r_i < r_samp; ++r_i) {
                    const double z_loo = std::max(1.0e-300, z_sum - z_rep(r_i, ti));
                    const cd g_loo = (g_sum - giw_rep[static_cast<std::size_t>(r_i)][idx]) / z_loo;
                    var_acc += std::norm(g_loo - g_full);
                }
                out.greens_matsubara_err[idx] = std::sqrt(jk_pref * var_acc);
            }
        }
        for (int w_i = 0; w_i < n_w; ++w_i) {
            for (int a = 0; a < n_sel; ++a) {
                const std::size_t idx_gr =
                    (static_cast<std::size_t>(ti * n_w + w_i)) * stride_ab + static_cast<std::size_t>(a * n_sel + a);
                cd gr_sum(0.0, 0.0);
                for (int r_i = 0; r_i < r_samp; ++r_i) gr_sum += gret_rep[static_cast<std::size_t>(r_i)][idx_gr];
                std::vector<double> sp_loo(static_cast<std::size_t>(r_samp));
                double sp_mean = 0.0;
                for (int r_i = 0; r_i < r_samp; ++r_i) {
                    const double z_loo = std::max(1.0e-300, z_sum - z_rep(r_i, ti));
                    const cd gr_l = (gr_sum - gret_rep[static_cast<std::size_t>(r_i)][idx_gr]) / z_loo;
                    sp_loo[static_cast<std::size_t>(r_i)] = -std::imag(gr_l) / kPi;
                    sp_mean += sp_loo[static_cast<std::size_t>(r_i)];
                }
                sp_mean /= static_cast<double>(r_samp);
                double var_sp = 0.0;
                for (int r_i = 0; r_i < r_samp; ++r_i) {
                    const double d = sp_loo[static_cast<std::size_t>(r_i)] - sp_mean;
                    var_sp += d * d;
                }
                out.spectral_diag_err[static_cast<std::size_t>((ti * n_w + w_i) * n_sel + a)] =
                    std::sqrt(jk_pref * var_sp);
            }
        }
    }

    // Pole sum rule, spectral quadrature sum rule, KMS tau boundary, and Matsubara tail audits
    double max_pw_ftlm = 0.0;
    for (int ti = 0; ti < n_t; ++ti) {
        for (int a = 0; a < n_sel; ++a) {
            for (int b = 0; b < n_sel; ++b) {
                const double tgt = (a == b) ? 1.0 : 0.0;
                max_pw_ftlm = std::max(
                    max_pw_ftlm, std::abs(pw_mean[static_cast<std::size_t>(ti) * stride_ab + static_cast<std::size_t>(a * n_sel + b)] - tgt)
                );
            }
        }
    }
    out.pole_sum_rule_max_abs_error = max_pw_ftlm;
    if (n_w >= 2) {
        Eigen::VectorXd dw(n_w);
        dw(0) = out.omegas_meV(1) - out.omegas_meV(0);
        dw(n_w - 1) = out.omegas_meV(n_w - 1) - out.omegas_meV(n_w - 2);
        for (int w_i = 1; w_i + 1 < n_w; ++w_i) {
            dw(w_i) = 0.5 * (out.omegas_meV(w_i + 1) - out.omegas_meV(w_i - 1));
        }
        double q_err = 0.0;
        for (int ti = 0; ti < n_t; ++ti) {
            for (int a = 0; a < n_sel; ++a) {
                double integral = 0.0;
                for (int w_i = 0; w_i < n_w; ++w_i) {
                    const cd gr = out.greens_retarded[(static_cast<std::size_t>(ti * n_w + w_i)) * stride_ab + static_cast<std::size_t>(a * n_sel + a)];
                    integral += (-std::imag(gr) / kPi) * dw(w_i);
                }
                q_err = std::max(q_err, std::abs(integral - 1.0));
            }
        }
        out.quadrature_sum_rule_max_abs_error = q_err;
    }
    if (n_tau >= 2 && std::abs(u_tau_in(0)) <= 1.0e-12 && std::abs(u_tau_in(n_tau - 1) - 1.0) <= 1.0e-12) {
        double kms_err = 0.0;
        for (int ti = 0; ti < n_t; ++ti) {
            for (int a = 0; a < n_sel; ++a) {
                for (int b = 0; b < n_sel; ++b) {
                    const cd g0 = out.greens_tau[(static_cast<std::size_t>(ti * n_tau + 0)) * stride_ab + static_cast<std::size_t>(a * n_sel + b)];
                    const cd gb = out.greens_tau[(static_cast<std::size_t>(ti * n_tau + n_tau - 1)) * stride_ab + static_cast<std::size_t>(a * n_sel + b)];
                    const double tgt = (a == b) ? 1.0 : 0.0;
                    kms_err = std::max(kms_err, std::abs(-(g0 + gb) - cd(tgt, 0.0)));
                }
            }
        }
        out.kms_tau_boundary_max_abs_error = kms_err;
    }
    {
        double tail_err = 0.0;
        for (int ti = 0; ti < n_t; ++ti) {
            const cd iw_top(0.0, out.matsubara_omegas_meV(ti, n_iw - 1));
            for (int a = 0; a < n_sel; ++a) {
                for (int b = 0; b < n_sel; ++b) {
                    const cd g_top = out.greens_matsubara[(static_cast<std::size_t>(ti * n_iw + n_iw - 1)) * stride_ab + static_cast<std::size_t>(a * n_sel + b)];
                    const double tgt = (a == b) ? 1.0 : 0.0;
                    tail_err = std::max(tail_err, std::abs(iw_top * g_top - cd(tgt, 0.0)));
                }
            }
        }
        out.matsubara_high_freq_tail_error = tail_err;
    }

    // Sub-Krylov truncation audit on orbital 0
    double num_k = 0.0, den_k = 1.0e-15;
    for (int ti = 0; ti < n_t; ++ti) {
        const double z0 = std::max(1.0e-300, z_rep(0, ti));
        for (int iw_i = 0; iw_i < n_iw; ++iw_i) {
            const std::size_t idx0 = (static_cast<std::size_t>(ti * n_iw + iw_i)) * stride_ab;
            const cd g_m0 = giw_rep[0][idx0] / z0;
            const cd g_s0 = giw_sub_acc[static_cast<std::size_t>(ti * n_iw + iw_i)] / z0;
            num_k = std::max(num_k, std::abs(g_m0 - g_s0));
            den_k = std::max(den_k, std::abs(g_m0));
        }
    }
    out.krylov_truncation_rel_audit = num_k / den_k;
    out.active_transition_blocks = n_sec;
    out.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return out;
}

struct EdDmftHistoryEntryCpp {
    double iter = 0.0;
    double delta_max_diff_meV = 0.0;
    double bath_step_diff_meV = 0.0;
    double z_est = 0.0;
    double double_occupancy = 0.0;
    double bath_fit_cost = 0.0;
};

struct EdDmftRunResultCpp {
    bool converged = false;
    int iterations_used = 0;
    bool warm_started = false;
    double half_bandwidth_meV = 2.0;
    double dos_second_moment_meV2 = 1.0;
    double mu_meV = 0.0;
    bool enforce_ph_symmetry = true;
    Eigen::VectorXd bath_energies_meV;
    Eigen::VectorXd bath_hybridizations_meV;
    Eigen::VectorXd matsubara_omegas_meV;
    Eigen::VectorXcd g_loc_matsubara;
    Eigen::VectorXcd g_imp_matsubara;
    Eigen::VectorXcd self_energy_matsubara_meV;
    Eigen::VectorXcd delta_target_matsubara_meV;
    Eigen::VectorXcd delta_bath_matsubara_meV;
    double quasiparticle_weight_z = 1.0;
    double occupancy = 1.0;
    double double_occupancy = 0.25;
    double local_moment_s2 = 0.375;
    double chi_local_kubo_emu_per_mol = 0.0;
    double self_consistency_delta_diff_meV = 0.0;
    double gloc_gimp_matsubara_max_diff = 0.0;
    double bath_fit_cost = 0.0;
    double bath_fit_multistart_spread = 0.0;
    std::vector<EdDmftHistoryEntryCpp> history;
    FermionSectorGreensResultCpp final_impurity_greens;
    double elapsed_s = 0.0;
};

inline EdDmftRunResultCpp run_ed_dmft_cpp(
    double U_meV,
    double t_meV,
    double t_prime_meV,
    double mu_meV,
    double temperature_K,
    const std::string& lattice,
    int n_bath,
    int n_matsubara,
    int n_fit_matsubara,
    double weight_power,
    const std::string& fit_target,
    int enforce_ph_mode,  // -1 => auto, 0 => false, 1 => true
    const std::string& initial_guess,
    const Eigen::VectorXd* init_bath_eps,
    const Eigen::VectorXd* init_bath_v,
    double mixing,
    int max_iter,
    double tol_meV,
    double eta_broadening_meV,
    const Eigen::VectorXd& omegas_meV,
    int n_multistart,
    uint64_t seed
) {
    using namespace dmft_detail;
    const auto t_start = std::chrono::steady_clock::now();
    if (lattice != "bethe" && lattice != "square_2d") {
        throw std::invalid_argument("lattice must be 'bethe' or 'square_2d'");
    }
    if (n_bath < 1 || n_bath > 7) {
        throw std::invalid_argument("run_ed_dmft_cpp supports 1 <= n_bath <= 7");
    }
    if (!(std::isfinite(temperature_K) && temperature_K > 0.0)) {
        throw std::invalid_argument("temperature_K must be finite and > 0");
    }
    if (!std::isfinite(U_meV) || !std::isfinite(t_meV) || !std::isfinite(t_prime_meV) ||
        !std::isfinite(mu_meV) || !std::isfinite(weight_power) || !std::isfinite(mixing) ||
        !std::isfinite(tol_meV) || !std::isfinite(eta_broadening_meV)) {
        throw std::invalid_argument("run_ed_dmft_cpp: all scalar parameters must be finite");
    }
    if (initial_guess != "metallic" && initial_guess != "metal" && initial_guess != "fermi_liquid" &&
        initial_guess != "insulating" && initial_guess != "mott" && initial_guess != "atomic") {
        throw std::invalid_argument("Unknown initial_guess: " + initial_guess);
    }
    if (fit_target != "hybridization" && fit_target != "weiss_g0" && fit_target != "weiss" && fit_target != "g0") {
        throw std::invalid_argument("Unknown fit_target: " + fit_target);
    }

    const double eps_imp_rel = -mu_meV;
    double d_bw = 2.0 * std::abs(t_meV);
    double m2_dos = t_meV * t_meV;
    constexpr int kSquareNy = 4096;
    Eigen::VectorXd sq_cy;
    if (lattice == "square_2d") {
        sq_cy.resize(kSquareNy);
        for (int m = 0; m < kSquareNy; ++m) {
            sq_cy(m) = std::cos((static_cast<double>(m) + 0.5) * (kPi / static_cast<double>(kSquareNy)));
        }
        const double e_max = std::max(
            std::abs(4.0 * t_meV + 4.0 * t_prime_meV),
            std::abs(-4.0 * t_meV + 4.0 * t_prime_meV)
        );
        const double e_saddle = std::abs(-4.0 * t_prime_meV);
        const double e_hi = std::max({4.0 * std::abs(t_meV) + 4.0 * t_prime_meV, -4.0 * t_prime_meV, e_max});
        const double e_lo = std::min({-4.0 * std::abs(t_meV) - 4.0 * t_prime_meV, -4.0 * t_prime_meV, -e_max});
        d_bw = 0.5 * (e_hi - e_lo);
        if (!(d_bw > 0.0)) d_bw = std::max(e_max, e_saddle);
        m2_dos = 4.0 * t_meV * t_meV + 4.0 * t_prime_meV * t_prime_meV;
    }

    const bool is_bip_ph = (std::abs(mu_meV - 0.5 * U_meV) <= 1.0e-10) && (lattice == "bethe" || std::abs(t_prime_meV) <= 1.0e-12);
    const bool ph_sym = (enforce_ph_mode < 0) ? is_bip_ph : (enforce_ph_mode != 0);

    const double kbt = kKbMeVPerK * temperature_K;
    const int n_iw = std::max(16, n_matsubara);
    Eigen::VectorXd wn(n_iw);
    for (int n = 0; n < n_iw; ++n) {
        wn(n) = (2.0 * static_cast<double>(n) + 1.0) * kPi * kbt;
    }

    auto eval_gloc_delta = [&](const Eigen::VectorXcd& sig_vec, Eigen::VectorXcd& gl_out, Eigen::VectorXcd& dl_out) {
        gl_out.resize(n_iw);
        dl_out.resize(n_iw);
        for (int n = 0; n < n_iw; ++n) {
            const cd zeta = cd(mu_meV, wn(n)) - sig_vec(n);
            if (lattice == "bethe") {
                const cd gl = bethe_hilbert_transform_scalar(zeta, d_bw);
                gl_out(n) = gl;
                dl_out(n) = (t_meV * t_meV) * gl;
            } else {
                cd acc(0.0, 0.0);
                for (int m = 0; m < kSquareNy; ++m) {
                    const double cy = sq_cy(m);
                    const cd a_m = zeta + cd(2.0 * t_meV * cy, 0.0);
                    const double b_m = 2.0 * t_meV + 4.0 * t_prime_meV * cy;
                    cd rt = std::sqrt(a_m - cd(b_m, 0.0)) * std::sqrt(a_m + cd(b_m, 0.0));
                    if (std::imag(rt) * std::imag(a_m) < 0.0) rt = -rt;
                    acc += cd(1.0, 0.0) / rt;
                }
                const cd gl = acc / static_cast<double>(kSquareNy);
                gl_out(n) = gl;
                dl_out(n) = zeta - (cd(1.0, 0.0) / gl);
            }
        }
    };

    auto build_star_cluster = [&](const Eigen::VectorXd& eb, const Eigen::VectorXd& vb) {
        FermionClusterInputCpp cl;
        cl.n_orb = 1 + n_bath;
        cl.onsite_up_meV.assign(static_cast<std::size_t>(1 + n_bath), 0.0);
        cl.onsite_dn_meV.assign(static_cast<std::size_t>(1 + n_bath), 0.0);
        cl.hubbard_u_meV.assign(static_cast<std::size_t>(1 + n_bath), 0.0);
        cl.onsite_up_meV[0] = -mu_meV;
        cl.onsite_dn_meV[0] = -mu_meV;
        cl.hubbard_u_meV[0] = U_meV;
        for (int k = 0; k < n_bath; ++k) {
            cl.onsite_up_meV[static_cast<std::size_t>(1 + k)] = eb(k);
            cl.onsite_dn_meV[static_cast<std::size_t>(1 + k)] = eb(k);
            if (std::abs(vb(k)) > 1.0e-15) {
                cl.hop_up.push_back({0, 1 + k, vb(k)});
                cl.hop_dn.push_back({0, 1 + k, vb(k)});
            }
        }
        return cl;
    };

    Eigen::VectorXd eb(n_bath), vb(n_bath);
    bool warm = false;
    if (init_bath_eps && init_bath_v && init_bath_eps->size() == n_bath && init_bath_v->size() == n_bath) {
        eb = *init_bath_eps;
        vb = *init_bath_v;
        warm = true;
    } else {
        Eigen::VectorXcd sig0(n_iw);
        if (initial_guess == "insulating" || initial_guess == "mott" || initial_guess == "atomic") {
            for (int n = 0; n < n_iw; ++n) {
                sig0(n) = cd(0.5 * U_meV, 0.0) + cd(0.25 * U_meV * U_meV, 0.0) / cd(0.0, wn(n));
            }
        } else {
            sig0.setConstant(cd(is_bip_ph ? (0.5 * U_meV) : 0.0, 0.0));
        }
        Eigen::VectorXcd gl0, dl0;
        eval_gloc_delta(sig0, gl0, dl0);
        auto bf0 = fit_star_bath_multistart_cpp(
            wn, dl0, n_bath, std::max(0.2, d_bw), ph_sym, weight_power, fit_target,
            eps_imp_rel, nullptr, nullptr, n_fit_matsubara, std::max(4, n_multistart), 90, seed
        );
        eb = bf0.eps_bath;
        vb = bf0.v_bath;
    }

    const double mix = std::clamp(mixing, 0.05, 1.0);
    Eigen::VectorXd temp_vec = Eigen::VectorXd::Constant(1, temperature_K);
    Eigen::VectorXd w_dummy = Eigen::VectorXd::Zero(1);
    Eigen::VectorXd tau_dummy(2);
    tau_dummy << 0.0, 1.0;
    const std::string imp_method = (n_bath <= 6) ? "exact_sector_lehmann" : "sector_ftlm";

    Eigen::VectorXcd delta_bath_cur = star_hybridization_eval_cpp(wn, eb, vb);
    EdDmftRunResultCpp out;
    out.warm_started = warm;
    out.half_bandwidth_meV = d_bw;
    out.dos_second_moment_meV2 = m2_dos;
    out.mu_meV = mu_meV;
    out.enforce_ph_symmetry = ph_sym;

    double last_cost = 0.0;
    double last_spread = 0.0;
    int it_used = 0;
    bool converged = false;
    const int n_cmp = std::min(n_iw, std::max(8, n_fit_matsubara));
    auto run_h = current_thread_run_handle();

    for (int it = 1; it <= std::max(1, max_iter); ++it) {
        if (tls_stop_requested()) {
            if (run_h && !run_h->in_worker_pool()) run_h->check_or_throw_stopped();
            break;
        }
        it_used = it;
        auto cl_it = build_star_cluster(eb, vb);
        auto fg_it = solve_fermion_sector_greens_cpp(
            cl_it, temp_vec, {0}, true, imp_method, n_iw, w_dummy, eta_broadening_meV, tau_dummy,
            false, false, 65536, 256, 48, 8, 4, seed + static_cast<uint64_t>(it)
        );
        const Eigen::VectorXcd db_it = star_hybridization_eval_cpp(wn, eb, vb);
        Eigen::VectorXcd sig_imp(n_iw);
        for (int n = 0; n < n_iw; ++n) {
            const cd g0_inv = cd(-eps_imp_rel, wn(n)) - db_it(n);
            const cd gf = fg_it.greens_matsubara[static_cast<std::size_t>(n)];
            sig_imp(n) = g0_inv - (cd(1.0, 0.0) / gf);
            if (ph_sym) {
                sig_imp(n) = cd(0.5 * U_meV, std::imag(sig_imp(n)));
            }
        }

        Eigen::VectorXcd g_loc, delta_new;
        eval_gloc_delta(sig_imp, g_loc, delta_new);
        const double delta_diff = (delta_new.head(n_cmp) - delta_bath_cur.head(n_cmp)).cwiseAbs().maxCoeff();
        const double z_cur = 1.0 / std::max(1.0e-12, 1.0 - std::imag(sig_imp(0)) / wn(0));

        const Eigen::VectorXcd delta_mixed = (it > 1) ? ((1.0 - mix) * delta_bath_cur + mix * delta_new) : delta_new;
        auto bf = fit_star_bath_multistart_cpp(
            wn, delta_mixed, n_bath, std::max(0.2, d_bw), ph_sym, weight_power, fit_target,
            eps_imp_rel, &eb, &vb, n_fit_matsubara, std::max(4, n_multistart), 90,
            seed + static_cast<uint64_t>(31 * it)
        );
        last_cost = bf.best_cost;
        last_spread = bf.multistart_spread;
        const Eigen::VectorXcd delta_bath_next = star_hybridization_eval_cpp(wn, bf.eps_bath, bf.v_bath);
        const double bath_step_diff = (delta_bath_next.head(n_cmp) - delta_bath_cur.head(n_cmp)).cwiseAbs().maxCoeff();

        out.history.push_back({
            static_cast<double>(it),
            delta_diff,
            bath_step_diff,
            z_cur,
            fg_it.double_occupancies(0, 0),
            last_cost,
        });
        eb = std::move(bf.eps_bath);
        vb = std::move(bf.v_bath);
        delta_bath_cur = delta_bath_next;

        if (run_h && !run_h->in_worker_pool()) {
            run_h->publish_krylov_iter("ed_dmft_scf", n_bath, it, max_iter, z_cur, 1.0, bath_step_diff);
        }
        if (bath_step_diff <= tol_meV && (it >= 2 || std::abs(U_meV) <= 1.0e-13)) {
            converged = true;
            break;
        }
    }

    Eigen::VectorXd tau_full = Eigen::VectorXd::LinSpaced(41, 0.0, 1.0);
    auto cl_fin = build_star_cluster(eb, vb);
    out.final_impurity_greens = solve_fermion_sector_greens_cpp(
        cl_fin, temp_vec, {0}, true, imp_method, n_iw, omegas_meV, eta_broadening_meV, tau_full,
        true, false, 65536, 256, 48, 10, 4, seed + 999ULL
    );

    out.delta_bath_matsubara_meV = star_hybridization_eval_cpp(wn, eb, vb);
    out.g_imp_matsubara.resize(n_iw);
    out.self_energy_matsubara_meV.resize(n_iw);
    for (int n = 0; n < n_iw; ++n) {
        const cd gf = out.final_impurity_greens.greens_matsubara[static_cast<std::size_t>(n)];
        out.g_imp_matsubara(n) = gf;
        const cd g0_inv = cd(-eps_imp_rel, wn(n)) - out.delta_bath_matsubara_meV(n);
        cd sig = g0_inv - (cd(1.0, 0.0) / gf);
        if (ph_sym) sig = cd(0.5 * U_meV, std::imag(sig));
        out.self_energy_matsubara_meV(n) = sig;
    }
    eval_gloc_delta(out.self_energy_matsubara_meV, out.g_loc_matsubara, out.delta_target_matsubara_meV);

    out.converged = converged;
    out.iterations_used = it_used;
    out.bath_energies_meV = eb;
    out.bath_hybridizations_meV = vb;
    out.matsubara_omegas_meV = wn;
    out.quasiparticle_weight_z = 1.0 / std::max(1.0e-12, 1.0 - std::imag(out.self_energy_matsubara_meV(0)) / wn(0));
    out.occupancy = out.final_impurity_greens.occupancies(0, 0) + out.final_impurity_greens.occupancies_opposite_spin(0, 0);
    out.double_occupancy = out.final_impurity_greens.double_occupancies(0, 0);
    out.local_moment_s2 = std::max(0.0, 0.75 * (out.occupancy - 2.0 * out.double_occupancy));
    out.chi_local_kubo_emu_per_mol = out.final_impurity_greens.chi_orb0_local_kubo_emu_per_mol(0);
    out.self_consistency_delta_diff_meV =
        (out.delta_target_matsubara_meV.head(n_cmp) - out.delta_bath_matsubara_meV.head(n_cmp)).cwiseAbs().maxCoeff();
    out.gloc_gimp_matsubara_max_diff =
        (out.g_loc_matsubara.head(n_cmp) - out.g_imp_matsubara.head(n_cmp)).cwiseAbs().maxCoeff();
    // Compute fixed-point bath_fit_cost against unmixed out.delta_target_matsubara_meV (independent of mixing)
    {
        const int n_fit_fin = std::min(n_iw, std::max(1, n_fit_matsubara));
        const bool use_g0_fin = (fit_target == "weiss_g0" || fit_target == "g0" || fit_target == "weiss");
        double acc_cost = 0.0;
        for (int n = 0; n < n_fit_fin; ++n) {
            const double w_n = wn(n);
            const double wt = std::pow(std::max(1.0e-8, w_n), -weight_power);
            cd diff;
            if (use_g0_fin) {
                const cd g0_b = cd(1.0, 0.0) / (cd(-eps_imp_rel, w_n) - out.delta_bath_matsubara_meV(n));
                const cd g0_t = cd(1.0, 0.0) / (cd(-eps_imp_rel, w_n) - out.delta_target_matsubara_meV(n));
                diff = g0_b - g0_t;
            } else {
                diff = out.delta_bath_matsubara_meV(n) - out.delta_target_matsubara_meV(n);
            }
            acc_cost += wt * std::norm(diff);
        }
        out.bath_fit_cost = acc_cost / static_cast<double>(n_fit_fin);
    }
    out.bath_fit_multistart_spread = last_spread;
    out.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return out;
}

struct EdDmftScanPointCpp {
    double param_value = 0.0;
    bool converged = false;
    bool warm_started = false;
    int iterations_used = 0;
    double quasiparticle_weight_z = 0.0;
    double occupancy = 0.0;
    double double_occupancy = 0.0;
    double local_moment_s2 = 0.0;
    double chi_local_kubo_emu_per_mol = 0.0;
    double self_consistency_delta_diff_meV = 0.0;
    double gloc_gimp_matsubara_max_diff = 0.0;
    double bath_fit_cost = 0.0;
    Eigen::VectorXd bath_energies_meV;
    Eigen::VectorXd bath_hybridizations_meV;
};

struct EdDmftStmIncumbent : public CampsStmIncumbentBase {
    EdDmftScanPointCpp summary;
};

struct EdDmftScanStmResultCpp {
    std::string param_name;
    int n_points = 0;
    int64_t stm_commits = 0;
    int64_t coop_improvements = 0;
    double elapsed_s = 0.0;
    std::vector<EdDmftScanPointCpp> points;
};

// Lock-free `kamestm` cooperative multi-point ED-DMFT scan across `U_meV`, `temperature_K`, or `mu_meV`!
inline EdDmftScanStmResultCpp scan_ed_dmft_stm_cpp(
    const std::string& param_name,
    const std::vector<double>& values,
    double base_U_meV,
    double base_t_meV,
    double base_t_prime_meV,
    bool auto_half_filled_mu,
    double base_mu_meV,
    double base_temperature_K,
    const std::string& lattice,
    int n_bath,
    int n_matsubara,
    int n_fit_matsubara,
    double weight_power,
    const std::string& fit_target,
    const std::string& initial_guess,
    double mixing,
    int max_iter,
    double tol_meV,
    int n_multistart,
    int coop_rounds,
    uint64_t seed
) {
    using NodeT = CampsFieldStmNode;
    using Shot = Transactional::Snapshot<NodeT>;
    using Tr = Transactional::Transaction<NodeT>;

    const auto t_start = std::chrono::steady_clock::now();
    const int n_pts = static_cast<int>(values.size());
    if (n_pts == 0) {
        return {param_name, 0, 0, 0, 0.0, {}};
    }

    std::vector<std::shared_ptr<NodeT>> stm_nodes(static_cast<std::size_t>(n_pts));
    Eigen::VectorXd vals_vec(n_pts);
    for (int i = 0; i < n_pts; ++i) {
        stm_nodes[static_cast<std::size_t>(i)].reset(NodeT::create<NodeT>());
        vals_vec(i) = values[static_cast<std::size_t>(i)];
    }

    auto eval_pt = [&](int idx, const EdDmftStmIncumbent* warm_nb) -> local_shared_ptr<EdDmftStmIncumbent> {
        const double val = values[static_cast<std::size_t>(idx)];
        double u_i = base_U_meV;
        double t_k = base_temperature_K;
        double mu_i = base_mu_meV;
        if (param_name == "U_meV" || param_name == "U") {
            u_i = val;
            if (auto_half_filled_mu) mu_i = 0.5 * u_i;
        } else if (param_name == "temperature_K" || param_name == "T") {
            t_k = val;
            if (auto_half_filled_mu) mu_i = 0.5 * u_i;
        } else if (param_name == "mu_meV" || param_name == "mu") {
            mu_i = val;
        } else {
            throw std::invalid_argument("scan_ed_dmft_stm_cpp: param_name must be 'U_meV', 'temperature_K', or 'mu_meV'");
        }

        const Eigen::VectorXd* p_eb = nullptr;
        const Eigen::VectorXd* p_vb = nullptr;
        if (warm_nb && warm_nb->summary.converged && warm_nb->summary.bath_energies_meV.size() == n_bath) {
            p_eb = &warm_nb->summary.bath_energies_meV;
            p_vb = &warm_nb->summary.bath_hybridizations_meV;
        }
        Eigen::VectorXd w_min = Eigen::VectorXd::Zero(1);
        EdDmftRunResultCpp r = run_ed_dmft_cpp(
            u_i, base_t_meV, base_t_prime_meV, mu_i, t_k, lattice, n_bath,
            n_matsubara, n_fit_matsubara, weight_power, fit_target, -1,
            initial_guess, p_eb, p_vb, mixing, max_iter, tol_meV, 0.08, w_min,
            n_multistart, seed + static_cast<uint64_t>(97 * idx)
        );
        local_shared_ptr<EdDmftStmIncumbent> inc(new EdDmftStmIncumbent());
        inc->summary.param_value = val;
        inc->summary.converged = r.converged;
        inc->summary.warm_started = r.warm_started;
        inc->summary.iterations_used = r.iterations_used;
        inc->summary.quasiparticle_weight_z = r.quasiparticle_weight_z;
        inc->summary.occupancy = r.occupancy;
        inc->summary.double_occupancy = r.double_occupancy;
        inc->summary.local_moment_s2 = r.local_moment_s2;
        inc->summary.chi_local_kubo_emu_per_mol = r.chi_local_kubo_emu_per_mol;
        inc->summary.self_consistency_delta_diff_meV = r.self_consistency_delta_diff_meV;
        inc->summary.gloc_gimp_matsubara_max_diff = r.gloc_gimp_matsubara_max_diff;
        inc->summary.bath_fit_cost = r.bath_fit_cost;
        inc->summary.bath_energies_meV = r.bath_energies_meV;
        inc->summary.bath_hybridizations_meV = r.bath_hybridizations_meV;
        inc->energy = (r.converged ? 0.0 : 1.0e3) + r.self_consistency_delta_diff_meV + 0.1 * r.bath_fit_cost;
        inc->physical_energy = r.quasiparticle_weight_z;
        inc->max_bond_dim_used = r.iterations_used;
        return inc;
    };

    const int max_w = static_cast<int>(std::min<unsigned>(effective_worker_threads(), 16U));
    auto run_h = current_thread_run_handle();
    auto done_p1 = std::make_shared<std::atomic<int>>(0);
    auto task_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
    for (int i = 0; i < n_pts; ++i) task_q->push(static_cast<uint64_t>(i + 1));

    std::mutex exc_mtx;
    std::exception_ptr worker_exc = nullptr;
    std::atomic<bool> has_exc{false};
    const int nw1 = std::min(n_pts, std::max(1, max_w));

    auto p1_fn = [&]() {
        StmRunHandleCpp::WorkerPoolGuard pg(run_h.get());
        Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
        try {
            while (!has_exc.load(std::memory_order_acquire) && !(run_h && run_h->stop_requested()) &&
                   done_p1->load(std::memory_order_acquire) < n_pts) {
                const uint64_t tok = task_q->atomicPopAny();
                if (tok == 0ULL) {
                    if (has_exc.load(std::memory_order_acquire) || (run_h && run_h->stop_requested())) break;
                    pause4spin();
                    std::this_thread::yield();
                    continue;
                }
                const int i = static_cast<int>(tok - 1ULL);
                // Pass 1 evaluates every point deterministically from `initial_guess` (independent of thread count)
                auto cand = eval_pt(i, nullptr);
                stm_nodes[static_cast<std::size_t>(i)]->iterate_commit_while([&](Tr& txn) -> bool {
                    auto& pl = txn[*stm_nodes[static_cast<std::size_t>(i)]];
                    if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1.0e-15) return false;
                    pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                    pl.generation += 1;
                    return true;
                });
                done_p1->fetch_add(1, std::memory_order_release);
            }
        } catch (...) {
            has_exc.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> lk(exc_mtx);
            if (!worker_exc) worker_exc = std::current_exception();
        }
    };
    {
        std::vector<std::thread> pool;
        for (int w = 1; w < nw1; ++w) pool.emplace_back(p1_fn);
        p1_fn();
        for (auto& th : pool) th.join();
    }
    if (worker_exc) std::rethrow_exception(worker_exc);

    if (n_pts >= 2 && coop_rounds > 0) {
        for (int rd = 0; rd < coop_rounds; ++rd) {
            // Freeze round-(rd-1) incumbents so cooperative warm-starting is 100% deterministic across thread counts
            std::vector<local_shared_ptr<CampsStmIncumbentBase>> snap_inc(static_cast<std::size_t>(n_pts));
            for (int i = 0; i < n_pts; ++i) {
                Shot s_i(*stm_nodes[static_cast<std::size_t>(i)]);
                snap_inc[static_cast<std::size_t>(i)] = s_i[*stm_nodes[static_cast<std::size_t>(i)]].incumbent;
            }
            std::vector<uint64_t> ctoks;
            for (int i = 0; i < n_pts; ++i) {
                if (i > 0) ctoks.push_back((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i - 1));
                if (i + 1 < n_pts) ctoks.push_back((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i + 1));
            }
            const int ccnt = static_cast<int>(ctoks.size());
            auto cq = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
            for (uint64_t ct : ctoks) cq->push(ct);
            auto done_c = std::make_shared<std::atomic<int>>(0);
            const int nwc = std::min(ccnt, std::max(1, max_w));
            auto coop_fn = [&]() {
                StmRunHandleCpp::WorkerPoolGuard pg(run_h.get());
                Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
                try {
                    while (!has_exc.load(std::memory_order_acquire) && !(run_h && run_h->stop_requested()) &&
                           done_c->load(std::memory_order_acquire) < ccnt) {
                        const uint64_t tok = cq->atomicPopAny();
                        if (tok == 0ULL) {
                            if (has_exc.load(std::memory_order_acquire) || (run_h && run_h->stop_requested())) break;
                            pause4spin();
                            std::this_thread::yield();
                            continue;
                        }
                        const int i = static_cast<int>((tok >> 16) & 0xFFFFULL);
                        const int nb = static_cast<int>(tok & 0xFFFFULL);
                        const auto& cur_b = snap_inc[static_cast<std::size_t>(i)];
                        const auto& nb_b = snap_inc[static_cast<std::size_t>(nb)];
                        if (nb_b) {
                            const auto* nb_st = static_cast<const EdDmftStmIncumbent*>(nb_b.get());
                            const auto* cur_st = cur_b ? static_cast<const EdDmftStmIncumbent*>(cur_b.get()) : nullptr;
                            if (nb_st->summary.converged && (!cur_st || !cur_st->summary.converged)) {
                                auto cand = eval_pt(i, nb_st);
                                stm_nodes[static_cast<std::size_t>(i)]->iterate_commit_while([&](Tr& txn) -> bool {
                                    auto& pl = txn[*stm_nodes[static_cast<std::size_t>(i)]];
                                    if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1.0e-15) return false;
                                    pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                                    pl.generation += 1;
                                    pl.coop_improvements += 1;
                                    return true;
                                });
                            }
                        }
                        done_c->fetch_add(1, std::memory_order_release);
                    }
                } catch (...) {
                    has_exc.store(true, std::memory_order_release);
                    std::lock_guard<std::mutex> lk(exc_mtx);
                    if (!worker_exc) worker_exc = std::current_exception();
                }
            };
            std::vector<std::thread> pool;
            for (int w = 1; w < nwc; ++w) pool.emplace_back(coop_fn);
            coop_fn();
            for (auto& th : pool) th.join();
            if (worker_exc) std::rethrow_exception(worker_exc);
        }
    }

    EdDmftScanStmResultCpp out;
    out.param_name = param_name;
    out.n_points = n_pts;
    out.points.resize(static_cast<std::size_t>(n_pts));
    for (int i = 0; i < n_pts; ++i) {
        out.stm_commits += static_cast<int64_t>(stm_nodes[static_cast<std::size_t>(i)]->numTransactionsCommitted());
        Shot shot(*stm_nodes[static_cast<std::size_t>(i)]);
        const auto& pl = shot[*stm_nodes[static_cast<std::size_t>(i)]];
        out.coop_improvements += static_cast<int64_t>(pl.coop_improvements);
        if (pl.incumbent) {
            out.points[static_cast<std::size_t>(i)] = static_cast<const EdDmftStmIncumbent*>(pl.incumbent.get())->summary;
        }
    }
    out.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return out;
}

}  // namespace equipoise
