// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// Polarization-Resolved Loudon-Fleury Magnetic Raman & Kramers-Heisenberg / UCL Core-Hole RIXS
// C++20 Multi-Core Kernels (`equipoise_cpp`: `rixs_raman_eigen.hpp`)
// ============================================================================================
//
// Provides three matrix-free / tensor-network spectroscopic engines over `BitPackedPauliSumCpp`:
//   1. `run_pauli_operator_lanczos_spectrum_impl` (`P <= 18`):
//      Matrix-free `2^P` ground state `|Psi_0>` (exact dense `SelfAdjointEigenSolver` for `P <= 9`
//      handling arbitrary ground-state degeneracy, reorthogonalized Lanczos for `10 <= P <= 18`)
//      followed by Lanczos continued-fraction spectral poles & weights of `(O - <O>_0) |Psi_0>`
//      for any Hermitian `BitPackedPauliSumCpp` probe `O` (Loudon-Fleury Raman or UCL RIXS).
//   2. `run_camps_pauli_operator_chebyshev_impl` (`P <= 64`, beyond ED!):
//      Disentangles `|Psi_0> = C_0 |Phi_0>` via 20-coset `Cl_2` + stabilizer flux `CAMPS`, conjugates
//      `tilde_O = C_0^dag O C_0` (`BitPackedPauliSumCpp` with zero MPO blowup), projects
//      `|chi_0> = (tilde_O - <Phi_0 | tilde_O | Phi_0>) |Phi_0>` via prefix/suffix-collapsed
//      asymmetric Pauli-slab 2-site tangent fitting, and evaluates Jackson-damped Chebyshev moments
//      `mu_n = <chi_0 | T_n(tilde_H) | chi_0>` using the rigorous two-sided 2-qubit Weyl interval.
//   3. `run_kramers_heisenberg_rixs_ed_impl` (`P <= 14`):
//      Full core-hole intermediate-state Kramers-Heisenberg RIXS & XAS solver evaluating
//      `G_c^{(j)}(omega_in) |phi> = (E_0 + omega_in - H_int^{(j)} + i * Gamma_c)^{-1} |phi>` across
//      all resonant sites `j = 0..P-1`, incident detunings `omega_in`, and both spin-conserving (SC)
//      and non-spin-conserving / spin-flip (NSC) dipole channels via stabilized complex BiCGSTAB +
//      final-state Lanczos spectral projection.

#pragma once

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mps_dynamics_eigen.hpp"

namespace equipoise {

namespace rixs_raman_detail {

using cd = std::complex<double>;
using RowMajorMatd = detail_graph_camps::RowMajorMatd;
using RowMajorMatcd = detail_graph_camps::RowMajorMatcd;

// ============================================================================
// 1. Fast Matrix-Free `2^P` Hermitian / Complex `BitPackedPauliSumCpp` Action
// ============================================================================

struct CoalescedPauliAction2P {
    int p = 0;
    uint64_t dim = 0;
    Eigen::VectorXd diag;  // pure-Z (`x_mask == 0`) diagonal entries of length `2^P`
    struct OffTerm {
        uint64_t x_mask;
        uint64_t z_mask;
        cd coeff;  // includes `i^{#(X & Z)}` and signed weight
    };
    std::vector<OffTerm> off_terms;
};

inline CoalescedPauliAction2P compile_pauli_action_2p(const BitPackedPauliSumCpp& tab) {
    const int p = tab.num_qubits;
    if (p < 1 || p > 20) {
        throw std::invalid_argument("Matrix-free 2^P Pauli action requires 1 <= P <= 20.");
    }
    CoalescedPauliAction2P out;
    out.p = p;
    out.dim = uint64_t{1} << p;
    out.diag = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(out.dim));

    std::vector<std::pair<uint64_t, double>> diag_terms;
    out.off_terms.reserve(static_cast<size_t>(tab.num_terms));
    for (int r = 0; r < tab.num_terms; ++r) {
        const double sw = tab.signed_weight(r);
        if (std::abs(sw) <= 1.0e-16) continue;
        // Qubit `q` (`0 .. P-1`) corresponds to bit `P - 1 - q` in standard statevector indexing
        // (matching `PauliSumTable.apply_to_statevector` in Python!)
        uint64_t xm = 0ULL;
        uint64_t zm = 0ULL;
        int n_y = 0;
        for (int q = 0; q < p; ++q) {
            const int pc = tab.pauli_at(r, q);
            if (pc == 0) continue;
            const uint64_t bit = uint64_t{1} << (p - 1 - q);
            if (pc == 1) {
                xm |= bit;
            } else if (pc == 2) {
                zm |= bit;
            } else {
                xm |= bit;
                zm |= bit;
                ++n_y;
            }
        }
        if (xm == 0ULL) {
            diag_terms.emplace_back(zm, sw);
        } else {
            // Note: on computational basis `|idx>`, `Y |0> = +i |1>`, `Y |1> = -i |0>`,
            // i.e. `Y |b> = +i * (-1)^b |b ^ 1> = (+i) * X * Z |b>`!
            cd ph(1.0, 0.0);
            const int ym4 = n_y & 3;
            if (ym4 == 1) ph = cd(0.0, 1.0);
            else if (ym4 == 2) ph = cd(-1.0, 0.0);
            else if (ym4 == 3) ph = cd(0.0, -1.0);
            out.off_terms.push_back({xm, zm, sw * ph});
        }
    }

    if (!diag_terms.empty()) {
        const size_t d_sz = static_cast<size_t>(out.dim);
        const int64_t work = static_cast<int64_t>(d_sz) * static_cast<int64_t>(diag_terms.size());
        parallel_for_persistent_chunks(d_sz, std::size_t{1024}, work, int64_t{32768}, [&](size_t i0, size_t i1, size_t, size_t) {
            for (size_t idx = i0; idx < i1; ++idx) {
                const uint64_t st = static_cast<uint64_t>(idx);
                double acc = 0.0;
                for (const auto& [zm, w] : diag_terms) {
                    acc += ((std::popcount(st & zm) & 1) != 0) ? -w : w;
                }
                out.diag(static_cast<Eigen::Index>(idx)) = acc;
            }
        });
    }
    return out;
}

inline void apply_pauli_action_2p(
    const CoalescedPauliAction2P& act,
    const Eigen::VectorXcd& vin,
    Eigen::VectorXcd& vout,
    bool allow_parallel = true
) {
    const size_t d_sz = static_cast<size_t>(act.dim);
    vout.resize(static_cast<Eigen::Index>(d_sz));
    auto worker = [&](size_t i0, size_t i1) {
        for (size_t idx = i0; idx < i1; ++idx) {
            const uint64_t st = static_cast<uint64_t>(idx);
            cd sum = act.diag(static_cast<Eigen::Index>(idx)) * vin(static_cast<Eigen::Index>(idx));
            for (const auto& ot : act.off_terms) {
                const uint64_t src = st ^ ot.x_mask;
                const double sgn = ((std::popcount(src & ot.z_mask) & 1) != 0) ? -1.0 : 1.0;
                sum += (sgn * ot.coeff) * vin(static_cast<Eigen::Index>(src));
            }
            vout(static_cast<Eigen::Index>(idx)) = sum;
        }
    };
    if (allow_parallel && d_sz >= 2048) {
        const int64_t work = static_cast<int64_t>(d_sz) * static_cast<int64_t>(1 + act.off_terms.size());
        parallel_for_persistent_chunks(d_sz, std::size_t{1024}, work, int64_t{32768}, [&](size_t i0, size_t i1, size_t, size_t) {
            worker(i0, i1);
        });
    } else {
        worker(0, d_sz);
    }
}

inline Eigen::MatrixXcd build_dense_matrix_2p(const CoalescedPauliAction2P& act) {
    const Eigen::Index dim = static_cast<Eigen::Index>(act.dim);
    Eigen::MatrixXcd H = Eigen::MatrixXcd::Zero(dim, dim);
    for (Eigen::Index i = 0; i < dim; ++i) {
        H(i, i) = cd(act.diag(i), 0.0);
    }
    for (const auto& ot : act.off_terms) {
        for (uint64_t src = 0; src < act.dim; ++src) {
            const uint64_t dst = src ^ ot.x_mask;
            const double sgn = ((std::popcount(src & ot.z_mask) & 1) != 0) ? -1.0 : 1.0;
            H(static_cast<Eigen::Index>(dst), static_cast<Eigen::Index>(src)) += sgn * ot.coeff;
        }
    }
    return 0.5 * (H + H.adjoint().eval());
}

// Reorthogonalized Lanczos spectral decomposition of `H - e0` starting from arbitrary vector `chi`:
// appends `(pole_energy >= 0, weight >= 0)` pairs!
inline void lanczos_poles_from_state(
    const CoalescedPauliAction2P& h_act,
    double e0,
    const Eigen::VectorXcd& chi,
    int n_krylov,
    bool allow_parallel,
    std::vector<double>& out_poles,
    std::vector<double>& out_weights
) {
    const double nrm_sq = chi.squaredNorm();
    if (nrm_sq <= 1.0e-26) return;
    const int dim = static_cast<int>(h_act.dim);
    const int m_st = std::min(std::max(16, n_krylov), dim);

    Eigen::MatrixXcd V(dim, m_st);
    V.col(0) = chi / std::sqrt(nrm_sq);
    std::vector<double> al(static_cast<size_t>(m_st), 0.0);
    std::vector<double> be(static_cast<size_t>(m_st), 0.0);
    Eigen::VectorXcd w(dim);
    int k_u = m_st;

    for (int j = 0; j < m_st; ++j) {
        apply_pauli_action_2p(h_act, V.col(j), w, allow_parallel);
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
            k_u = j + 1;
            break;
        }
        be[static_cast<size_t>(j)] = bj;
        V.col(j + 1) = w / bj;
    }

    Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(k_u, k_u);
    for (int r = 0; r < k_u; ++r) tm(r, r) = al[static_cast<size_t>(r)];
    for (int r = 0; r + 1 < k_u; ++r) {
        tm(r, r + 1) = be[static_cast<size_t>(r)];
        tm(r + 1, r) = be[static_cast<size_t>(r)];
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(tm);
    out_poles.reserve(out_poles.size() + static_cast<size_t>(k_u));
    out_weights.reserve(out_weights.size() + static_cast<size_t>(k_u));
    for (int m = 0; m < k_u; ++m) {
        const double w_m = nrm_sq * (es.eigenvectors()(0, m) * es.eigenvectors()(0, m));
        if (w_m > 1.0e-20) {
            out_poles.push_back(std::max(0.0, es.eigenvalues()(m) - e0));
            out_weights.push_back(w_m);
        }
    }
}

struct PauliOperatorLanczosOut {
    double e0 = 0.0;
    int gs_degeneracy = 1;
    double elastic_weight = 0.0;
    double inelastic_total_weight = 0.0;
    std::vector<double> poles_meV;
    std::vector<double> weights;
};

inline void find_ground_manifold_lanczos(
    const CoalescedPauliAction2P& h_act,
    double e_scale,
    int n_krylov,
    uint64_t seed,
    double& e0_out,
    std::vector<Eigen::VectorXcd>& gs_vecs,
    int max_deg = 256
) {
    const int dim = static_cast<int>(h_act.dim);
    const int m_gs = std::min(std::max(130, n_krylov), dim);
    constexpr double kPi = 3.14159265358979323846;
    gs_vecs.clear();
    e0_out = 0.0;
    uint64_t st = seed ^ 0x9E3779B97F4A7C15ULL;
    Eigen::MatrixXcd V_gs(dim, m_gs);
    Eigen::VectorXcd v0(dim);
    Eigen::VectorXcd w(dim);

    for (int k_deg = 0; k_deg < max_deg; ++k_deg) {
        if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
        for (int i = 0; i < dim; ++i) {
            const double u1 = std::max(1.0e-15, camps_parallel::splitmix64_uniform01(st));
            const double u2 = camps_parallel::splitmix64_uniform01(st);
            const double r = std::sqrt(-2.0 * std::log(u1));
            const double ang = 2.0 * kPi * u2;
            v0(i) = cd(r * std::cos(ang), r * std::sin(ang));
        }
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& u : gs_vecs) v0.noalias() -= u.dot(v0) * u;
        }
        const double nv0 = v0.norm();
        if (nv0 <= 1.0e-13) break;
        V_gs.col(0) = v0 / nv0;

        const int m_lim = std::min(m_gs, dim - static_cast<int>(gs_vecs.size()));
        if (m_lim <= 0) break;
        std::vector<double> al_g(static_cast<size_t>(m_lim), 0.0);
        std::vector<double> be_g(static_cast<size_t>(m_lim), 0.0);
        int k_g = m_lim;
        for (int j = 0; j < m_lim; ++j) {
            if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
            apply_pauli_action_2p(h_act, V_gs.col(j), w, true);
            for (const auto& u : gs_vecs) w.noalias() -= u.dot(w) * u;
            if (j > 0) w.noalias() -= be_g[static_cast<size_t>(j - 1)] * V_gs.col(j - 1);
            const double aj = std::real(V_gs.col(j).dot(w));
            al_g[static_cast<size_t>(j)] = aj;
            w.noalias() -= aj * V_gs.col(j);
            if (j > 0) {
                Eigen::VectorXcd ov = V_gs.leftCols(j + 1).adjoint() * w;
                w.noalias() -= V_gs.leftCols(j + 1) * ov;
            }
            for (const auto& u : gs_vecs) w.noalias() -= u.dot(w) * u;
            const double bj = w.norm();
            if (bj <= 1.0e-13 || j == m_lim - 1) {
                k_g = j + 1;
                break;
            }
            be_g[static_cast<size_t>(j)] = bj;
            V_gs.col(j + 1) = w / bj;
        }

        Eigen::MatrixXd tm_g = Eigen::MatrixXd::Zero(k_g, k_g);
        for (int r = 0; r < k_g; ++r) tm_g(r, r) = al_g[static_cast<size_t>(r)];
        for (int r = 0; r + 1 < k_g; ++r) {
            tm_g(r, r + 1) = be_g[static_cast<size_t>(r)];
            tm_g(r + 1, r) = be_g[static_cast<size_t>(r)];
        }
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_g(tm_g);
        const double ek = es_g.eigenvalues()(0);
        Eigen::VectorXcd psi = V_gs.leftCols(k_g) * es_g.eigenvectors().col(0).cast<cd>();
        if (k_deg == 0) {
            e0_out = ek;
            psi.normalize();
            gs_vecs.push_back(std::move(psi));
        } else {
            const double deg_tol = 1.0e-7 * std::max({1.0e-12, std::abs(e0_out), e_scale});
            if (ek < e0_out - deg_tol) {
                // Rare: refined lower ground state found; reset manifold
                e0_out = ek;
                gs_vecs.clear();
                psi.normalize();
                gs_vecs.push_back(std::move(psi));
            } else if (std::abs(ek - e0_out) <= deg_tol) {
                for (int pass = 0; pass < 2; ++pass) {
                    for (const auto& u : gs_vecs) psi.noalias() -= u.dot(psi) * u;
                }
                const double npsi = psi.norm();
                if (npsi > 1.0e-8) {
                    gs_vecs.push_back(psi / npsi);
                } else {
                    break;
                }
            } else {
                break;
            }
        }
    }
}

inline PauliOperatorLanczosOut run_pauli_operator_lanczos_spectrum_impl(
    const BitPackedPauliSumCpp& h_phys,
    const BitPackedPauliSumCpp& op_phys,
    const BitPackedPauliSumCpp& op_im_phys,  // optional (`O = op_phys - i * op_im_phys`)
    int n_krylov,
    uint64_t seed
) {
    const int p = h_phys.num_qubits;
    if (p < 2 || p > 18) {
        throw std::invalid_argument("run_pauli_operator_lanczos_spectrum_cpp requires 2 <= P <= 18.");
    }
    double h_w_sum = 0.0;
    for (int r = 0; r < h_phys.num_terms; ++r) h_w_sum += std::abs(h_phys.weights[static_cast<size_t>(r)]);
    const double e_scale = std::max(1.0e-12, h_w_sum / static_cast<double>(std::max(1, p)));

    const CoalescedPauliAction2P h_act = compile_pauli_action_2p(h_phys);
    const CoalescedPauliAction2P op_act = compile_pauli_action_2p(op_phys);
    const bool has_im = (op_im_phys.num_terms > 0);
    const CoalescedPauliAction2P op_im_act = has_im ? compile_pauli_action_2p(op_im_phys) : CoalescedPauliAction2P{};
    PauliOperatorLanczosOut out;

    if (p <= 9) {
        // Exact dense diagonalization handling arbitrary topological / symmetry ground-state degeneracy!
        const Eigen::MatrixXcd hd = build_dense_matrix_2p(h_act);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(hd);
        out.e0 = es.eigenvalues()(0);
        const double deg_tol = 1.0e-9 * std::max({1.0e-12, std::abs(out.e0), e_scale});
        std::vector<int> gs_cols;
        for (int c = 0; c < es.eigenvalues().size(); ++c) {
            if (std::abs(es.eigenvalues()(c) - out.e0) <= deg_tol) gs_cols.push_back(c);
        }
        out.gs_degeneracy = std::max(1, static_cast<int>(gs_cols.size()));
        const double inv_deg = 1.0 / static_cast<double>(out.gs_degeneracy);

        Eigen::VectorXd w_by_eig = Eigen::VectorXd::Zero(es.eigenvalues().size());
        Eigen::VectorXcd op_psi, op_im_psi;
        for (int gc : gs_cols) {
            const Eigen::VectorXcd psi0 = es.eigenvectors().col(gc);
            apply_pauli_action_2p(op_act, psi0, op_psi, false);
            if (has_im) {
                apply_pauli_action_2p(op_im_act, psi0, op_im_psi, false);
                op_psi.noalias() -= cd(0.0, 1.0) * op_im_psi;
            }
            const Eigen::VectorXcd ov = es.eigenvectors().adjoint() * op_psi;
            w_by_eig.noalias() += inv_deg * ov.cwiseAbs2();
        }
        for (int c = 0; c < es.eigenvalues().size(); ++c) {
            const double de = es.eigenvalues()(c) - out.e0;
            if (de <= deg_tol) {
                out.elastic_weight += w_by_eig(c);
            } else if (w_by_eig(c) > 1.0e-20) {
                out.poles_meV.push_back(de);
                out.weights.push_back(w_by_eig(c));
                out.inelastic_total_weight += w_by_eig(c);
            }
        }
        return out;
    }

    // Matrix-free deflated multi-start Lanczos ground-state manifold for `10 <= P <= 18`
    std::vector<Eigen::VectorXcd> gs_vecs;
    find_ground_manifold_lanczos(h_act, e_scale, n_krylov, seed, out.e0, gs_vecs, 256);
    out.gs_degeneracy = std::max(1, static_cast<int>(gs_vecs.size()));
    const double inv_deg = 1.0 / static_cast<double>(out.gs_degeneracy);
    const double el_pole_tol = 1.0e-7 * std::max({1.0e-12, std::abs(out.e0), e_scale});

    Eigen::VectorXcd op_psi0, op_im_psi0;
    for (const auto& psi0 : gs_vecs) {
        apply_pauli_action_2p(op_act, psi0, op_psi0, true);
        if (has_im) {
            apply_pauli_action_2p(op_im_act, psi0, op_im_psi0, true);
            op_psi0.noalias() -= cd(0.0, 1.0) * op_im_psi0;
        }
        // Project out the entire degenerate ground manifold for inelastic weight
        for (const auto& ug : gs_vecs) {
            const cd cg = ug.dot(op_psi0);
            out.elastic_weight += inv_deg * std::norm(cg);
            op_psi0.noalias() -= cg * ug;
        }
        std::vector<double> raw_p, raw_w;
        lanczos_poles_from_state(h_act, out.e0, op_psi0, n_krylov, true, raw_p, raw_w);
        for (size_t i = 0; i < raw_p.size(); ++i) {
            const double wi = inv_deg * raw_w[i];
            if (raw_p[i] <= el_pole_tol) {
                out.elastic_weight += wi;
            } else {
                out.poles_meV.push_back(raw_p[i]);
                out.weights.push_back(wi);
                out.inelastic_total_weight += wi;
            }
        }
    }
    return out;
}

// ============================================================================
// 2. Large-Cluster (`P <= 64`) `CAMPS` Chebyshev-MPS General Pauli-Sum Probe
// ============================================================================

struct CampsOperatorChebyshevOut {
    double e0 = 0.0;
    double e_weyl_upper = 0.0;
    double a_scale = 1.0;
    double b_shift = 0.0;
    double gs_half_cut_entropy = 0.0;
    int gs_disentangle_moves = 0;
    int gs_num_clifford_gates = 0;
    double elastic_mean = 0.0;
    double inelastic_static_weight = 0.0;
    double max_dyn_entropy = 0.0;
    double max_trunc_weight = 0.0;
    double max_doubling_audit_error = 0.0;
    std::vector<double> moments;  // `(n_cheb,)` real moments `<chi_0 | T_n(tilde_H) | chi_0>`
};

inline CampsOperatorChebyshevOut run_camps_pauli_operator_chebyshev_impl(
    const BitPackedPauliSumCpp& h_phys,
    const BitPackedPauliSumCpp& stab_phys,
    const BitPackedPauliSumCpp& op_phys,
    int chi_gs,
    int chi_dyn,
    int n_cheb,
    int gs_sweeps,
    int gs_polish_sweeps,
    int gs_trials,
    int gs_mode,
    int n_fit_sweeps,
    uint64_t seed
) {
    using namespace mps_dyn_detail;
    const int n_mom = std::max(4, n_cheb);

    PreparedCampsGroundStateCpp prep = prepare_camps_ground_state(
        h_phys, stab_phys, chi_gs, gs_sweeps, gs_polish_sweeps, gs_trials, gs_mode, seed
    );

    const double e_scale_ref = std::max(
        std::abs(prep.e0),
        std::max(std::abs(prep.e_weyl_upper), std::abs(prep.e_weyl_lower))
    );
    const double e_span_min = std::max(1.0e-12, 1.0e-6 * e_scale_ref);
    const double w_hi = std::max(e_span_min, prep.e_weyl_upper - prep.e0);
    const double w_lo = std::min(0.0, prep.e_weyl_lower - prep.e0);
    constexpr double eps_margin = 0.03;
    const double b_shift = 0.5 * (w_hi + w_lo);
    const double a_scale = 0.5 * (w_hi - w_lo) / (1.0 - eps_margin);

    // Conjugate probe `op_phys` into the identical ground-state Clifford frame `C_0`:
    // `tilde_O = C_0^dag O C_0` (exact rank-1 `BitPackedPauliSumCpp`, zero MPO blowup!)
    BitPackedPauliSumCpp op_eff = op_phys;
    if (!prep.clifford_gates.empty()) {
        op_eff.conjugate_gates_in_place(prep.clifford_gates, true);
    }
    const double mean_op = camps_parallel::eval_pauli_expectations(op_eff, prep.phi0).sum();

    const PauliSupportMasksCpp op_masks = build_pauli_support_masks(op_eff);
    const PauliSupportMasksCpp heff_masks = build_pauli_support_masks(prep.h_eff);

    // Variationally fit `|chi_0> = (tilde_O - <tilde_O>_0) |Phi_0> = nu_0 |hat_t_0>`
    std::vector<SiteTensor> hat_t0;
    double s0 = 0.0, tr0 = 0.0;
    const double nu0 = chebyshev_variational_step_mps(
        op_eff,
        op_masks,
        1.0,
        -mean_op,
        prep.phi0,
        0.0,
        nullptr,
        std::max(4, chi_dyn),
        std::max(2, n_fit_sweeps + 1),
        seed ^ 0xA24BAED4963EE407ULL,
        hat_t0,
        s0,
        tr0
    );

    CampsOperatorChebyshevOut out;
    out.e0 = prep.e0;
    out.e_weyl_upper = prep.e_weyl_upper;
    out.a_scale = a_scale;
    out.b_shift = b_shift;
    out.gs_half_cut_entropy = prep.gs_half_cut_entropy;
    out.gs_disentangle_moves = prep.gs_disentangle_moves;
    out.gs_num_clifford_gates = prep.gs_num_clifford_gates;
    out.elastic_mean = mean_op;
    out.inelastic_static_weight = nu0 * nu0;
    out.max_dyn_entropy = s0;
    out.max_trunc_weight = tr0;
    out.moments.assign(static_cast<size_t>(n_mom), 0.0);
    if (nu0 <= 1.0e-15) return out;

    std::vector<double> nu_hist(static_cast<size_t>(n_mom), 0.0);
    nu_hist[0] = nu0;
    out.moments[0] = nu0 * nu0;

    std::vector<SiteTensor> hat_prev = hat_t0;
    double nu_prev = nu0;
    std::vector<SiteTensor> hat_cur;
    double s1 = 0.0, tr1 = 0.0;
    double nu_cur = chebyshev_variational_step_mps(
        prep.h_eff,
        heff_masks,
        nu_prev / a_scale,
        -nu_prev * (prep.e0 + b_shift) / a_scale,
        hat_prev,
        0.0,
        nullptr,
        chi_dyn,
        n_fit_sweeps,
        seed ^ 0x9FB21C651E98DF25ULL,
        hat_cur,
        s1,
        tr1
    );
    out.max_dyn_entropy = std::max(out.max_dyn_entropy, s1);
    out.max_trunc_weight = std::max(out.max_trunc_weight, tr1);
    nu_hist[1] = nu_cur;
    if (nu_cur > 1.0e-28) {
        out.moments[1] = (nu0 * nu_cur) * std::real(mps_inner_product(hat_t0, hat_cur));
    }

    for (int n = 1; n + 1 < n_mom; ++n) {
        if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
        if (nu_cur <= 1.0e-28 && nu_prev <= 1.0e-28) break;
        std::vector<SiteTensor> hat_nxt;
        double sn = 0.0, trn = 0.0;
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
            seed ^ (0xC6BC279692B5C323ULL * static_cast<uint64_t>(n + 2)),
            hat_nxt,
            sn,
            trn
        );
        out.max_dyn_entropy = std::max(out.max_dyn_entropy, sn);
        out.max_trunc_weight = std::max(out.max_trunc_weight, trn);
        nu_hist[static_cast<size_t>(n + 1)] = nu_nxt;
        if (nu_nxt > 1.0e-28) {
            out.moments[static_cast<size_t>(n + 1)] =
                (nu0 * nu_nxt) * std::real(mps_inner_product(hat_t0, hat_nxt));
        }
        if (((n + 1) & 1) == 0) {
            const int mh = (n + 1) / 2;
            const double mu0 = out.moments[0];
            const double mu_2m_double = 2.0 * (nu_hist[static_cast<size_t>(mh)] * nu_hist[static_cast<size_t>(mh)]) - mu0;
            if (mu0 > 1.0e-12) {
                out.max_doubling_audit_error = std::max(
                    out.max_doubling_audit_error,
                    std::abs(out.moments[static_cast<size_t>(n + 1)] - mu_2m_double) / mu0
                );
            }
        }
        hat_prev = std::move(hat_cur);
        nu_prev = nu_cur;
        hat_cur = std::move(hat_nxt);
        nu_cur = nu_nxt;
    }
    return out;
}

// ============================================================================
// 3. Full Kramers-Heisenberg Core-Hole Intermediate-State RIXS & XAS (`P <= 14`)
// ============================================================================

// Solves `(z_c * I - H_int) x = rhs` where `z_c = (E_0 + omega_in) + i * Gamma_c` (`Gamma_c > 0`)
// via diagonal-preconditioned complex BiCGSTAB (matrix-free on `CoalescedPauliAction2P`).
inline Eigen::VectorXcd solve_core_hole_resolvent_bicgstab(
    const CoalescedPauliAction2P& h_int_act,
    cd z_c,
    const Eigen::VectorXcd& rhs,
    int max_iter = 160,
    double tol = 1.0e-11
) {
    const Eigen::Index dim = rhs.size();
    const double rhs_norm = rhs.norm();
    if (rhs_norm <= 1.0e-30) return Eigen::VectorXcd::Zero(dim);

    Eigen::VectorXcd inv_diag(dim);
    for (Eigen::Index i = 0; i < dim; ++i) {
        const cd d_i = z_c - h_int_act.diag(i);
        inv_diag(i) = (std::abs(d_i) > 1.0e-12) ? (cd(1.0, 0.0) / d_i) : cd(1.0, 0.0);
    }

    Eigen::VectorXcd hv(dim);
    auto apply_a = [&](const Eigen::VectorXcd& u, Eigen::VectorXcd& au) {
        apply_pauli_action_2p(h_int_act, u, hv, false);
        au.noalias() = z_c * u - hv;
    };

    Eigen::VectorXcd x = inv_diag.cwiseProduct(rhs);
    Eigen::VectorXcd ax(dim);
    apply_a(x, ax);
    Eigen::VectorXcd r = rhs - ax;
    if (r.norm() <= tol * rhs_norm) return x;

    const Eigen::VectorXcd r_hat = r;
    cd rho_prev(1.0, 0.0), alpha(1.0, 0.0), omega(1.0, 0.0);
    Eigen::VectorXcd v = Eigen::VectorXcd::Zero(dim);
    Eigen::VectorXcd p_vec = Eigen::VectorXcd::Zero(dim);
    Eigen::VectorXcd y(dim), z_vec(dim), t_vec(dim);

    for (int it = 0; it < max_iter; ++it) {
        const cd rho = r_hat.dot(r);  // Eigen `.dot`: `conj(r_hat) . r`
        if (std::abs(rho) <= 1.0e-30) break;
        const cd beta = (rho / rho_prev) * (alpha / omega);
        p_vec = r + beta * (p_vec - omega * v);
        y = inv_diag.cwiseProduct(p_vec);
        apply_a(y, v);
        const cd denom_a = r_hat.dot(v);
        if (std::abs(denom_a) <= 1.0e-30) break;
        alpha = rho / denom_a;
        const Eigen::VectorXcd s = r - alpha * v;
        if (s.norm() <= tol * rhs_norm) {
            x.noalias() += alpha * y;
            break;
        }
        z_vec = inv_diag.cwiseProduct(s);
        apply_a(z_vec, t_vec);
        const double tt = t_vec.squaredNorm();
        if (tt <= 1.0e-30) {
            x.noalias() += alpha * y;
            break;
        }
        omega = t_vec.dot(s) / tt;
        x.noalias() += alpha * y + omega * z_vec;
        r = s - omega * t_vec;
        if (r.norm() <= tol * rhs_norm || std::abs(omega) <= 1.0e-30) break;
        rho_prev = rho;
    }
    // Verify true residual; if BiCGSTAB failed to converge (e.g. small Gamma_c / J or indefinite upper tail),
    // fall back to dense LU for small dim or reorthogonalized Hermitian Lanczos resolvent for larger dim.
    apply_a(x, ax);
    r = rhs - ax;
    if (!x.allFinite() || r.norm() > 1.0e-6 * rhs_norm) {
        if (dim <= 2048) {
            Eigen::MatrixXcd a_mat = -build_dense_matrix_2p(h_int_act);
            a_mat.diagonal().array() += z_c;
            x = a_mat.partialPivLu().solve(rhs);
        } else {
            const int k_max = std::min(static_cast<int>(dim), 180);
            Eigen::MatrixXcd Q(dim, k_max);
            Q.col(0) = rhs / rhs_norm;
            std::vector<double> al(static_cast<size_t>(k_max), 0.0);
            std::vector<double> be(static_cast<size_t>(k_max), 0.0);
            Eigen::VectorXcd w(dim);
            int k_used = k_max;
            for (int j = 0; j < k_max; ++j) {
                apply_pauli_action_2p(h_int_act, Q.col(j), w, false);
                if (j > 0) w.noalias() -= be[static_cast<size_t>(j - 1)] * Q.col(j - 1);
                const double aj = std::real(Q.col(j).dot(w));
                al[static_cast<size_t>(j)] = aj;
                w.noalias() -= aj * Q.col(j);
                if (j > 0) {
                    Eigen::VectorXcd ov = Q.leftCols(j + 1).adjoint() * w;
                    w.noalias() -= Q.leftCols(j + 1) * ov;
                }
                const double bj = w.norm();
                if (bj <= 1.0e-13 || j == k_max - 1) {
                    k_used = j + 1;
                    break;
                }
                be[static_cast<size_t>(j)] = bj;
                Q.col(j + 1) = w / bj;
            }
            Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(k_used, k_used);
            for (int r_i = 0; r_i < k_used; ++r_i) tm(r_i, r_i) = al[static_cast<size_t>(r_i)];
            for (int r_i = 0; r_i + 1 < k_used; ++r_i) {
                tm(r_i, r_i + 1) = be[static_cast<size_t>(r_i)];
                tm(r_i + 1, r_i) = be[static_cast<size_t>(r_i)];
            }
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_l(tm);
            Eigen::VectorXcd coeff(k_used);
            for (int r_i = 0; r_i < k_used; ++r_i) {
                coeff(r_i) = (rhs_norm * es_l.eigenvectors()(0, r_i)) / (z_c - es_l.eigenvalues()(r_i));
            }
            const Eigen::VectorXcd y_k = es_l.eigenvectors().cast<cd>() * coeff;
            Eigen::VectorXcd x_lan = Q.leftCols(k_used) * y_k;
            apply_a(x_lan, ax);
            const Eigen::VectorXcd r_lan = rhs - ax;
            if (!x.allFinite() || r_lan.norm() < r.norm()) {
                x = std::move(x_lan);
                r = r_lan;
            }
            const double x_norm = x.norm();
            const double gam_abs = std::max(1.0e-30, std::abs(z_c.imag()));
            const double rel_sol_err_bound = (x_norm > 1.0e-30) ? (r.norm() / (gam_abs * x_norm)) : 0.0;
            if (!x.allFinite() || (r.norm() > 1.0e-3 * rhs_norm && rel_sol_err_bound > 5.0e-2)) {
                throw std::runtime_error(
                    "Core-hole resolvent (BiCGSTAB + Lanczos) failed to converge; "
                    "increase gamma_core_meV or use P <= 11."
                );
            }
        }
    }
    return x;
}

// Applies single-site spin operator `S_j^alpha = (1/2) sigma_j^alpha` (`alpha in {0=x, 1=y, 2=z}`)
// directly to a `2^P` statevector (`bit = 1 << (P - 1 - j)`).
inline void apply_single_site_spin_half_2p(
    int p,
    int site_j,
    int alpha,
    const Eigen::VectorXcd& vin,
    Eigen::VectorXcd& vout
) {
    const uint64_t dim = uint64_t{1} << p;
    const uint64_t bit = uint64_t{1} << (p - 1 - site_j);
    vout.resize(static_cast<Eigen::Index>(dim));
    if (alpha == 0) {
        for (uint64_t st = 0; st < dim; ++st) {
            vout(static_cast<Eigen::Index>(st)) = 0.5 * vin(static_cast<Eigen::Index>(st ^ bit));
        }
    } else if (alpha == 1) {
        // `(Y |psi>)[st]`: if `st & bit == 0` (`<0| Y |1> = -i`), `-0.5i * vin[st | bit]`; else `+0.5i * vin[st ^ bit]`
        for (uint64_t st = 0; st < dim; ++st) {
            const cd ph = ((st & bit) == 0ULL) ? cd(0.0, -0.5) : cd(0.0, +0.5);
            vout(static_cast<Eigen::Index>(st)) = ph * vin(static_cast<Eigen::Index>(st ^ bit));
        }
    } else {
        for (uint64_t st = 0; st < dim; ++st) {
            const double sgn = ((st & bit) == 0ULL) ? +0.5 : -0.5;
            vout(static_cast<Eigen::Index>(st)) = sgn * vin(static_cast<Eigen::Index>(st));
        }
    }
}

struct KramersHeisenbergRixsCppOut {
    double e0 = 0.0;
    int gs_degeneracy = 1;
    std::vector<double> xas_intensity;         // `(N_win,)`
    RowMajorMatd elastic_q_win;                // `(N_q, N_win)`
    std::vector<double> rixs_total_q_win_w;    // `(N_q * N_win * N_wloss)`
    std::vector<double> rixs_sc_q_win_w;       // `(N_q * N_win * N_wloss)` spin-conserving (`Delta S = 0`)
    std::vector<double> rixs_nsc_q_win_w;      // `(N_q * N_win * N_wloss)` spin-flip (`Delta S = 1`)
};

inline KramersHeisenbergRixsCppOut run_kramers_heisenberg_rixs_ed_impl(
    const BitPackedPauliSumCpp& h_phys,
    const std::vector<BitPackedPauliSumCpp>& v_core_by_site,  // length `P`: `V_c^{(j)} = H_int^{(j)} - H_phys`
    const Eigen::Ref<const RowMajorMatcd>& q_exp_minus_iqr,   // `(N_q, P)` `exp(-i q . R_j) / sqrt(P)`
    const Eigen::Ref<const Eigen::VectorXd>& omega_in_grid,   // `(N_win,)`
    const Eigen::Ref<const Eigen::VectorXd>& omega_loss_grid, // `(N_wloss,)`
    double gamma_core_meV,
    double eta_loss_meV,
    cd w_sc_pol,                                              // `w_0 * (eps_out^* . eps_in)`
    const std::array<cd, 3>& w_nsc_pol,                       // `i * w_sf * (eps_out^* x eps_in)_{x,y,z}`
    double xas_in_weight_sq,                                  // `|w_0|^2 + (1/4) |w_sf|^2` local XAS weight
    int n_krylov,
    uint64_t seed
) {
    const int p = h_phys.num_qubits;
    if (p < 2 || p > 14) {
        throw std::invalid_argument("Full Kramers-Heisenberg core-hole RIXS ED requires 2 <= P <= 14 spins.");
    }
    if (static_cast<int>(v_core_by_site.size()) != p) {
        throw std::invalid_argument("v_core_by_site length must match num_qubits P.");
    }
    const int n_q = static_cast<int>(q_exp_minus_iqr.rows());
    const int n_win = static_cast<int>(omega_in_grid.size());
    const int n_wl = static_cast<int>(omega_loss_grid.size());
    const double gam = std::max(1.0e-4, gamma_core_meV);
    const double eta = std::max(1.0e-4, eta_loss_meV);
    constexpr double kPi = 3.14159265358979323846;

    const CoalescedPauliAction2P h_act = compile_pauli_action_2p(h_phys);
    const int dim = static_cast<int>(h_act.dim);

    // Precompile `H_int^{(j)} = H_phys + V_c^{(j)}` for each site `j = 0 .. P - 1`
    std::vector<CoalescedPauliAction2P> h_int_acts(static_cast<size_t>(p));
    for (int j = 0; j < p; ++j) {
        BitPackedPauliSumCpp hj = h_phys;
        const auto& vj = v_core_by_site[static_cast<size_t>(j)];
        for (int r = 0; r < vj.num_terms; ++r) {
            const double sw = vj.signed_weight(r);
            if (std::abs(sw) <= 1.0e-16) continue;
            std::vector<std::pair<int, int>> ops;
            for (int q = 0; q < p; ++q) {
                const int pc = vj.pauli_at(r, q);
                if (pc != 0) ops.emplace_back(q, pc);
            }
            hj.add_term(sw, ops);
        }
        h_int_acts[static_cast<size_t>(j)] = compile_pauli_action_2p(hj);
    }

    // 1. Ground-state manifold `{|0_g>}` of `H_phys`
    double h_w_sum = 0.0;
    for (int r = 0; r < h_phys.num_terms; ++r) h_w_sum += std::abs(h_phys.weights[static_cast<size_t>(r)]);
    const double e_scale = std::max(1.0e-12, h_w_sum / static_cast<double>(std::max(1, p)));

    KramersHeisenbergRixsCppOut out;
    std::vector<Eigen::VectorXcd> gs_vecs;
    if (p <= 9) {
        const Eigen::MatrixXcd hd = build_dense_matrix_2p(h_act);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(hd);
        out.e0 = es.eigenvalues()(0);
        const double deg_tol = 1.0e-9 * std::max({1.0e-12, std::abs(out.e0), e_scale});
        for (int c = 0; c < es.eigenvalues().size(); ++c) {
            if (std::abs(es.eigenvalues()(c) - out.e0) <= deg_tol) {
                gs_vecs.push_back(es.eigenvectors().col(c));
            }
        }
    } else {
        find_ground_manifold_lanczos(h_act, e_scale, n_krylov, seed ^ 0x517CC1B727220A95ULL, out.e0, gs_vecs, 256);
    }
    out.gs_degeneracy = std::max(1, static_cast<int>(gs_vecs.size()));
    const double inv_deg = 1.0 / static_cast<double>(out.gs_degeneracy);

    out.xas_intensity.assign(static_cast<size_t>(n_win), 0.0);
    out.elastic_q_win = RowMajorMatd::Zero(n_q, n_win);
    const size_t tot_len = static_cast<size_t>(n_q) * static_cast<size_t>(n_win) * static_cast<size_t>(n_wl);
    out.rixs_total_q_win_w.assign(tot_len, 0.0);
    out.rixs_sc_q_win_w.assign(tot_len, 0.0);
    out.rixs_nsc_q_win_w.assign(tot_len, 0.0);

    const bool has_sc = std::abs(w_sc_pol) > 1.0e-15;
    const std::array<bool, 3> has_nsc{{
        std::abs(w_nsc_pol[0]) > 1.0e-15,
        std::abs(w_nsc_pol[1]) > 1.0e-15,
        std::abs(w_nsc_pol[2]) > 1.0e-15,
    }};

    // Parallelize across incident detuning frequencies `iw = 0 .. N_win - 1`!
    parallel_for_std_threads(static_cast<size_t>(n_win), [&](size_t iw_sz) {
        ScopedParallelNestingGuard nest(n_win > 1);
        if (tls_stop_requested()) return;
        const int iw = static_cast<int>(iw_sz);
        const cd z_c(out.e0 + omega_in_grid(iw), gam);

        double xas_acc = 0.0;
        for (int gi = 0; gi < out.gs_degeneracy; ++gi) {
            const Eigen::VectorXcd& psi0 = gs_vecs[static_cast<size_t>(gi)];

            // Per-site SC and NSC output vectors `|xi_j^{SC}>`, `|xi_j^{NSC}>` (`P` sites)
            std::vector<Eigen::VectorXcd> xi_sc(static_cast<size_t>(p), Eigen::VectorXcd::Zero(dim));
            std::vector<Eigen::VectorXcd> xi_nsc(static_cast<size_t>(p), Eigen::VectorXcd::Zero(dim));

            // Parallelize over sites `j = 0 .. P - 1` when `N_win == 1`!
            auto site_worker = [&](size_t j_sz) {
                const int j = static_cast<int>(j_sz);
                const auto& h_int_j = h_int_acts[j_sz];
                // Base core-hole propagator `|g0_j> = (z_c - H_int^{(j)})^{-1} |psi0>` (always needed for XAS & SC & symmetrized NSC)
                const Eigen::VectorXcd g0_j = solve_core_hole_resolvent_bicgstab(h_int_j, z_c, psi0);
                // Local XAS optical theorem: `-1/pi Im <psi0 | (z_c - H_int^{(j)})^{-1} | psi0>`
                const double xas_j = (-1.0 / kPi) * std::imag(psi0.dot(g0_j));

                if (has_sc) {
                    xi_sc[j_sz] = w_sc_pol * g0_j;
                }
                Eigen::VectorXcd s_psi0, g_s_j, s_g0_j;
                for (int al = 0; al < 3; ++al) {
                    if (!has_nsc[static_cast<size_t>(al)]) continue;
                    apply_single_site_spin_half_2p(p, j, al, g0_j, s_g0_j);
                    apply_single_site_spin_half_2p(p, j, al, psi0, s_psi0);
                    g_s_j = solve_core_hole_resolvent_bicgstab(h_int_j, z_c, s_psi0);
                    // Symmetrized `(1/2) { S_j^alpha, (z_c - H_int^{(j)})^{-1} } |psi0>`
                    xi_nsc[j_sz].noalias() += (0.5 * w_nsc_pol[static_cast<size_t>(al)]) * (s_g0_j + g_s_j);
                }
                return xas_j;
            };

            double xas_g = 0.0;
            if (n_win == 1 && p > 1) {
                std::vector<double> xas_by_j(static_cast<size_t>(p), 0.0);
                parallel_for_std_threads(static_cast<size_t>(p), [&](size_t j_sz) {
                    ScopedParallelNestingGuard nest_j(true);
                    xas_by_j[j_sz] = site_worker(j_sz);
                });
                for (double v : xas_by_j) xas_g += v;
            } else {
                for (size_t j_sz = 0; j_sz < static_cast<size_t>(p); ++j_sz) {
                    xas_g += site_worker(j_sz);
                }
            }
            xas_acc += inv_deg * xas_in_weight_sq * (xas_g / static_cast<double>(p));

            // Fourier-sum onto each momentum transfer `q` and project onto inelastic excitations of `H_phys`!
            auto project_and_accumulate = [&](const Eigen::VectorXcd& psi_q, int iq, std::vector<double>& dst_arr, bool record_elastic) {
                Eigen::VectorXcd inel = psi_q;
                double el_w = 0.0;
                for (const auto& gv : gs_vecs) {
                    const cd ov = gv.dot(inel);
                    el_w += std::norm(ov);
                    inel.noalias() -= ov * gv;
                }
                if (record_elastic) {
                    out.elastic_q_win(iq, iw) += inv_deg * el_w;
                }
                std::vector<double> poles, wts;
                lanczos_poles_from_state(h_act, out.e0, inel, n_krylov, false, poles, wts);
                const size_t base = (static_cast<size_t>(iq) * static_cast<size_t>(n_win) + static_cast<size_t>(iw)) *
                                    static_cast<size_t>(n_wl);
                for (size_t m = 0; m < poles.size(); ++m) {
                    if (poles[m] <= 1.0e-7) {
                        if (record_elastic) out.elastic_q_win(iq, iw) += inv_deg * wts[m];
                        continue;
                    }
                    const double wm = inv_deg * wts[m];
                    const double pm = poles[m];
                    for (int l = 0; l < n_wl; ++l) {
                        const double dw = omega_loss_grid(l) - pm;
                        dst_arr[base + static_cast<size_t>(l)] += wm * (eta / kPi) / (dw * dw + eta * eta);
                    }
                }
            };

            for (int iq = 0; iq < n_q; ++iq) {
                Eigen::VectorXcd psi_sc_q = Eigen::VectorXcd::Zero(dim);
                Eigen::VectorXcd psi_nsc_q = Eigen::VectorXcd::Zero(dim);
                for (int j = 0; j < p; ++j) {
                    const cd ph = q_exp_minus_iqr(iq, j);
                    if (has_sc) psi_sc_q.noalias() += ph * xi_sc[static_cast<size_t>(j)];
                    psi_nsc_q.noalias() += ph * xi_nsc[static_cast<size_t>(j)];
                }
                const Eigen::VectorXcd psi_tot_q = psi_sc_q + psi_nsc_q;
                if (has_sc) project_and_accumulate(psi_sc_q, iq, out.rixs_sc_q_win_w, false);
                if (has_nsc[0] || has_nsc[1] || has_nsc[2]) {
                    project_and_accumulate(psi_nsc_q, iq, out.rixs_nsc_q_win_w, false);
                }
                project_and_accumulate(psi_tot_q, iq, out.rixs_total_q_win_w, true);
            }
        }
        out.xas_intensity[iw_sz] = xas_acc;
    });

    if (tls_stop_requested()) throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
    return out;
}

}  // namespace rixs_raman_detail

}  // namespace equipoise
