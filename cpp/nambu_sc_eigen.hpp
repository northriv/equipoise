// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// nambu_sc_eigen.hpp — Multi-core C++20 + Eigen engine for superconducting ordered-state
// (T < T_inst) Nambu-Bogoliubov-de Gennes (BdG) self-consistency and Gor'kov spin response:
//   1. `evaluate_nambu_bdg_mesh_cpp`: 2M x 2M Hermitian BdG diagonalization on 2D k-meshes
//      with anomalous expectation `Phi_ab(k) = <c_{-k,b,dn} c_{k,a,up}>`, orbital occupations,
//      and overflow-free kinetic+pairing grand potential (0-ULP thread-count invariant).
//   2. `compute_nambu_spin_response_mesh_cpp`: Full multi-orbital spin-singlet Nambu Gor'kov
//      bare spin bubble `X0^SC(q)` (normal -G G + anomalous +F F^dag) and low-frequency NMR
//      spectral slope `Y0^SC(q) = lim_{w->0} Im chi_0^SC(q, w) / w` (Gaussian or Lorentzian
//      delta-regularization) via rank-factorized BLAS3 GEMM over symmetry-reduced q orbits
//      (0-ULP thread-count invariant).
#pragma once

#include "fluctuation_rpa_eigen.hpp"

namespace equipoise {

namespace nambu_detail {

using cd = flex_detail::cd;
using RowMatXcd = rpa_detail::RowMatXcd;

inline double gaussian_slope_weight(double e1, double e2, double kT, double eta) noexcept {
    const double d = e1 - e2;
    const double u = d / eta;
    const double u2 = u * u;
    if (u2 > 80.0) {
        return 0.0;
    }
    const double lw = rpa_detail::lindhard_weight(e1, e2, kT);
    const double val = lw * (std::sqrt(flex_detail::kPi) / eta) * std::exp(-u2);
    return val > 0.0 ? val : 0.0;
}

}  // namespace nambu_detail

struct NambuBdgMeshCppResult {
    std::vector<double> evals;                       // (nk * 2M)
    std::vector<std::complex<double>> u_mat;         // (nk * M * 2M)
    std::vector<std::complex<double>> v_mat;         // (nk * M * 2M)
    std::vector<std::complex<double>> phi_k;         // (nk * M * M)
    std::vector<double> orbital_occupations;         // (M,) both spins
    double density = 0.0;
    double omega_kin_pair = 0.0;
};

inline NambuBdgMeshCppResult evaluate_nambu_bdg_mesh_cpp(
    int n1,
    int n2,
    int n_orb,
    const std::complex<double>* h_k_ptr,
    const std::complex<double>* delta_k_ptr,
    double mu,
    double kT
) {
    using cd = nambu_detail::cd;
    if (n1 < 1 || n2 < 1 || n_orb < 1) {
        throw std::invalid_argument("evaluate_nambu_bdg_mesh_cpp: n1, n2, n_orb must be >= 1");
    }
    if (!(kT > 0.0)) {
        throw std::invalid_argument("evaluate_nambu_bdg_mesh_cpp: kT must be positive");
    }
    const int nk = n1 * n2;
    const int nb = 2 * n_orb;
    const std::size_t mm = static_cast<std::size_t>(n_orb * n_orb);
    const std::size_t m_nb = static_cast<std::size_t>(n_orb * nb);

    NambuBdgMeshCppResult out;
    out.evals.assign(static_cast<std::size_t>(nk) * static_cast<std::size_t>(nb), 0.0);
    out.u_mat.assign(static_cast<std::size_t>(nk) * m_nb, cd(0.0, 0.0));
    out.v_mat.assign(static_cast<std::size_t>(nk) * m_nb, cd(0.0, 0.0));
    out.phi_k.assign(static_cast<std::size_t>(nk) * mm, cd(0.0, 0.0));

    std::vector<double> occ_per_k(static_cast<std::size_t>(nk) * static_cast<std::size_t>(n_orb), 0.0);
    std::vector<double> omega_per_k(static_cast<std::size_t>(nk), 0.0);

    struct BdgWorker {
        Eigen::MatrixXcd h_bdg;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es;
        std::vector<double> f_vec;
        std::vector<double> omf_vec;
    };

    flex_detail::parallel_for_workers(
        static_cast<std::size_t>(nk),
        [&]() {
            BdgWorker w;
            w.h_bdg.resize(nb, nb);
            w.f_vec.resize(static_cast<std::size_t>(nb));
            w.omf_vec.resize(static_cast<std::size_t>(nb));
            return w;
        },
        [&](std::size_t ik_sz, BdgWorker& w) {
            const int ik = static_cast<int>(ik_sz);
            const int i1 = ik / n2;
            const int i2 = ik % n2;
            const int mi1 = (n1 - i1) % n1;
            const int mi2 = (n2 - i2) % n2;
            const int mik = mi1 * n2 + mi2;

            const cd* hk = h_k_ptr + static_cast<std::size_t>(ik) * mm;
            const cd* hmk = h_k_ptr + static_cast<std::size_t>(mik) * mm;
            const cd* dk = delta_k_ptr + static_cast<std::size_t>(ik) * mm;

            double tr_xi = 0.0;
            for (int a = 0; a < n_orb; ++a) {
                for (int b = 0; b < n_orb; ++b) {
                    const cd xi_ab = hk[a * n_orb + b] - (a == b ? cd(mu, 0.0) : cd(0.0, 0.0));
                    const cd xi_mk_ba = hmk[b * n_orb + a] - (a == b ? cd(mu, 0.0) : cd(0.0, 0.0));
                    const cd del_ab = dk[a * n_orb + b];
                    w.h_bdg(a, b) = xi_ab;
                    w.h_bdg(n_orb + a, n_orb + b) = -xi_mk_ba;
                    w.h_bdg(a, n_orb + b) = del_ab;
                    w.h_bdg(n_orb + b, a) = std::conj(del_ab);
                }
                tr_xi += std::real(hk[a * n_orb + a]) - mu;
            }
            w.h_bdg = 0.5 * (w.h_bdg + w.h_bdg.adjoint());
            w.es.compute(w.h_bdg, Eigen::ComputeEigenvectors);

            const auto& ev = w.es.eigenvalues();
            const auto& vec = w.es.eigenvectors();

            double* ev_dst = out.evals.data() + static_cast<std::size_t>(ik) * static_cast<std::size_t>(nb);
            cd* u_dst = out.u_mat.data() + static_cast<std::size_t>(ik) * m_nb;
            cd* v_dst = out.v_mat.data() + static_cast<std::size_t>(ik) * m_nb;
            cd* phi_dst = out.phi_k.data() + static_cast<std::size_t>(ik) * mm;
            double* occ_dst = occ_per_k.data() + static_cast<std::size_t>(ik) * static_cast<std::size_t>(n_orb);

            double om_log = 0.0;
            for (int al = 0; al < nb; ++al) {
                const double e = ev(al);
                ev_dst[al] = e;
                const double x = e / kT;
                w.f_vec[static_cast<std::size_t>(al)] = rpa_detail::fermi_dirac(x);
                w.omf_vec[static_cast<std::size_t>(al)] = rpa_detail::fermi_dirac(-x);
                om_log += std::min(0.0, x) - std::log1p(std::exp(-std::abs(x)));
            }
            omega_per_k[ik_sz] = tr_xi + kT * om_log;

            for (int a = 0; a < n_orb; ++a) {
                double oa = 0.0;
                for (int al = 0; al < nb; ++al) {
                    const cd u_a = vec(a, al);
                    const cd v_a = vec(n_orb + a, al);
                    u_dst[a * nb + al] = u_a;
                    v_dst[a * nb + al] = v_a;
                    oa += std::norm(u_a) * w.f_vec[static_cast<std::size_t>(al)]
                        + std::norm(v_a) * w.omf_vec[static_cast<std::size_t>(al)];
                }
                occ_dst[a] = oa;
            }

            for (int a = 0; a < n_orb; ++a) {
                const cd* ua = u_dst + static_cast<std::size_t>(a * nb);
                for (int b = 0; b < n_orb; ++b) {
                    const cd* vb = v_dst + static_cast<std::size_t>(b * nb);
                    cd acc(0.0, 0.0);
                    for (int al = 0; al < nb; ++al) {
                        acc += ua[al] * std::conj(vb[al]) * w.f_vec[static_cast<std::size_t>(al)];
                    }
                    phi_dst[a * n_orb + b] = acc;
                }
            }
        }
    );

    // Deterministic main-thread reduction for 0-ULP thread invariance
    out.orbital_occupations.assign(static_cast<std::size_t>(n_orb), 0.0);
    double om_sum = 0.0;
    for (int ik = 0; ik < nk; ++ik) {
        om_sum += omega_per_k[static_cast<std::size_t>(ik)];
        const double* occ_k = occ_per_k.data() + static_cast<std::size_t>(ik * n_orb);
        for (int a = 0; a < n_orb; ++a) {
            out.orbital_occupations[static_cast<std::size_t>(a)] += occ_k[a];
        }
    }
    const double inv_nk = 1.0 / static_cast<double>(nk);
    double dens = 0.0;
    for (int a = 0; a < n_orb; ++a) {
        out.orbital_occupations[static_cast<std::size_t>(a)] *= inv_nk;
        dens += out.orbital_occupations[static_cast<std::size_t>(a)];
    }
    out.density = dens;
    out.omega_kin_pair = om_sum * inv_nk;
    return out;
}

inline ParticleHoleMeshCppResult compute_nambu_spin_response_mesh_cpp(
    int n1,
    int n2,
    int n_orb,
    int n_pairs,
    const double* evals_ptr,
    const std::complex<double>* u_ptr,
    const std::complex<double>* v_ptr,
    const int* pair_first,
    const int* pair_second,
    double kT,
    double eta,
    bool kernel_is_gaussian,
    bool compute_x0,
    bool compute_y0,
    bool compute_y0_wide,
    const std::vector<int>& rep_q_indices,
    const std::vector<int>& orbit_offsets,
    const std::vector<int>& orbit_targets,
    const std::vector<uint8_t>& orbit_conj
) {
    using cd = nambu_detail::cd;
    using RowMatXcd = nambu_detail::RowMatXcd;
    if (n1 < 1 || n2 < 1 || n_orb < 1 || n_pairs < 1) {
        throw std::invalid_argument("compute_nambu_spin_response_mesh_cpp: mesh and basis sizes must be >= 1");
    }
    const int nk = n1 * n2;
    const int nb = 2 * n_orb;
    const std::size_t pp = static_cast<std::size_t>(n_pairs * n_pairs);
    const std::size_t mesh_pp = static_cast<std::size_t>(nk) * pp;

    ParticleHoleMeshCppResult res;
    if (compute_x0) res.x0.assign(mesh_pp, cd(0.0, 0.0));
    if (compute_y0) res.y0.assign(mesh_pp, cd(0.0, 0.0));
    if (compute_y0_wide) res.y0_wide.assign(mesh_pp, cd(0.0, 0.0));

    // Pre-gather `uf_c[ik, ip, al] = conj(U[ik, f_P, al])` and `vs_c[ik, ip, al] = conj(V[ik, s_P, al])`
    const std::size_t p_nb = static_cast<std::size_t>(n_pairs * nb);
    const std::size_t m_nb = static_cast<std::size_t>(n_orb * nb);
    std::vector<cd> uf_c(static_cast<std::size_t>(nk) * p_nb);
    std::vector<cd> vs_c(static_cast<std::size_t>(nk) * p_nb);
    for (int ik = 0; ik < nk; ++ik) {
        const cd* uk = u_ptr + static_cast<std::size_t>(ik) * m_nb;
        const cd* vk = v_ptr + static_cast<std::size_t>(ik) * m_nb;
        cd* uc_dst = uf_c.data() + static_cast<std::size_t>(ik) * p_nb;
        cd* vc_dst = vs_c.data() + static_cast<std::size_t>(ik) * p_nb;
        for (int ip = 0; ip < n_pairs; ++ip) {
            const cd* uf = uk + static_cast<std::size_t>(pair_first[ip] * nb);
            const cd* vs = vk + static_cast<std::size_t>(pair_second[ip] * nb);
            for (int al = 0; al < nb; ++al) {
                uc_dst[ip * nb + al] = std::conj(uf[al]);
                vc_dst[ip * nb + al] = std::conj(vs[al]);
            }
        }
    }

    const int nb2 = nb * nb;
    const int k_chunk = std::max(1, std::min(nk, 4096 / std::max(1, nb2)));
    const double inv_nk = 1.0 / static_cast<double>(nk);
    const double eta_wide = 2.0 * eta;

    struct NambuWorkerScratch {
        RowMatXcd xl_l, xr_l, mat_l;
        RowMatXcd xl_y, xr_y, mat_y;
        RowMatXcd xl_yw, xr_yw, mat_yw;
    };

    const std::size_t n_reps = rep_q_indices.size();
    flex_detail::parallel_for_workers(
        n_reps,
        [&]() {
            NambuWorkerScratch ws;
            const int cols_max = k_chunk * nb2;
            if (compute_x0) {
                ws.xl_l.resize(n_pairs, cols_max);
                ws.xr_l.resize(n_pairs, cols_max);
                ws.mat_l.resize(n_pairs, n_pairs);
            }
            if (compute_y0) {
                ws.xl_y.resize(n_pairs, cols_max);
                ws.xr_y.resize(n_pairs, cols_max);
                ws.mat_y.resize(n_pairs, n_pairs);
            }
            if (compute_y0_wide) {
                ws.xl_yw.resize(n_pairs, cols_max);
                ws.xr_yw.resize(n_pairs, cols_max);
                ws.mat_yw.resize(n_pairs, n_pairs);
            }
            return ws;
        },
        [&](std::size_t r_idx, NambuWorkerScratch& ws) {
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
                    const int kt1 = (n1 - kq1) % n1;
                    const int kt2 = (n2 - kq2) % n2;
                    const int ikt = kt1 * n2 + kt2;

                    const double* ek = evals_ptr + static_cast<std::size_t>(ik * nb);
                    const double* ekt = evals_ptr + static_cast<std::size_t>(ikt * nb);
                    const cd* uck = uf_c.data() + static_cast<std::size_t>(ik) * p_nb;
                    const cd* vck = vs_c.data() + static_cast<std::size_t>(ik) * p_nb;
                    const cd* uckt = uf_c.data() + static_cast<std::size_t>(ikt) * p_nb;
                    const cd* vckt = vs_c.data() + static_cast<std::size_t>(ikt) * p_nb;
                    const int col_base = dk * nb2;

                    for (int al = 0; al < nb; ++al) {
                        const double e1 = ek[al];
                        for (int be = 0; be < nb; ++be) {
                            const double e2 = -ekt[be];
                            const int col = col_base + al * nb + be;
                            const double sw_l = compute_x0
                                ? std::sqrt(std::max(0.0, rpa_detail::lindhard_weight(e1, e2, kT)))
                                : 0.0;
                            double sw_y = 0.0;
                            double sw_yw = 0.0;
                            if (compute_y0) {
                                const double wy = kernel_is_gaussian
                                    ? nambu_detail::gaussian_slope_weight(e1, e2, kT, eta)
                                    : rpa_detail::slope_weight(e1, e2, kT, eta);
                                sw_y = std::sqrt(std::max(0.0, wy));
                            }
                            if (compute_y0_wide) {
                                const double wyw = kernel_is_gaussian
                                    ? nambu_detail::gaussian_slope_weight(e1, e2, kT, eta_wide)
                                    : rpa_detail::slope_weight(e1, e2, kT, eta_wide);
                                sw_yw = std::sqrt(std::max(0.0, wyw));
                            }
                            for (int ip = 0; ip < n_pairs; ++ip) {
                                const cd a_ip = uck[ip * nb + al] * vckt[ip * nb + be];
                                const cd cb_ip = vck[ip * nb + al] * uckt[ip * nb + be];
                                const cd r_ip = a_ip - cb_ip;
                                if (compute_x0) {
                                    ws.xl_l(ip, col) = a_ip * sw_l;
                                    ws.xr_l(ip, col) = r_ip * sw_l;
                                }
                                if (compute_y0) {
                                    ws.xl_y(ip, col) = a_ip * sw_y;
                                    ws.xr_y(ip, col) = r_ip * sw_y;
                                }
                                if (compute_y0_wide) {
                                    ws.xl_yw(ip, col) = a_ip * sw_yw;
                                    ws.xr_yw(ip, col) = r_ip * sw_yw;
                                }
                            }
                        }
                    }
                }
                if (compute_x0) {
                    ws.mat_l.noalias() += ws.xl_l.leftCols(cols) * ws.xr_l.leftCols(cols).adjoint();
                }
                if (compute_y0) {
                    ws.mat_y.noalias() += ws.xl_y.leftCols(cols) * ws.xr_y.leftCols(cols).adjoint();
                }
                if (compute_y0_wide) {
                    ws.mat_yw.noalias() += ws.xl_yw.leftCols(cols) * ws.xr_yw.leftCols(cols).adjoint();
                }
            }

            auto scatter = [&](const RowMatXcd& mat_in, std::vector<cd>& dst) {
                const RowMatXcd sym = (0.5 * inv_nk) * (mat_in + mat_in.adjoint());
                const int o0 = orbit_offsets[r_idx];
                const int o1 = orbit_offsets[r_idx + 1];
                for (int oi = o0; oi < o1; ++oi) {
                    const int jq = orbit_targets[static_cast<std::size_t>(oi)];
                    const bool do_conj = (orbit_conj[static_cast<std::size_t>(oi)] != 0);
                    cd* out_p = dst.data() + static_cast<std::size_t>(jq) * pp;
                    for (int r = 0; r < n_pairs; ++r) {
                        for (int c = 0; c < n_pairs; ++c) {
                            const cd v = sym(r, c);
                            out_p[r * n_pairs + c] = do_conj ? std::conj(v) : v;
                        }
                    }
                }
            };
            if (compute_x0) scatter(ws.mat_l, res.x0);
            if (compute_y0) scatter(ws.mat_y, res.y0);
            if (compute_y0_wide) scatter(ws.mat_yw, res.y0_wide);
        }
    );

    return res;
}

}  // namespace equipoise
