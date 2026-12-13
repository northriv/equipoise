// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// broken_symmetry_rpa_eigen.hpp — Multi-core C++20 + Eigen engine for broken-symmetry
// Spin-Density-Wave (SDW) / Antiferromagnetic Metal collective-mode Generalized RPA:
//   - Precomputed active particle-hole vertex factorization `chi_0(q, z) = (A * c(z)) A^dag`,
//   - Transverse spin-flip Goldstone magnon channel (`+-` and `-+`),
//   - Coupled `2P x 2P` longitudinal spin/amplitude & charge channels (`up, dn -> zz, cc`),
//   - Exact static (`omega = 0, eta = 0`) Lindhard matrices for Ward-Takahashi Goldstone auditing.
#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <Eigen/Dense>

#include "fluctuation_rpa_eigen.hpp"
#include "kame_concurrency.hpp"

namespace equipoise {
namespace sdw_rpa_detail {

using cd = rpa_detail::cd;
using RowMatXcd = rpa_detail::RowMatXcd;
using RowMatXd = rpa_detail::RowMatXd;

struct ActiveBubbleTable {
    RowMatXcd a_act;             // (P, N_act)
    RowMatXcd a_act_dag;         // (N_act, P)
    std::vector<double> df_act;  // (-1 / N_k) * (f_a - f_b)
    std::vector<double> dxi_act; // xi_a - xi_b
    RowMatXcd chi_static;        // (P, P) exact `omega = 0, eta = 0` matrix
};

inline ActiveBubbleTable build_active_bubble_table(
    int n1,
    int n2,
    int n3,
    int m_orb,
    int s1,
    int s2,
    int s3,
    const double* xi_a,
    const cd* ev_a,
    const double* xi_b,
    const cd* ev_b,
    const std::vector<int>& pair_first,
    const std::vector<int>& pair_second,
    double kT,
    bool include_static
) {
    const int nk = n1 * n2 * n3;
    const double inv_nk = 1.0 / static_cast<double>(nk);
    const int p_sz = static_cast<int>(pair_first.size());
    const std::size_t mm = static_cast<std::size_t>(m_orb * m_orb);

    struct TransIdx {
        int ik_a;
        int ik_b;
        int ma;
        int mb;
        double df;
        double dxi;
    };

    std::vector<TransIdx> active;
    active.reserve(static_cast<std::size_t>(nk * m_orb));

    struct StaticTrans {
        int ik_a;
        int ik_b;
        int ma;
        int mb;
        double sqrt_w;
    };
    std::vector<StaticTrans> st_list;
    if (include_static) {
        st_list.reserve(static_cast<std::size_t>(nk * m_orb));
    }

    const int sh1 = ((s1 % n1) + n1) % n1;
    const int sh2 = ((s2 % n2) + n2) % n2;
    const int sh3 = ((s3 % n3) + n3) % n3;

    for (int i1 = 0; i1 < n1; ++i1) {
        const int j1 = (i1 + sh1) % n1;
        for (int i2 = 0; i2 < n2; ++i2) {
            const int j2 = (i2 + sh2) % n2;
            for (int i3 = 0; i3 < n3; ++i3) {
                const int j3 = (i3 + sh3) % n3;
                const int ik_a = (i1 * n2 + i2) * n3 + i3;
                const int ik_b = (j1 * n2 + j2) * n3 + j3;
                const double* xa = xi_a + static_cast<std::size_t>(ik_a * m_orb);
                const double* xb = xi_b + static_cast<std::size_t>(ik_b * m_orb);

                for (int ma = 0; ma < m_orb; ++ma) {
                    const double e_a = xa[ma];
                    const double f_a = rpa_detail::fermi_dirac(e_a / kT);
                    for (int mb = 0; mb < m_orb; ++mb) {
                        const double e_b = xb[mb];
                        const double f_b = rpa_detail::fermi_dirac(e_b / kT);
                        const double df = f_a - f_b;
                        if (std::abs(df) > 1.0e-14) {
                            active.push_back(TransIdx{ik_a, ik_b, ma, mb, -inv_nk * df, e_a - e_b});
                        }
                        if (include_static) {
                            const double w_st = inv_nk * rpa_detail::lindhard_weight(e_a, e_b, kT);
                            if (w_st > 1.0e-15) {
                                st_list.push_back(StaticTrans{ik_a, ik_b, ma, mb, std::sqrt(w_st)});
                            }
                        }
                    }
                }
            }
        }
    }

    ActiveBubbleTable out;
    const Eigen::Index n_act = static_cast<Eigen::Index>(active.size());
    out.a_act.resize(p_sz, n_act);
    out.df_act.resize(active.size());
    out.dxi_act.resize(active.size());

    for (Eigen::Index col = 0; col < n_act; ++col) {
        const auto& tr = active[static_cast<std::size_t>(col)];
        out.df_act[static_cast<std::size_t>(col)] = tr.df;
        out.dxi_act[static_cast<std::size_t>(col)] = tr.dxi;
        const cd* ua = ev_a + static_cast<std::size_t>(tr.ik_a) * mm;
        const cd* ub = ev_b + static_cast<std::size_t>(tr.ik_b) * mm;
        for (int p = 0; p < p_sz; ++p) {
            const cd u1c = std::conj(ua[pair_first[static_cast<std::size_t>(p)] * m_orb + tr.ma]);
            const cd u2 = ub[pair_second[static_cast<std::size_t>(p)] * m_orb + tr.mb];
            out.a_act(p, col) = u1c * u2;
        }
    }
    out.a_act_dag = out.a_act.adjoint();

    if (include_static) {
        const Eigen::Index n_st = static_cast<Eigen::Index>(st_list.size());
        if (n_st > 0) {
            RowMatXcd a_st(p_sz, n_st);
            for (Eigen::Index col = 0; col < n_st; ++col) {
                const auto& st = st_list[static_cast<std::size_t>(col)];
                const cd* ua = ev_a + static_cast<std::size_t>(st.ik_a) * mm;
                const cd* ub = ev_b + static_cast<std::size_t>(st.ik_b) * mm;
                for (int p = 0; p < p_sz; ++p) {
                    const cd u1c = std::conj(ua[pair_first[static_cast<std::size_t>(p)] * m_orb + st.ma]);
                    const cd u2 = ub[pair_second[static_cast<std::size_t>(p)] * m_orb + st.mb];
                    a_st(p, col) = (u1c * u2) * st.sqrt_w;
                }
            }
            out.chi_static = a_st * a_st.adjoint();
        } else {
            out.chi_static = RowMatXcd::Zero(p_sz, p_sz);
        }
    }

    return out;
}

inline void eval_bubble_at_z(const ActiveBubbleTable& tab, cd z_val, RowMatXcd& dst, RowMatXcd& scratch) {
    const Eigen::Index p_sz = tab.a_act.rows();
    const Eigen::Index n_act = tab.a_act.cols();
    if (n_act == 0) {
        dst.setZero(p_sz, p_sz);
        return;
    }
    scratch.resize(p_sz, n_act);
    for (Eigen::Index col = 0; col < n_act; ++col) {
        const std::size_t c_idx = static_cast<std::size_t>(col);
        const cd cw = tab.df_act[c_idx] / (z_val + tab.dxi_act[c_idx]);
        scratch.col(col) = tab.a_act.col(col) * cw;
    }
    dst.noalias() = scratch * tab.a_act_dag;
}

struct SdwLindhardRpaCppOut {
    std::vector<cd> rpa_pm;         // (N_uq * N_w * P * P)
    std::vector<cd> rpa_mp;         // (N_uq * N_w * P * P)
    std::vector<cd> bare_pm;        // (N_uq * N_w * P * P)
    std::vector<cd> bare_mp;        // (N_uq * N_w * P * P)
    std::vector<cd> rpa_zz;         // (N_uq * N_w * P * P)
    std::vector<cd> rpa_cc;         // (N_uq * N_w * P * P)
    std::vector<cd> chi0_pm_static; // (N_uq * P * P)
    std::vector<cd> chi0_uu_static; // (N_uq * P * P)
    std::vector<cd> chi0_dd_static; // (N_uq * P * P)
};

inline SdwLindhardRpaCppOut compute_sdw_lindhard_rpa_impl(
    int n1,
    int n2,
    int n3,
    int m_orb,
    const double* xi_up,
    const cd* evecs_up,
    const double* xi_dn,
    const cd* evecs_dn,
    const std::vector<std::array<int, 3>>& q_shifts,
    const std::vector<int>& pair_first,
    const std::vector<int>& pair_second,
    const RowMatXd& u_spin_real,
    const RowMatXd& u_charge_real,
    double kT,
    const std::vector<double>& omegas,
    double eta,
    bool include_static
) {
    const std::size_t n_uq = q_shifts.size();
    const std::size_t n_w = omegas.size();
    const int p_sz = static_cast<int>(pair_first.size());
    const std::size_t pp = static_cast<std::size_t>(p_sz * p_sz);

    RowMatXcd u_s = u_spin_real.cast<cd>();
    RowMatXcd u_c = u_charge_real.cast<cd>();
    RowMatXcd v_long(2 * p_sz, 2 * p_sz);
    v_long.topLeftCorner(p_sz, p_sz) = 0.5 * (u_c - u_s);
    v_long.topRightCorner(p_sz, p_sz) = 0.5 * (u_c + u_s);
    v_long.bottomLeftCorner(p_sz, p_sz) = 0.5 * (u_c + u_s);
    v_long.bottomRightCorner(p_sz, p_sz) = 0.5 * (u_c - u_s);

    SdwLindhardRpaCppOut out;
    out.rpa_pm.assign(n_uq * n_w * pp, cd(0.0, 0.0));
    out.rpa_mp.assign(n_uq * n_w * pp, cd(0.0, 0.0));
    out.bare_pm.assign(n_uq * n_w * pp, cd(0.0, 0.0));
    out.bare_mp.assign(n_uq * n_w * pp, cd(0.0, 0.0));
    out.rpa_zz.assign(n_uq * n_w * pp, cd(0.0, 0.0));
    out.rpa_cc.assign(n_uq * n_w * pp, cd(0.0, 0.0));
    if (include_static) {
        out.chi0_pm_static.assign(n_uq * pp, cd(0.0, 0.0));
        out.chi0_uu_static.assign(n_uq * pp, cd(0.0, 0.0));
        out.chi0_dd_static.assign(n_uq * pp, cd(0.0, 0.0));
    }

    auto copy_mat = [&](const RowMatXcd& src, cd* dst_ptr) {
        for (int r = 0; r < p_sz; ++r) {
            for (int c = 0; c < p_sz; ++c) {
                dst_ptr[r * p_sz + c] = src(r, c);
            }
        }
    };

    const int64_t nk_tot = static_cast<int64_t>(n1) * n2 * n3;
    const int64_t est_work = static_cast<int64_t>(n_uq) * (nk_tot * m_orb * m_orb * p_sz + static_cast<int64_t>(n_w) * p_sz * p_sz * p_sz);

    parallel_for_persistent_chunks(n_uq, std::size_t{1}, est_work, int64_t{32768}, [&](std::size_t q0, std::size_t q1, std::size_t, std::size_t) {
        const RowMatXcd eye_p = RowMatXcd::Identity(p_sz, p_sz);
        const RowMatXcd eye_2p = RowMatXcd::Identity(2 * p_sz, 2 * p_sz);
        RowMatXcd c_pm(p_sz, p_sz), c_mp(p_sz, p_sz), c_uu(p_sz, p_sz), c_dd(p_sz, p_sz);
        RowMatXcd r_pm(p_sz, p_sz), r_mp(p_sz, p_sz), r_zz(p_sz, p_sz), r_cc(p_sz, p_sz);
        RowMatXcd x0_2p(2 * p_sz, 2 * p_sz), chi_2p(2 * p_sz, 2 * p_sz);
        RowMatXcd scratch;

        for (std::size_t iu = q0; iu < q1; ++iu) {
            const auto& sh = q_shifts[iu];
            ActiveBubbleTable tab_pm = build_active_bubble_table(
                n1, n2, n3, m_orb, sh[0], sh[1], sh[2],
                xi_up, evecs_up, xi_dn, evecs_dn, pair_first, pair_second, kT, include_static
            );
            ActiveBubbleTable tab_uu = build_active_bubble_table(
                n1, n2, n3, m_orb, sh[0], sh[1], sh[2],
                xi_up, evecs_up, xi_up, evecs_up, pair_first, pair_second, kT, include_static
            );
            ActiveBubbleTable tab_dd = build_active_bubble_table(
                n1, n2, n3, m_orb, sh[0], sh[1], sh[2],
                xi_dn, evecs_dn, xi_dn, evecs_dn, pair_first, pair_second, kT, include_static
            );
            ActiveBubbleTable tab_mp;
            if (n_w > 0) {
                tab_mp = build_active_bubble_table(
                    n1, n2, n3, m_orb, sh[0], sh[1], sh[2],
                    xi_dn, evecs_dn, xi_up, evecs_up, pair_first, pair_second, kT, false
                );
            }

            if (include_static) {
                copy_mat(tab_pm.chi_static, out.chi0_pm_static.data() + iu * pp);
                copy_mat(tab_uu.chi_static, out.chi0_uu_static.data() + iu * pp);
                copy_mat(tab_dd.chi_static, out.chi0_dd_static.data() + iu * pp);
            }

            for (std::size_t iw = 0; iw < n_w; ++iw) {
                const cd z_val(omegas[iw], eta);
                eval_bubble_at_z(tab_pm, z_val, c_pm, scratch);
                eval_bubble_at_z(tab_mp, z_val, c_mp, scratch);
                eval_bubble_at_z(tab_uu, z_val, c_uu, scratch);
                eval_bubble_at_z(tab_dd, z_val, c_dd, scratch);

                r_pm = (eye_p - c_pm * u_s).partialPivLu().solve(c_pm);
                r_mp = (eye_p - c_mp * u_s).partialPivLu().solve(c_mp);

                x0_2p.setZero();
                x0_2p.topLeftCorner(p_sz, p_sz) = c_uu;
                x0_2p.bottomRightCorner(p_sz, p_sz) = c_dd;
                chi_2p = (eye_2p + x0_2p * v_long).partialPivLu().solve(x0_2p);

                const auto cuu_r = chi_2p.topLeftCorner(p_sz, p_sz);
                const auto cud_r = chi_2p.topRightCorner(p_sz, p_sz);
                const auto cdu_r = chi_2p.bottomLeftCorner(p_sz, p_sz);
                const auto cdd_r = chi_2p.bottomRightCorner(p_sz, p_sz);
                r_zz = 0.25 * (cuu_r + cdd_r - cud_r - cdu_r);
                r_cc = cuu_r + cdd_r + cud_r + cdu_r;

                const std::size_t off = (iu * n_w + iw) * pp;
                copy_mat(c_pm, out.bare_pm.data() + off);
                copy_mat(c_mp, out.bare_mp.data() + off);
                copy_mat(r_pm, out.rpa_pm.data() + off);
                copy_mat(r_mp, out.rpa_mp.data() + off);
                copy_mat(r_zz, out.rpa_zz.data() + off);
                copy_mat(r_cc, out.rpa_cc.data() + off);
            }
        }
    });

    return out;
}

} // namespace sdw_rpa_detail
} // namespace equipoise
