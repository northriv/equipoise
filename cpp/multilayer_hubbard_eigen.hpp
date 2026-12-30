// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// multilayer_hubbard_eigen.hpp — C++20 + Eigen + kamestm/kamepoolalloc engine for:
//   Bilayer & Trilayer 2D Multilayer Hubbard / Hubbard-Heisenberg Superconductivity (`MultilayerHubbardCpp`):
//   - Stacked 2D L_x x L_y x L_z planes (2 <= L_z <= 6; open vertical stacking, open/periodic bc_x, bc_y)
//     with intralayer hopping (t, t'), interlayer hybridization t_perp, on-site Hubbard U,
//     interlayer Heisenberg superexchange J_perp S_{r,l} . S_{r,l+1} (La_3Ni_2O_7 bilayer nickelate &
//     bilayer Hubbard limit), interlayer/intralayer density interactions (V_perp, V_intra),
//     inner/outer layer potential differentiation (delta_eps_inner / layer_potentials), and Zeeman hz.
//   - Column-spin-grouped vertical-rung Jordan-Wigner ordering:
//       mode_index(site, spin) = (2 * col + spin) * L_z + layer,  site = col * L_z + layer
//     so 12-coset Grassmann-even (Z_2^F) Fermionic CAMPS disentangles interlayer bonding/singlet
//     rungs directly on adjacent qubits (`chi = 1, S_EE = 0` on decoupled bonding dimers).
//   - Real-symmetric Kronecker (N_up, N_dn) Lanczos ED (`dim <= 860,000`, solving 3x2x2 Bilayers
//     [dim = 245,025] and 2x2x3 Trilayers [dim = 627,264] in ~0.15-0.35 s) with exact 4-point
//     Wick-subtracted site-disjoint interlayer s_+- (`P_BA^conn < 0`) & intralayer d_{x^2-y^2}
//     pair correlations, spin/charge gaps, and half-lattice entanglement entropy.
//   - Lock-free kamestm (`CampsFieldStmNode` + `atomic_nonzero_pod_queue`) cooperative multi-trial
//     and cross-parameter continuation scans across `t_perp, J_perp, U, V_perp, V_intra, delta_eps_inner, t, t_prime, hz`.
#pragma once
#include "kame_concurrency.hpp"

#include <bit>
#include <limits>
#include <numeric>
#include <thread>

#include "kondo_eigen.hpp"

namespace equipoise {

struct MultilayerHubbardObservablesCpp {
    std::string method = "ed";
    int lx = 2;
    int ly = 2;
    int n_layers = 2;
    int n_sites = 8;
    int num_qubits = 16;
    bool periodic_x = false;
    bool periodic_y = false;

    double t = 1.0;
    double t_prime = 0.0;
    double t_perp = 1.0;
    double U = 8.0;
    double J_perp = 0.0;
    double V_perp = 0.0;
    double V_intra = 0.0;
    double delta_eps_inner = 0.0;
    std::vector<double> layer_potentials;
    double hz = 0.0;

    int n_up = 4;
    int n_down = 4;
    int n_elec = 8;
    double filling = 1.0;
    double hole_doping = 0.0;
    int64_t sector_dimension = 0;
    int lanczos_iterations = 0;
    bool converged = true;

    double energy = 0.0;
    double energy_per_site = 0.0;
    double energy_per_spin = 0.0;
    double penalized_energy = 0.0;
    double energy_variance = std::numeric_limits<double>::quiet_NaN();
    double intra_sector_gap = std::numeric_limits<double>::quiet_NaN();
    double spin_gap = std::numeric_limits<double>::quiet_NaN();
    double charge_gap = std::numeric_limits<double>::quiet_NaN();
    double half_cut_entropy = 0.0;

    int chi_max = 0;
    int n_sweeps = 0;
    double penalty_weight = 0.0;
    double measured_n_up = 0.0;
    double measured_n_down = 0.0;
    double measured_n_elec = 0.0;
    double fermion_parity_expectation = 1.0;
    Eigen::VectorXd mps_bond_entropies;
    double mps_max_entropy = 0.0;
    double mean_interlayer_bond_entropy = 0.0;
    double mean_intercolumn_bond_entropy = 0.0;
    int num_clifford_gates = 0;
    int disentangle_moves = 0;
    int max_bond_dim_used = 1;

    Eigen::VectorXd site_density;
    Eigen::VectorXd site_sz;
    Eigen::VectorXd site_double_occupancy;
    Eigen::MatrixXd spin_corr_matrix;
    double pair_onsite_swave_nonlocal_sum = 0.0;
    Eigen::MatrixXd pair_interlayer_rung_matrix_conn;
    Eigen::MatrixXd pair_interlayer_rung_matrix_raw;
    Eigen::MatrixXd pair_intralayer_bond_matrix_conn;

    double pair_band_BB_nonlocal_sum = std::numeric_limits<double>::quiet_NaN();
    double pair_band_AA_nonlocal_sum = std::numeric_limits<double>::quiet_NaN();
    double pair_band_BA_interband_nonlocal_sum = std::numeric_limits<double>::quiet_NaN();
    double pair_spm_band_contrast_nonlocal_sum = std::numeric_limits<double>::quiet_NaN();

    double elapsed_s = 0.0;
};

class MultilayerHubbardCpp {
public:
    static constexpr int64_t kMaxMultilayerSectorEdDim = 860000;
    using RowMajorMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    using SiteTensor = std::array<Eigen::MatrixXcd, 2>;
    using TwoSiteBlock = std::array<Eigen::MatrixXcd, 4>;
    using PauliWordKey = std::pair<
        std::array<uint64_t, BitPackedPauliSumCpp::kWords>,
        std::array<uint64_t, BitPackedPauliSumCpp::kWords>
    >;

    struct IntraBond {
        int a = 0;
        int b = 0;
        int layer = 0;
        char orient = 'x';
    };

    struct VerticalRung {
        int a = 0;
        int b = 0;
        int x = 0;
        int y = 0;
        int layer_lo = 0;
    };

    struct MultilayerIncumbentState : public CampsStmIncumbentBase {
        double penalized_energy = std::numeric_limits<double>::infinity();
        MultilayerHubbardObservablesCpp obs;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors;
    };

    MultilayerHubbardCpp(
        int lx = 2,
        int ly = 2,
        int n_layers = 2,
        bool periodic_x = false,
        bool periodic_y = false,
        double t = 1.0,
        double t_prime = 0.0,
        double t_perp = 1.0,
        double U = 8.0,
        double J_perp = 0.0,
        double V_perp = 0.0,
        double V_intra = 0.0,
        std::vector<double> layer_potentials = {},
        double hz = 0.0,
        int n_up = -1,
        int n_down = -1
    )
        : lx_(lx),
          ly_(ly),
          n_layers_(n_layers),
          periodic_x_(periodic_x),
          periodic_y_(periodic_y),
          n_plane_sites_(lx * ly),
          n_sites_(lx * ly * n_layers),
          P_(2 * lx * ly * n_layers),
          t_(t),
          t_prime_(t_prime),
          t_perp_(t_perp),
          U_(U),
          J_perp_(J_perp),
          V_perp_(V_perp),
          V_intra_(V_intra),
          hz_(hz) {
        if (lx_ < 1 || ly_ < 1 || (lx_ * ly_) < 1) {
            throw std::invalid_argument("MultilayerHubbardCpp requires lx >= 1, ly >= 1");
        }
        if (n_layers_ < 2 || n_layers_ > 6) {
            throw std::invalid_argument("MultilayerHubbardCpp requires 2 <= n_layers <= 6");
        }
        if (P_ > 256 || n_sites_ > 30) {
            throw std::invalid_argument("MultilayerHubbardCpp requires n_sites <= 30 (P <= 60)");
        }
        if (layer_potentials.empty()) {
            layer_potentials_.assign(static_cast<size_t>(n_layers_), 0.0);
        } else {
            if (static_cast<int>(layer_potentials.size()) != n_layers_) {
                throw std::invalid_argument("layer_potentials length must equal n_layers");
            }
            layer_potentials_ = std::move(layer_potentials);
        }
        if (n_layers_ >= 3) {
            double inner_sum = 0.0;
            for (int l = 1; l < n_layers_ - 1; ++l) inner_sum += layer_potentials_[static_cast<size_t>(l)];
            const double inner_mean = inner_sum / static_cast<double>(n_layers_ - 2);
            const double outer_mean = 0.5 * (layer_potentials_.front() + layer_potentials_.back());
            delta_eps_inner_ = inner_mean - outer_mean;
        } else {
            delta_eps_inner_ = 0.0;
        }

        if (n_up < -1 || n_down < -1) {
            throw std::invalid_argument("(n_up, n_down) must be >= 0 (or -1 if omitted)");
        }
        if ((n_up >= 0) != (n_down >= 0)) {
            throw std::invalid_argument("Partial spin-sector specification (only n_up or only n_down) is ambiguous");
        }
        n_up_ = (n_up >= 0) ? n_up : ((n_sites_ + 1) / 2);
        n_down_ = (n_down >= 0) ? n_down : (n_sites_ / 2);
        if (n_up_ < 0 || n_up_ > n_sites_ || n_down_ < 0 || n_down_ > n_sites_) {
            throw std::invalid_argument("(n_up, n_down) out of range [0, n_sites]");
        }
        n_elec_ = n_up_ + n_down_;
        filling_ = static_cast<double>(n_elec_) / static_cast<double>(n_sites_);
        hole_doping_ = 1.0 - filling_;
        sector_dim_ = binom_i64_(n_sites_, n_up_) * binom_i64_(n_sites_, n_down_);

        build_geometry_();
    }

    int lx() const noexcept { return lx_; }
    int ly() const noexcept { return ly_; }
    int n_layers() const noexcept { return n_layers_; }
    int n_sites() const noexcept { return n_sites_; }
    int num_qubits() const noexcept { return P_; }
    int n_up() const noexcept { return n_up_; }
    int n_down() const noexcept { return n_down_; }
    int n_elec() const noexcept { return n_elec_; }
    int64_t sector_dimension() const noexcept { return sector_dim_; }

    int site_index(int x, int y, int ell) const noexcept {
        return (x * ly_ + y) * n_layers_ + ell;
    }

    std::tuple<int, int, int> site_coords(int s) const noexcept {
        const int col = s / n_layers_;
        const int ell = s % n_layers_;
        return {col / ly_, col % ly_, ell};
    }

    int mode_index(int site, int spin) const noexcept {
        const int col = site / n_layers_;
        const int ell = site % n_layers_;
        return (2 * col + spin) * n_layers_ + ell;
    }

    MultilayerHubbardObservablesCpp exact_sector_ed(
        bool compute_gap = true,
        bool compute_charge_gap = false,
        int max_iter = 240,
        double tol = 1e-11,
        uint64_t seed = 42ULL
    ) const {
        const auto t_start = std::chrono::steady_clock::now();
        if (sector_dim_ <= 0 || sector_dim_ > kMaxMultilayerSectorEdDim) {
            throw std::invalid_argument("MultilayerHubbardCpp sector dimension exceeds 860,000 limit");
        }

        SectorOps ops0 = build_sector_ops_(n_up_, n_down_);
        auto [evals, evecs, iters, var_h, conv_ed] = reorth_real_lanczos_lowest_diag_cpp(
            [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) {
                ops0.apply(vin, vout);
            },
            ops0.dim,
            compute_gap ? 2 : 1,
            max_iter,
            tol,
            seed
        );

        MultilayerHubbardObservablesCpp obs;
        init_obs_metadata_(obs, "ed");
        obs.lanczos_iterations = iters;
        obs.converged = conv_ed;
        obs.energy = evals(0);
        obs.energy_per_site = obs.energy / static_cast<double>(n_sites_);
        obs.energy_per_spin = obs.energy / static_cast<double>(P_);
        obs.energy_variance = var_h;
        if (compute_gap && evals.size() >= 2) {
            obs.intra_sector_gap = std::max(0.0, evals(1) - evals(0));
        }

        if (compute_gap && std::abs(hz_) < 1e-14 && n_up_ == n_down_ && n_up_ + 1 <= n_sites_ && n_down_ >= 1) {
            const int64_t dsp = binom_i64_(n_sites_, n_up_ + 1) * binom_i64_(n_sites_, n_down_ - 1);
            if (dsp > 0 && dsp <= kMaxMultilayerSectorEdDim) {
                SectorOps ops_sp = build_sector_ops_(n_up_ + 1, n_down_ - 1);
                auto [ev_sp, _1, _2, _3, _4] = reorth_real_lanczos_lowest_diag_cpp(
                    [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) {
                        ops_sp.apply(vin, vout);
                    },
                    ops_sp.dim, 1, max_iter, tol, seed + 19ULL
                );
                (void)_1; (void)_2; (void)_3; (void)_4;
                obs.spin_gap = ev_sp(0) - obs.energy;
            }
        }

        if (compute_charge_gap && n_elec_ >= 1 && n_elec_ + 1 <= 2 * n_sites_) {
            if (std::abs(hz_) > 1e-14) {
                auto min_energy_for_n = [&](int n_tot, uint64_t seed_off, double& out_e) -> bool {
                    bool found = false;
                    double best_e = std::numeric_limits<double>::infinity();
                    const int u_lo = std::max(0, n_tot - n_sites_);
                    const int u_hi = std::min(n_sites_, n_tot);
                    for (int nu_s = u_lo; nu_s <= u_hi; ++nu_s) {
                        const int nd_s = n_tot - nu_s;
                        const int64_t dim_s = binom_i64_(n_sites_, nu_s) * binom_i64_(n_sites_, nd_s);
                        if (dim_s <= 0 || dim_s > kMaxMultilayerSectorEdDim) {
                            return false;
                        }
                        double es_val = obs.energy;
                        if (!(nu_s == n_up_ && nd_s == n_down_)) {
                            SectorOps op_s = build_sector_ops_(nu_s, nd_s);
                            auto [ev_s, _a, _b, _c, _d] = reorth_real_lanczos_lowest_diag_cpp(
                                [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) { op_s.apply(vin, vout); },
                                op_s.dim, 1, max_iter, tol, seed + seed_off + 7ULL * static_cast<uint64_t>(nu_s)
                            );
                            (void)_a; (void)_b; (void)_c; (void)_d;
                            es_val = ev_s(0);
                        }
                        if (!found || es_val < best_e) {
                            best_e = es_val;
                            found = true;
                        }
                    }
                    out_e = best_e;
                    return found;
                };
                double e_n = 0.0, e_p = 0.0, e_m = 0.0;
                if (min_energy_for_n(n_elec_, 23ULL, e_n) &&
                    min_energy_for_n(n_elec_ + 1, 131ULL, e_p) &&
                    min_energy_for_n(n_elec_ - 1, 237ULL, e_m)) {
                    obs.charge_gap = e_p + e_m - 2.0 * e_n;
                }
            } else {
                const int nu_0 = (n_elec_ + 1) / 2;
                const int nd_0 = n_elec_ / 2;
                const int nu_p = (n_elec_ + 2) / 2;
                const int nd_p = (n_elec_ + 1) / 2;
                const int nu_m = n_elec_ / 2;
                const int nd_m = (n_elec_ - 1) / 2;
                if (nu_0 >= 0 && nu_0 <= n_sites_ && nd_0 >= 0 && nd_0 <= n_sites_
                    && nu_p >= 0 && nu_p <= n_sites_ && nd_p >= 0 && nd_p <= n_sites_
                    && nu_m >= 0 && nu_m <= n_sites_ && nd_m >= 0 && nd_m <= n_sites_) {
                    const int64_t dim_0 = binom_i64_(n_sites_, nu_0) * binom_i64_(n_sites_, nd_0);
                    const int64_t dim_p = binom_i64_(n_sites_, nu_p) * binom_i64_(n_sites_, nd_p);
                    const int64_t dim_m = binom_i64_(n_sites_, nu_m) * binom_i64_(n_sites_, nd_m);
                    if (dim_0 > 0 && dim_p > 0 && dim_m > 0 && std::max({dim_0, dim_p, dim_m}) <= kMaxMultilayerSectorEdDim) {
                        double e0_min_sz = obs.energy;
                        if (!((n_up_ == nu_0 && n_down_ == nd_0) || (n_up_ == nd_0 && n_down_ == nu_0))) {
                            SectorOps op_0 = build_sector_ops_(nu_0, nd_0);
                            auto [ev_0, _a, _b, _c, _d] = reorth_real_lanczos_lowest_diag_cpp(
                                [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) { op_0.apply(vin, vout); },
                                op_0.dim, 1, max_iter, tol, seed + 23ULL
                            );
                            (void)_a; (void)_b; (void)_c; (void)_d;
                            e0_min_sz = ev_0(0);
                        }
                        SectorOps op_p = build_sector_ops_(nu_p, nd_p);
                        SectorOps op_m = build_sector_ops_(nu_m, nd_m);
                        auto [ev_p, _p1, _p2, _p3, _p4] = reorth_real_lanczos_lowest_diag_cpp(
                            [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) { op_p.apply(vin, vout); },
                            op_p.dim, 1, max_iter, tol, seed + 31ULL
                        );
                        auto [ev_m, _m1, _m2, _m3, _m4] = reorth_real_lanczos_lowest_diag_cpp(
                            [&](const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) { op_m.apply(vin, vout); },
                            op_m.dim, 1, max_iter, tol, seed + 37ULL
                        );
                        (void)_p1; (void)_p2; (void)_p3; (void)_p4;
                        (void)_m1; (void)_m2; (void)_m3; (void)_m4;
                        obs.charge_gap = ev_p(0) + ev_m(0) - 2.0 * e0_min_sz;
                    }
                }
            }
        }

        const Eigen::Map<const RowMajorMat> p2d(evecs.col(0).data(), ops0.du, ops0.dd);
        evaluate_ed_observables_(ops0, p2d, obs);
        obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return obs;
    }

    MultilayerHubbardObservablesCpp run_camps(
        int chi_max = 32,
        int n_sweeps = 8,
        int mode = 2,
        double penalty_weight = -1.0,
        bool compute_variance = true,
        uint64_t seed = 42ULL,
        int n_trials = 1
    ) const {
        const auto t_start = std::chrono::steady_clock::now();
        double max_abs_lp = 0.0;
        for (double v : layer_potentials_) max_abs_lp = std::max(max_abs_lp, std::abs(v));
        const double scale = std::max(
            1.0,
            std::abs(t_) + std::abs(t_prime_) + std::abs(t_perp_) + std::abs(U_) +
                std::abs(J_perp_) + std::abs(V_perp_) + std::abs(V_intra_) + std::abs(hz_) + max_abs_lp
        );
        const double lam = (penalty_weight > 0.0) ? penalty_weight : std::max(10.0, 6.0 * scale);

        BitPackedPauliSumCpp h_phys(P_), h_pen(P_);
        double c_phys = 0.0, c_pen = 0.0;
        build_pauli_hamiltonian_(0.0, h_phys, c_phys);
        build_pauli_hamiltonian_(lam, h_pen, c_pen);

        const int nt = std::max(1, n_trials);
        std::vector<MultilayerIncumbentState> trials(static_cast<size_t>(nt));
        const unsigned hw = equipoise::effective_worker_threads();
        const int nw = std::min(nt, static_cast<int>(std::min(hw, 16U)));
        std::atomic<int> nxt{0};
        auto worker = [&]() {
            ScopedParallelNestingGuard nest_guard(nw > 1);
            while (true) {
                const int tr = nxt.fetch_add(1, std::memory_order_relaxed);
                if (tr >= nt) break;
                run_single_trial_(
                    h_phys, c_phys, h_pen, c_pen, lam, mode, chi_max, n_sweeps,
                    seed + 1009ULL * static_cast<uint64_t>(tr), tr, nullptr, &trials[static_cast<size_t>(tr)], false
                );
            }
        };
        if (nw > 1) {
            std::vector<std::thread> pool;
            for (int w = 1; w < nw; ++w) pool.emplace_back(worker);
            worker();
            for (auto& th : pool) th.join();
        } else {
            worker();
        }

        size_t best_i = 0;
        for (size_t i = 1; i < trials.size(); ++i) {
            if (trials[i].penalized_energy < trials[best_i].penalized_energy) best_i = i;
        }
        auto& winner = trials[best_i];
        if (compute_variance && P_ <= 28 && h_phys.num_terms <= 260) {
            finalize_variance_(h_phys, c_phys, winner);
        }
        winner.obs.method = (mode == 0) ? "mps" : ((mode == 1) ? "camps_u1" : "camps");
        winner.obs.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return std::move(winner.obs);
    }

    static std::tuple<std::vector<MultilayerHubbardObservablesCpp>, int64_t, int64_t, double> scan_parameter_stm(
        int lx,
        int ly,
        int n_layers,
        bool periodic_x,
        bool periodic_y,
        const std::string& param_name,
        const Eigen::Ref<const Eigen::VectorXd>& values,
        double base_t = 1.0,
        double base_t_prime = 0.0,
        double base_t_perp = 1.0,
        double base_U = 8.0,
        double base_J_perp = 0.0,
        double base_V_perp = 0.0,
        double base_V_intra = 0.0,
        double base_delta_eps_inner = 0.0,
        const std::vector<double>& base_layer_potentials = {},
        bool has_explicit_layer_potentials = false,
        double base_hz = 0.0,
        int n_up = -1,
        int n_down = -1,
        int chi_max = 32,
        int n_sweeps = 8,
        int mode = 2,
        int n_trials = 2,
        int coop_rounds = 1,
        bool compute_variance = true,
        uint64_t seed = 42ULL
    ) {
        using NodeT = CampsFieldStmNode;
        using Shot = Transactional::Snapshot<NodeT>;
        using Tr = Transactional::Transaction<NodeT>;

        const auto t_start = std::chrono::steady_clock::now();
        const int n_pts = static_cast<int>(values.size());
        if (n_pts < 1) return {{}, 0, 0, 0.0};
        const int nt = std::max(1, n_trials);
        const int P_tot = 2 * lx * ly * n_layers;

        struct ScanItem {
            std::unique_ptr<MultilayerHubbardCpp> model;
            BitPackedPauliSumCpp h_phys;
            BitPackedPauliSumCpp h_pen;
            double c_phys = 0.0;
            double c_pen = 0.0;
            double lam = 6.0;
            explicit ScanItem(int p) : h_phys(p), h_pen(p) {}
        };
        std::vector<ScanItem> items;
        items.reserve(static_cast<size_t>(n_pts));
        std::vector<std::shared_ptr<NodeT>> stm_nodes(static_cast<size_t>(n_pts));

        for (int i = 0; i < n_pts; ++i) {
            double tv = base_t, tpv = base_t_prime, tprv = base_t_perp, uv = base_U;
            double jpv = base_J_perp, vpv = base_V_perp, viv = base_V_intra, deiv = base_delta_eps_inner, hzv = base_hz;
            bool use_explicit_lp = has_explicit_layer_potentials;
            const double pv = values(i);
            if (param_name == "t_perp") tprv = pv;
            else if (param_name == "J_perp") jpv = pv;
            else if (param_name == "U") uv = pv;
            else if (param_name == "V_perp") vpv = pv;
            else if (param_name == "V_intra") viv = pv;
            else if (param_name == "delta_eps_inner") { deiv = pv; use_explicit_lp = false; }
            else if (param_name == "t") tv = pv;
            else if (param_name == "t_prime" || param_name == "t'") tpv = pv;
            else if (param_name == "hz") hzv = pv;
            else throw std::invalid_argument("Unsupported MultilayerHubbardCpp scan parameter: " + param_name);

            std::vector<double> lp;
            if (use_explicit_lp && static_cast<int>(base_layer_potentials.size()) == n_layers) {
                lp = base_layer_potentials;
            } else {
                lp.assign(static_cast<size_t>(n_layers), 0.0);
                if (n_layers >= 3) {
                    for (int l = 1; l < n_layers - 1; ++l) lp[static_cast<size_t>(l)] = deiv;
                }
            }

            ScanItem it(P_tot);
            it.model = std::make_unique<MultilayerHubbardCpp>(
                lx, ly, n_layers, periodic_x, periodic_y,
                tv, tpv, tprv, uv, jpv, vpv, viv, lp, hzv, n_up, n_down
            );
            double max_abs_lp = 0.0;
            for (double v : lp) max_abs_lp = std::max(max_abs_lp, std::abs(v));
            const double sc = std::max(
                1.0,
                std::abs(tv) + std::abs(tpv) + std::abs(tprv) + std::abs(uv) +
                    std::abs(jpv) + std::abs(vpv) + std::abs(viv) + std::abs(hzv) + max_abs_lp
            );
            it.lam = std::max(10.0, 6.0 * sc);
            it.model->build_pauli_hamiltonian_(0.0, it.h_phys, it.c_phys);
            it.model->build_pauli_hamiltonian_(it.lam, it.h_pen, it.c_pen);
            items.push_back(std::move(it));
            stm_nodes[static_cast<size_t>(i)].reset(NodeT::create<NodeT>());
        }

        const int total_tasks = n_pts * nt;
        auto task_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
        for (int i = 0; i < n_pts; ++i)
            for (int tr = 0; tr < nt; ++tr)
                task_q->push((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(tr));

        const unsigned hw = equipoise::effective_worker_threads();
        const int nw = std::min(total_tasks, static_cast<int>(std::min(hw, 24U)));
        auto done_tasks = std::make_shared<std::atomic<int>>(0);
        auto run_h = current_thread_run_handle();
        const int total_coop_tasks = (n_pts >= 2 && coop_rounds > 0) ? (coop_rounds * 2 * (n_pts - 1)) : 0;
        const int grand_total = total_tasks + total_coop_tasks;
        if (run_h) {
            run_h->attach_camps_scan(param_name, values, static_cast<double>(P_tot), stm_nodes, grand_total);
            run_h->set_scan_phase("phase1_independent_trials", 0, done_tasks, grand_total);
        }
        auto phase1 = [&]() {
            StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
            Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
            while (!(run_h && run_h->stop_requested()) && done_tasks->load(std::memory_order_acquire) < total_tasks) {
                const uint64_t tok = task_q->atomicPopAny();
                if (tok == 0ULL) {
                    if (run_h && run_h->stop_requested()) break;
                    pause4spin();
                    std::this_thread::yield();
                    continue;
                }
                const int i = static_cast<int>((tok >> 16) & 0xFFFFULL);
                const int tr = static_cast<int>(tok & 0xFFFFULL);
                const auto& it = items[static_cast<size_t>(i)];
                local_shared_ptr<MultilayerIncumbentState> cand(new MultilayerIncumbentState());
                it.model->run_single_trial_(
                    it.h_phys, it.c_phys, it.h_pen, it.c_pen, it.lam, mode, chi_max, n_sweeps,
                    seed + 1009ULL * static_cast<uint64_t>(tr) + 7919ULL * static_cast<uint64_t>(i),
                    tr, nullptr, cand.get(), false
                );
                if (run_h && run_h->stop_requested()) break;
                stm_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& txn) -> bool {
                    auto& pl = txn[*stm_nodes[static_cast<size_t>(i)]];
                    if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1e-12) return false;
                    pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                    pl.generation += 1;
                    return true;
                });
                done_tasks->fetch_add(1, std::memory_order_release);
            }
        };
        {
            std::vector<std::thread> pool;
            for (int w = 1; w < nw; ++w) pool.emplace_back(phase1);
            phase1();
            for (auto& th : pool) th.join();
        }
        if (run_h) run_h->check_or_throw_stopped();

        if (n_pts >= 2 && coop_rounds > 0) {
            const int warm_sweeps = std::max(4, n_sweeps / 2);
            for (int rd = 0; rd < coop_rounds; ++rd) {
                std::vector<uint64_t> ctoks;
                for (int i = 0; i < n_pts; ++i) {
                    if (i > 0) ctoks.push_back((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i - 1));
                    if (i + 1 < n_pts) ctoks.push_back((uint64_t{1} << 32) | (static_cast<uint64_t>(i) << 16) | static_cast<uint64_t>(i + 1));
                }
                const int ccnt = static_cast<int>(ctoks.size());
                auto cq = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
                for (uint64_t ct : ctoks) cq->push(ct);
                auto done_c = std::make_shared<std::atomic<int>>(0);
                if (run_h) {
                    run_h->set_scan_phase("phase2_cooperative_stm", total_tasks + rd * ccnt, done_c, grand_total);
                }
                const int nwc = std::min(ccnt, static_cast<int>(std::min(hw, 24U)));
                auto cworker = [&]() {
                    StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                    Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
                    while (!(run_h && run_h->stop_requested()) && done_c->load(std::memory_order_acquire) < ccnt) {
                        const uint64_t tok = cq->atomicPopAny();
                        if (tok == 0ULL) {
                            if (run_h && run_h->stop_requested()) break;
                            pause4spin();
                            std::this_thread::yield();
                            continue;
                        }
                        const int i = static_cast<int>((tok >> 16) & 0xFFFFULL);
                        const int nb = static_cast<int>(tok & 0xFFFFULL);
                        local_shared_ptr<CampsStmIncumbentBase> nb_base;
                        { Shot shot(*stm_nodes[static_cast<size_t>(nb)]); nb_base = shot[*stm_nodes[static_cast<size_t>(nb)]].incumbent; }
                        if (nb_base) {
                            const auto* nb_st = static_cast<const MultilayerIncumbentState*>(nb_base.get());
                            const auto& it = items[static_cast<size_t>(i)];
                            local_shared_ptr<MultilayerIncumbentState> cand(new MultilayerIncumbentState());
                            it.model->run_single_trial_(
                                it.h_phys, it.c_phys, it.h_pen, it.c_pen, it.lam, mode, chi_max, warm_sweeps,
                                seed ^ (0xBF58476D1CE4E5B9ULL * static_cast<uint64_t>(rd * 4096 + i * 31 + nb + 1)),
                                0, nb_st, cand.get(), false
                            );
                            if (run_h && run_h->stop_requested()) break;
                            stm_nodes[static_cast<size_t>(i)]->iterate_commit_while([&](Tr& txn) -> bool {
                                auto& pl = txn[*stm_nodes[static_cast<size_t>(i)]];
                                if (pl.incumbent && pl.incumbent->energy <= cand->energy + 1e-12) return false;
                                pl.incumbent = local_shared_ptr<CampsStmIncumbentBase>(cand);
                                pl.generation += 1;
                                pl.coop_improvements += 1;
                                return true;
                            });
                        }
                        done_c->fetch_add(1, std::memory_order_release);
                    }
                };
                std::vector<std::thread> pool;
                for (int w = 1; w < nwc; ++w) pool.emplace_back(cworker);
                cworker();
                for (auto& th : pool) th.join();
                if (run_h) run_h->check_or_throw_stopped();
            }
        }
        if (run_h) {
            run_h->set_scan_phase("finalizing_observables", grand_total, nullptr, grand_total);
        }

        std::vector<MultilayerHubbardObservablesCpp> out(static_cast<size_t>(n_pts));
        int64_t total_commits = 0, total_coop = 0;
        std::vector<MultilayerIncumbentState*> winners(static_cast<size_t>(n_pts), nullptr);
        for (int i = 0; i < n_pts; ++i) {
            total_commits += static_cast<int64_t>(stm_nodes[static_cast<size_t>(i)]->numTransactionsCommitted());
            Shot shot(*stm_nodes[static_cast<size_t>(i)]);
            const auto& pl = shot[*stm_nodes[static_cast<size_t>(i)]];
            total_coop += static_cast<int64_t>(pl.coop_improvements);
            winners[static_cast<size_t>(i)] = const_cast<MultilayerIncumbentState*>(
                static_cast<const MultilayerIncumbentState*>(pl.incumbent.get())
            );
        }

        if (compute_variance && P_tot <= 28) {
            std::atomic<int> v_idx{0};
            const int nwv = std::min(n_pts, static_cast<int>(std::min(hw, 16U)));
            auto vworker = [&]() {
                ScopedParallelNestingGuard nest_guard(nwv > 1);
                while (true) {
                    const int i = v_idx.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_pts) break;
                    if (winners[static_cast<size_t>(i)] != nullptr
                        && items[static_cast<size_t>(i)].h_phys.num_terms <= 260) {
                        items[static_cast<size_t>(i)].model->finalize_variance_(
                            items[static_cast<size_t>(i)].h_phys,
                            items[static_cast<size_t>(i)].c_phys,
                            *winners[static_cast<size_t>(i)]
                        );
                    }
                }
            };
            std::vector<std::thread> pool;
            for (int w = 1; w < nwv; ++w) pool.emplace_back(vworker);
            vworker();
            for (auto& th : pool) th.join();
        }

        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        const std::string m_str = (mode == 0) ? "mps" : ((mode == 1) ? "camps_u1" : "camps");
        for (int i = 0; i < n_pts; ++i) {
            winners[static_cast<size_t>(i)]->obs.method = m_str;
            winners[static_cast<size_t>(i)]->obs.elapsed_s = wall_s / static_cast<double>(n_pts);
            out[static_cast<size_t>(i)] = std::move(winners[static_cast<size_t>(i)]->obs);
        }
        return {std::move(out), total_commits, total_coop, wall_s};
    }

private:
    int lx_ = 2;
    int ly_ = 2;
    int n_layers_ = 2;
    bool periodic_x_ = false;
    bool periodic_y_ = false;
    int n_plane_sites_ = 4;
    int n_sites_ = 8;
    int P_ = 16;

    double t_ = 1.0;
    double t_prime_ = 0.0;
    double t_perp_ = 1.0;
    double U_ = 8.0;
    double J_perp_ = 0.0;
    double V_perp_ = 0.0;
    double V_intra_ = 0.0;
    double delta_eps_inner_ = 0.0;
    std::vector<double> layer_potentials_;
    double hz_ = 0.0;

    int n_up_ = 4;
    int n_down_ = 4;
    int n_elec_ = 8;
    double filling_ = 1.0;
    double hole_doping_ = 0.0;
    int64_t sector_dim_ = 0;

    std::vector<IntraBond> intralayer_nn_bonds_;
    std::vector<std::tuple<int, int, int>> intralayer_nnn_bonds_;
    std::vector<VerticalRung> vertical_rungs_;

    struct HopTriplet {
        int src = 0;
        int dst = 0;
        double val = 0.0;
    };

    struct JperpSwapTable {
        std::vector<int> u_src;
        std::vector<int> u_dst;
        std::vector<double> u_sgn;
        std::vector<int> d_src;
        std::vector<int> d_dst;
        std::vector<double> d_sgn;
        double prefactor = 0.0; // -0.5 * J_perp
    };

    struct SectorOps {
        int du = 0;
        int dd = 0;
        int64_t dim = 0;
        std::vector<uint32_t> st_u, st_d;
        std::unordered_map<uint32_t, int> map_u, map_d;
        RowMajorMat v_diag;
        std::vector<HopTriplet> hop_u, hop_d;
        bool use_dense = false;
        RowMajorMat t_u_dense, t_d_dense;
        std::vector<JperpSwapTable> jperp_swaps;

        void apply(const Eigen::Ref<const Eigen::VectorXd>& vin, Eigen::VectorXd& vout) const {
            vout.resize(dim);
            Eigen::Map<const RowMajorMat> x(vin.data(), du, dd);
            Eigen::Map<RowMajorMat> y(vout.data(), du, dd);
            y = v_diag.cwiseProduct(x);
            if (use_dense) {
                y.noalias() += t_u_dense * x;
                y.noalias() += x * t_d_dense.transpose();
            } else {
                for (const auto& h : hop_u) {
                    y.row(h.dst).noalias() += h.val * x.row(h.src);
                }
                if (!hop_d.empty()) {
                    RowMajorMat xt = x.transpose();
                    RowMajorMat yt = RowMajorMat::Zero(dd, du);
                    for (const auto& h : hop_d) {
                        yt.row(h.dst).noalias() += h.val * xt.row(h.src);
                    }
                    y.noalias() += yt.transpose();
                }
            }
            if (!jperp_swaps.empty()) {
                const double* x_ptr = x.data();
                double* y_ptr = y.data();
                for (const auto& sw : jperp_swaps) {
                    const size_t nu_s = sw.u_src.size();
                    const size_t nd_s = sw.d_src.size();
                    for (size_t k = 0; k < nu_s; ++k) {
                        const double cu = sw.prefactor * sw.u_sgn[k];
                        const double* x_row = x_ptr + static_cast<size_t>(sw.u_src[k]) * static_cast<size_t>(dd);
                        double* y_row = y_ptr + static_cast<size_t>(sw.u_dst[k]) * static_cast<size_t>(dd);
                        for (size_t l = 0; l < nd_s; ++l) {
                            y_row[sw.d_dst[l]] += cu * sw.d_sgn[l] * x_row[sw.d_src[l]];
                        }
                    }
                }
            }
        }
    };

    static int64_t binom_i64_(int n, int k) noexcept {
        if (k < 0 || k > n) return 0;
        if (k == 0 || k == n) return 1;
        const int kk = std::min(k, n - k);
        int64_t r = 1;
        for (int i = 1; i <= kk; ++i) r = (r * static_cast<int64_t>(n - kk + i)) / static_cast<int64_t>(i);
        return r;
    }

    static std::vector<uint32_t> enumerate_masks_(int n_bits, int k_ones) {
        if (k_ones < 0 || k_ones > n_bits) return {};
        if (k_ones == 0) return {0U};
        std::vector<uint32_t> out;
        out.reserve(static_cast<size_t>(binom_i64_(n_bits, k_ones)));
        uint32_t cur = (uint32_t{1} << k_ones) - 1U;
        const uint32_t lim = uint32_t{1} << n_bits;
        while (cur < lim) {
            out.push_back(cur);
            const uint32_t c = cur & (~cur + 1U);
            const uint32_t r = cur + c;
            cur = (((r ^ cur) >> 2) / c) | r;
        }
        return out;
    }

    void init_obs_metadata_(MultilayerHubbardObservablesCpp& obs, const std::string& m_name) const {
        obs.method = m_name;
        obs.lx = lx_;
        obs.ly = ly_;
        obs.n_layers = n_layers_;
        obs.n_sites = n_sites_;
        obs.num_qubits = P_;
        obs.periodic_x = periodic_x_;
        obs.periodic_y = periodic_y_;
        obs.t = t_;
        obs.t_prime = t_prime_;
        obs.t_perp = t_perp_;
        obs.U = U_;
        obs.J_perp = J_perp_;
        obs.V_perp = V_perp_;
        obs.V_intra = V_intra_;
        obs.delta_eps_inner = delta_eps_inner_;
        obs.layer_potentials = layer_potentials_;
        obs.hz = hz_;
        obs.n_up = n_up_;
        obs.n_down = n_down_;
        obs.n_elec = n_elec_;
        obs.filling = filling_;
        obs.hole_doping = hole_doping_;
        obs.sector_dimension = sector_dim_;
    }

    void build_geometry_() {
        // 1. Intralayer NN bonds (matching MultilayerHubbardModel.intralayer_nn_bonds)
        std::set<std::pair<int, int>> seen_nn;
        for (int ell = 0; ell < n_layers_; ++ell) {
            const int nx_max = (periodic_x_ && lx_ > 2) ? lx_ : (lx_ - 1);
            for (int x = 0; x < nx_max; ++x) {
                const int x2 = (x + 1) % lx_;
                for (int y = 0; y < ly_; ++y) {
                    const int a = site_index(x, y, ell), b = site_index(x2, y, ell);
                    if (a == b) continue;
                    const auto key = std::minmax(a, b);
                    if (seen_nn.insert(key).second) {
                        intralayer_nn_bonds_.push_back({key.first, key.second, ell, 'x'});
                    }
                }
            }
            const int ny_max = (periodic_y_ && ly_ > 2) ? ly_ : (ly_ - 1);
            for (int x = 0; x < lx_; ++x) {
                for (int y = 0; y < ny_max; ++y) {
                    const int y2 = (y + 1) % ly_;
                    const int a = site_index(x, y, ell), b = site_index(x, y2, ell);
                    if (a == b) continue;
                    const auto key = std::minmax(a, b);
                    if (seen_nn.insert(key).second) {
                        intralayer_nn_bonds_.push_back({key.first, key.second, ell, 'y'});
                    }
                }
            }
        }

        // 2. Intralayer NNN diagonal bonds (matching MultilayerHubbardModel.intralayer_nnn_bonds)
        if (lx_ >= 2 && ly_ >= 2) {
            std::set<std::pair<int, int>> seen_nnn;
            const int nx_max = (periodic_x_ && lx_ > 2) ? lx_ : (lx_ - 1);
            const int ny_max = (periodic_y_ && ly_ > 2) ? ly_ : (ly_ - 1);
            for (int ell = 0; ell < n_layers_; ++ell) {
                for (int x = 0; x < nx_max; ++x) {
                    const int x2 = (x + 1) % lx_;
                    for (int y = 0; y < ny_max; ++y) {
                        const int y2 = (y + 1) % ly_;
                        for (const auto& [a, b] : std::array<std::pair<int, int>, 2>{{
                            {site_index(x, y, ell), site_index(x2, y2, ell)},
                            {site_index(x2, y, ell), site_index(x, y2, ell)}
                        }}) {
                            if (a == b) continue;
                            const auto key = std::minmax(a, b);
                            if (seen_nnn.insert(key).second) {
                                intralayer_nnn_bonds_.emplace_back(key.first, key.second, ell);
                            }
                        }
                    }
                }
            }
        }

        // 3. Interlayer vertical rungs (matching MultilayerHubbardModel.interlayer_vertical_rungs)
        for (int x = 0; x < lx_; ++x) {
            for (int y = 0; y < ly_; ++y) {
                for (int ell = 0; ell < n_layers_ - 1; ++ell) {
                    vertical_rungs_.push_back({site_index(x, y, ell), site_index(x, y, ell + 1), x, y, ell});
                }
            }
        }
    }

    SectorOps build_sector_ops_(int nu, int nd) const {
        SectorOps op;
        op.st_u = enumerate_masks_(n_sites_, nu);
        op.st_d = enumerate_masks_(n_sites_, nd);
        op.du = static_cast<int>(op.st_u.size());
        op.dd = static_cast<int>(op.st_d.size());
        op.dim = static_cast<int64_t>(op.du) * op.dd;
        op.map_u.reserve(static_cast<size_t>(op.du * 2));
        op.map_d.reserve(static_cast<size_t>(op.dd * 2));
        for (int r = 0; r < op.du; ++r) op.map_u[op.st_u[static_cast<size_t>(r)]] = r;
        for (int r = 0; r < op.dd; ++r) op.map_d[op.st_d[static_cast<size_t>(r)]] = r;

        std::vector<std::tuple<int, int, double>> hb;
        if (std::abs(t_) > 1e-15) {
            for (const auto& b : intralayer_nn_bonds_) hb.emplace_back(b.a, b.b, t_);
        }
        if (std::abs(t_prime_) > 1e-15) {
            for (const auto& [a, b, _] : intralayer_nnn_bonds_) hb.emplace_back(a, b, t_prime_);
        }
        if (std::abs(t_perp_) > 1e-15) {
            for (const auto& vr : vertical_rungs_) hb.emplace_back(vr.a, vr.b, t_perp_);
        }

        auto build_hops = [&](const std::vector<uint32_t>& st, const std::unordered_map<uint32_t, int>& mp) {
            std::vector<HopTriplet> hops;
            for (int r = 0; r < static_cast<int>(st.size()); ++r) {
                const uint32_t m = st[static_cast<size_t>(r)];
                std::map<int, double> row_e;
                for (const auto& [a, b, amp] : hb) {
                    if (std::abs(amp) <= 1e-15 || a == b) continue;
                    if (((m >> a) & 1U) == ((m >> b) & 1U)) continue;
                    const int lo = std::min(a, b), hi = std::max(a, b);
                    const uint32_t btw = ((uint32_t{1} << hi) - 1U) ^ ((uint32_t{1} << (lo + 1)) - 1U);
                    const double sgn = (std::popcount(m & btw) & 1) ? -1.0 : 1.0;
                    const int c = mp.at(m ^ (uint32_t{1} << a) ^ (uint32_t{1} << b));
                    row_e[c] += -amp * sgn;
                }
                for (const auto& [c, v] : row_e) {
                    if (std::abs(v) > 1e-15) hops.push_back({c, r, v});
                }
            }
            return hops;
        };
        op.hop_u = build_hops(op.st_u, op.map_u);
        op.hop_d = build_hops(op.st_d, op.map_d);

        op.use_dense = (std::max(op.du, op.dd) <= 24);
        if (op.use_dense) {
            op.t_u_dense = RowMajorMat::Zero(op.du, op.du);
            for (const auto& h : op.hop_u) op.t_u_dense(h.dst, h.src) += h.val;
            op.t_d_dense = RowMajorMat::Zero(op.dd, op.dd);
            for (const auto& h : op.hop_d) op.t_d_dense(h.dst, h.src) += h.val;
        }

        // Diagonal potential + interaction energy matrix V_diag(du, dd)
        std::vector<double> eps_site(static_cast<size_t>(n_sites_), 0.0);
        for (int s = 0; s < n_sites_; ++s) {
            const auto [_, __, ell] = site_coords(s);
            eps_site[static_cast<size_t>(s)] = layer_potentials_[static_cast<size_t>(ell)];
        }
        struct VBond { int a; int b; double c_same; double c_opp; };
        std::vector<VBond> vbonds;
        if (std::abs(V_perp_) > 1e-15 || std::abs(J_perp_) > 1e-15) {
            for (const auto& vr : vertical_rungs_) {
                vbonds.push_back({vr.a, vr.b, V_perp_ + 0.25 * J_perp_, V_perp_ - 0.25 * J_perp_});
            }
        }
        if (std::abs(V_intra_) > 1e-15) {
            for (const auto& b : intralayer_nn_bonds_) {
                vbonds.push_back({b.a, b.b, V_intra_, V_intra_});
            }
        }

        std::vector<double> eu(static_cast<size_t>(op.du), -0.5 * hz_ * static_cast<double>(nu));
        std::vector<double> ed(static_cast<size_t>(op.dd), +0.5 * hz_ * static_cast<double>(nd));
        for (int r = 0; r < op.du; ++r) {
            const uint32_t mu = op.st_u[static_cast<size_t>(r)];
            double e_acc = eu[static_cast<size_t>(r)];
            for (int s = 0; s < n_sites_; ++s) {
                if ((mu >> s) & 1U) e_acc += eps_site[static_cast<size_t>(s)];
            }
            for (const auto& vb : vbonds) {
                if (((mu >> vb.a) & 1U) && ((mu >> vb.b) & 1U)) e_acc += vb.c_same;
            }
            eu[static_cast<size_t>(r)] = e_acc;
        }
        for (int c = 0; c < op.dd; ++c) {
            const uint32_t md = op.st_d[static_cast<size_t>(c)];
            double e_acc = ed[static_cast<size_t>(c)];
            for (int s = 0; s < n_sites_; ++s) {
                if ((md >> s) & 1U) e_acc += eps_site[static_cast<size_t>(s)];
            }
            for (const auto& vb : vbonds) {
                if (((md >> vb.a) & 1U) && ((md >> vb.b) & 1U)) e_acc += vb.c_same;
            }
            ed[static_cast<size_t>(c)] = e_acc;
        }

        op.v_diag.resize(op.du, op.dd);
        const bool has_opp_vb = std::any_of(vbonds.begin(), vbonds.end(), [](const VBond& vb) { return std::abs(vb.c_opp) > 1e-15; });
        for (int r = 0; r < op.du; ++r) {
            const uint32_t mu = op.st_u[static_cast<size_t>(r)];
            const double eur = eu[static_cast<size_t>(r)];
            for (int c = 0; c < op.dd; ++c) {
                const uint32_t md = op.st_d[static_cast<size_t>(c)];
                double v = eur + ed[static_cast<size_t>(c)] + U_ * static_cast<double>(std::popcount(mu & md));
                if (has_opp_vb) {
                    for (const auto& vb : vbonds) {
                        if (std::abs(vb.c_opp) <= 1e-15) continue;
                        const int u_a = (mu >> vb.a) & 1U, u_b = (mu >> vb.b) & 1U;
                        const int d_a = (md >> vb.a) & 1U, d_b = (md >> vb.b) & 1U;
                        if (u_a & d_b) v += vb.c_opp;
                        if (u_b & d_a) v += vb.c_opp;
                    }
                }
                op.v_diag(r, c) = v;
            }
        }

        // Precompute transverse J_perp spin-exchange index tables
        if (std::abs(J_perp_) > 1e-15) {
            for (const auto& vr : vertical_rungs_) {
                const int lo = std::min(vr.a, vr.b), hi = std::max(vr.a, vr.b);
                const uint32_t btw = ((uint32_t{1} << hi) - 1U) ^ ((uint32_t{1} << (lo + 1)) - 1U);
                for (const auto& [src_s, dst_s] : std::array<std::pair<int, int>, 2>{{{vr.a, vr.b}, {vr.b, vr.a}}}) {
                    JperpSwapTable sw;
                    sw.prefactor = -0.5 * J_perp_;
                    const uint32_t flip = (uint32_t{1} << src_s) ^ (uint32_t{1} << dst_s);
                    for (int r = 0; r < op.du; ++r) {
                        const uint32_t mu = op.st_u[static_cast<size_t>(r)];
                        if (((mu >> src_s) & 1U) && !((mu >> dst_s) & 1U)) {
                            sw.u_src.push_back(r);
                            sw.u_dst.push_back(op.map_u.at(mu ^ flip));
                            sw.u_sgn.push_back((std::popcount(mu & btw) & 1) ? -1.0 : 1.0);
                        }
                    }
                    for (int c = 0; c < op.dd; ++c) {
                        const uint32_t md = op.st_d[static_cast<size_t>(c)];
                        if (((md >> dst_s) & 1U) && !((md >> src_s) & 1U)) {
                            sw.d_src.push_back(c);
                            sw.d_dst.push_back(op.map_d.at(md ^ flip));
                            sw.d_sgn.push_back((std::popcount(md & btw) & 1) ? -1.0 : 1.0);
                        }
                    }
                    if (!sw.u_src.empty() && !sw.d_src.empty()) {
                        op.jperp_swaps.push_back(std::move(sw));
                    }
                }
            }
        }
        return op;
    }

    void evaluate_ed_observables_(
        const SectorOps& ops0,
        const Eigen::Ref<const RowMajorMat>& p2d,
        MultilayerHubbardObservablesCpp& obs
    ) const {
        const int ns = n_sites_, du = ops0.du, dd = ops0.dd;
        RowMajorMat psq = p2d.cwiseProduct(p2d);
        Eigen::VectorXd wu = psq.rowwise().sum();
        Eigen::VectorXd wd = psq.colwise().sum().transpose();

        Eigen::MatrixXd bu(du, ns), bd(dd, ns);
        for (int r = 0; r < du; ++r)
            for (int s = 0; s < ns; ++s) bu(r, s) = static_cast<double>((ops0.st_u[static_cast<size_t>(r)] >> s) & 1U);
        for (int c = 0; c < dd; ++c)
            for (int s = 0; s < ns; ++s) bd(c, s) = static_cast<double>((ops0.st_d[static_cast<size_t>(c)] >> s) & 1U);

        Eigen::VectorXd occ_u = bu.transpose() * wu;
        Eigen::VectorXd occ_d = bd.transpose() * wd;
        obs.site_density = occ_u + occ_d;
        obs.site_sz = 0.5 * (occ_u - occ_d);
        obs.site_double_occupancy.resize(ns);
        for (int s = 0; s < ns; ++s) {
            obs.site_double_occupancy(s) = bu.col(s).dot(psq * bd.col(s));
        }

        // Precompute single-spin transition lists A_{a,b}^{(sigma)} = c_{a,sigma}^dag c_{b,sigma}
        struct TransList {
            std::vector<int> src;
            std::vector<int> dst;
            std::vector<double> sgn;
        };
        std::vector<TransList> u_trans(static_cast<size_t>(ns * ns)), d_trans(static_cast<size_t>(ns * ns));
        for (int a = 0; a < ns; ++a) {
            for (int b = 0; b < ns; ++b) {
                auto& ut = u_trans[static_cast<size_t>(a * ns + b)];
                auto& dt = d_trans[static_cast<size_t>(a * ns + b)];
                if (a == b) {
                    for (int r = 0; r < du; ++r) {
                        if ((ops0.st_u[static_cast<size_t>(r)] >> a) & 1U) {
                            ut.src.push_back(r); ut.dst.push_back(r); ut.sgn.push_back(1.0);
                        }
                    }
                    for (int c = 0; c < dd; ++c) {
                        if ((ops0.st_d[static_cast<size_t>(c)] >> a) & 1U) {
                            dt.src.push_back(c); dt.dst.push_back(c); dt.sgn.push_back(1.0);
                        }
                    }
                } else {
                    const int lo = std::min(a, b), hi = std::max(a, b);
                    const uint32_t btw = ((uint32_t{1} << hi) - 1U) ^ ((uint32_t{1} << (lo + 1)) - 1U);
                    const uint32_t flip = (uint32_t{1} << a) ^ (uint32_t{1} << b);
                    for (int r = 0; r < du; ++r) {
                        const uint32_t mu = ops0.st_u[static_cast<size_t>(r)];
                        if (((mu >> b) & 1U) && !((mu >> a) & 1U)) {
                            ut.src.push_back(r);
                            ut.dst.push_back(ops0.map_u.at(mu ^ flip));
                            ut.sgn.push_back((std::popcount(mu & btw) & 1) ? -1.0 : 1.0);
                        }
                    }
                    for (int c = 0; c < dd; ++c) {
                        const uint32_t md = ops0.st_d[static_cast<size_t>(c)];
                        if (((md >> b) & 1U) && !((md >> a) & 1U)) {
                            dt.src.push_back(c);
                            dt.dst.push_back(ops0.map_d.at(md ^ flip));
                            dt.sgn.push_back((std::popcount(md & btw) & 1) ? -1.0 : 1.0);
                        }
                    }
                }
            }
        }

        // 1. Exact spin-resolved 1-RDMs G_up(a, b), G_dn(a, b)
        Eigen::MatrixXd g_up = Eigen::MatrixXd::Zero(ns, ns);
        Eigen::MatrixXd g_dn = Eigen::MatrixXd::Zero(ns, ns);
        for (int s = 0; s < ns; ++s) {
            g_up(s, s) = occ_u(s);
            g_dn(s, s) = occ_d(s);
        }
        const double* p_ptr = p2d.data();
        for (int a = 0; a < ns; ++a) {
            for (int b = a + 1; b < ns; ++b) {
                const auto& ut = u_trans[static_cast<size_t>(a * ns + b)];
                if (!ut.src.empty()) {
                    double vu = 0.0;
                    for (size_t k = 0; k < ut.src.size(); ++k) {
                        vu += ut.sgn[k] * p2d.row(ut.dst[k]).dot(p2d.row(ut.src[k]));
                    }
                    g_up(a, b) = g_up(b, a) = vu;
                }
                const auto& dt = d_trans[static_cast<size_t>(a * ns + b)];
                if (!dt.src.empty()) {
                    double vd = 0.0;
                    for (size_t l = 0; l < dt.src.size(); ++l) {
                        vd += dt.sgn[l] * p2d.col(dt.dst[l]).dot(p2d.col(dt.src[l]));
                    }
                    g_dn(a, b) = g_dn(b, a) = vd;
                }
            }
        }

        // Cached exact 4-point expectation <(c_{a,up}^dag c_{c,up})(c_{b,dn}^dag c_{d,dn})>
        std::unordered_map<uint32_t, double> four_pt_cache;
        four_pt_cache.reserve(2048);
        auto eval_ud_4pt = [&](int a, int c, int b, int d) -> double {
            const uint32_t key = static_cast<uint32_t>(((a * 32 + c) * 32 + b) * 32 + d);
            auto it = four_pt_cache.find(key);
            if (it != four_pt_cache.end()) return it->second;
            const uint32_t rev = static_cast<uint32_t>(((c * 32 + a) * 32 + d) * 32 + b);
            auto itr = four_pt_cache.find(rev);
            if (itr != four_pt_cache.end()) {
                four_pt_cache[key] = itr->second;
                return itr->second;
            }
            const auto& ut = u_trans[static_cast<size_t>(a * ns + c)];
            const auto& dt = d_trans[static_cast<size_t>(b * ns + d)];
            if (ut.src.empty() || dt.src.empty()) {
                four_pt_cache[key] = 0.0;
                return 0.0;
            }
            double acc = 0.0;
            const size_t ku = ut.src.size(), kd = dt.src.size();
            for (size_t k = 0; k < ku; ++k) {
                const double* pd_row = p_ptr + static_cast<size_t>(ut.dst[k]) * static_cast<size_t>(dd);
                const double* ps_row = p_ptr + static_cast<size_t>(ut.src[k]) * static_cast<size_t>(dd);
                double rsum = 0.0;
                for (size_t l = 0; l < kd; ++l) {
                    rsum += dt.sgn[l] * pd_row[dt.dst[l]] * ps_row[dt.src[l]];
                }
                acc += ut.sgn[k] * rsum;
            }
            four_pt_cache[key] = acc;
            return acc;
        };

        auto singlet_pair_corr = [&](int a, int b, int c, int d) -> std::pair<double, double> {
            const double raw = 0.5 * (
                eval_ud_4pt(a, c, b, d) + eval_ud_4pt(a, d, b, c)
                + eval_ud_4pt(b, c, a, d) + eval_ud_4pt(b, d, a, c)
            );
            const double wick = 0.5 * (
                g_up(a, c) * g_dn(b, d) + g_up(a, d) * g_dn(b, c)
                + g_up(b, c) * g_dn(a, d) + g_up(b, d) * g_dn(a, c)
            );
            return {raw, raw - wick};
        };

        // 2. Full N_sites x N_sites spin correlation matrix <S_a . S_b>
        Eigen::MatrixXd uu = bu.transpose() * wu.asDiagonal() * bu;
        Eigen::MatrixXd ddm = bd.transpose() * wd.asDiagonal() * bd;
        Eigen::MatrixXd ud = bu.transpose() * psq * bd;
        obs.spin_corr_matrix = 0.25 * (uu + ddm - ud - ud.transpose());
        for (int s = 0; s < ns; ++s) {
            obs.spin_corr_matrix(s, s) = 0.75 * (obs.site_density(s) - 2.0 * obs.site_double_occupancy(s));
        }
        for (int a = 0; a < ns; ++a) {
            for (int b = a + 1; b < ns; ++b) {
                const double xy = -eval_ud_4pt(a, b, b, a);
                obs.spin_corr_matrix(a, b) += xy;
                obs.spin_corr_matrix(b, a) += xy;
            }
        }

        // 3. Non-local on-site s-wave connected pair sum
        double sw_sum = 0.0;
        for (int a = 0; a < ns; ++a) {
            for (int b = a + 1; b < ns; ++b) {
                sw_sum += 2.0 * (eval_ud_4pt(a, b, a, b) - g_up(a, b) * g_dn(a, b));
            }
        }
        obs.pair_onsite_swave_nonlocal_sum = sw_sum / static_cast<double>(ns);

        // 4. Interlayer vertical-rung singlet matrices
        const int n_vr = static_cast<int>(vertical_rungs_.size());
        obs.pair_interlayer_rung_matrix_conn = Eigen::MatrixXd::Zero(n_vr, n_vr);
        obs.pair_interlayer_rung_matrix_raw = Eigen::MatrixXd::Zero(n_vr, n_vr);
        for (int i = 0; i < n_vr; ++i) {
            const int sa = vertical_rungs_[static_cast<size_t>(i)].a;
            const int sb = vertical_rungs_[static_cast<size_t>(i)].b;
            for (int j = i; j < n_vr; ++j) {
                const int sc = vertical_rungs_[static_cast<size_t>(j)].a;
                const int sd = vertical_rungs_[static_cast<size_t>(j)].b;
                const auto [rv, cv] = singlet_pair_corr(sa, sb, sc, sd);
                obs.pair_interlayer_rung_matrix_raw(i, j) = obs.pair_interlayer_rung_matrix_raw(j, i) = rv;
                obs.pair_interlayer_rung_matrix_conn(i, j) = obs.pair_interlayer_rung_matrix_conn(j, i) = cv;
            }
        }

        // 5. Bilayer bonding/antibonding band-pair diagnostics (when n_layers == 2)
        compute_bilayer_band_pairing_(eval_ud_4pt, g_up, g_dn, obs);

        // 6. Intralayer bond-singlet connected matrix
        const int n_ib = static_cast<int>(intralayer_nn_bonds_.size());
        obs.pair_intralayer_bond_matrix_conn = Eigen::MatrixXd::Zero(n_ib, n_ib);
        for (int i = 0; i < n_ib; ++i) {
            const int sa = intralayer_nn_bonds_[static_cast<size_t>(i)].a;
            const int sb = intralayer_nn_bonds_[static_cast<size_t>(i)].b;
            for (int j = i; j < n_ib; ++j) {
                const int sc = intralayer_nn_bonds_[static_cast<size_t>(j)].a;
                const int sd = intralayer_nn_bonds_[static_cast<size_t>(j)].b;
                const auto [_, cv] = singlet_pair_corr(sa, sb, sc, sd);
                obs.pair_intralayer_bond_matrix_conn(i, j) = obs.pair_intralayer_bond_matrix_conn(j, i) = cv;
            }
        }

        // 7. Exact half-cut von Neumann entanglement entropy across s < N_sites / 2
        const int la = ns / 2;
        if (la > 0 && la < ns) {
            const int lb = ns - la;
            const uint32_t mask_a = (uint32_t{1} << la) - 1U;
            std::map<std::pair<int, int>, std::unordered_map<uint32_t, int>> l_maps, r_maps;
            std::map<std::pair<int, int>, std::vector<std::tuple<int, int, double>>> ents_map;
            for (int iu = 0; iu < du; ++iu) {
                const uint32_t mu = ops0.st_u[static_cast<size_t>(iu)];
                const uint32_t ua = mu & mask_a, ub = mu >> la;
                const int nua = std::popcount(ua), nub = n_up_ - nua;
                for (int id = 0; id < dd; ++id) {
                    const double amp = p2d(iu, id);
                    if (std::abs(amp) <= 1e-16) continue;
                    const uint32_t md = ops0.st_d[static_cast<size_t>(id)];
                    const uint32_t da = md & mask_a, db = md >> la;
                    const int nda = std::popcount(da);
                    const double sgn = ((nda * nub) & 1) ? -1.0 : 1.0;
                    const std::pair<int, int> key = {nua, nda};
                    const uint32_t ca = (ua << la) | da;
                    const uint32_t cb = (ub << lb) | db;
                    auto& lm = l_maps[key];
                    auto& rm = r_maps[key];
                    int ia = static_cast<int>(lm.size());
                    auto [it_a, ins_a] = lm.emplace(ca, ia);
                    if (!ins_a) ia = it_a->second;
                    int ib = static_cast<int>(rm.size());
                    auto [it_b, ins_b] = rm.emplace(cb, ib);
                    if (!ins_b) ib = it_b->second;
                    ents_map[key].emplace_back(ia, ib, sgn * amp);
                }
            }
            double s_vn = 0.0;
            for (const auto& [key, ents] : ents_map) {
                Eigen::MatrixXd mat = Eigen::MatrixXd::Zero(
                    static_cast<int>(l_maps[key].size()), static_cast<int>(r_maps[key].size())
                );
                for (const auto& [ia, ib, amp] : ents) mat(ia, ib) += amp;
                Eigen::JacobiSVD<Eigen::MatrixXd> svd(mat);
                for (int i = 0; i < svd.singularValues().size(); ++i) {
                    const double p = svd.singularValues()(i) * svd.singularValues()(i);
                    if (p > 1e-15) s_vn -= p * std::log(p);
                }
            }
            obs.half_cut_entropy = s_vn;
        }
    }

    template <typename Eval4PtFn>
    void compute_bilayer_band_pairing_(
        Eval4PtFn&& eval_ud_4pt,
        const Eigen::MatrixXd& g_up,
        const Eigen::MatrixXd& g_dn,
        MultilayerHubbardObservablesCpp& obs
    ) const {
        if (n_layers_ != 2) return;
        if (n_plane_sites_ < 2) {
            obs.pair_band_BB_nonlocal_sum = 0.0;
            obs.pair_band_AA_nonlocal_sum = 0.0;
            obs.pair_band_BA_interband_nonlocal_sum = 0.0;
            obs.pair_spm_band_contrast_nonlocal_sum = 0.0;
            return;
        }
        std::vector<std::array<int, 2>> cols;
        cols.reserve(static_cast<size_t>(n_plane_sites_));
        for (int x = 0; x < lx_; ++x) {
            for (int y = 0; y < ly_; ++y) {
                cols.push_back({site_index(x, y, 0), site_index(x, y, 1)});
            }
        }
        auto c_conn = [&](int a, int b, int c, int d) -> double {
            return eval_ud_4pt(a, c, b, d) - g_up(a, c) * g_dn(b, d);
        };
        const double sB[2] = {1.0, 1.0};
        const double sA[2] = {1.0, -1.0};
        double sum_bb = 0.0, sum_aa = 0.0, sum_ba = 0.0;
        const int nc = static_cast<int>(cols.size());
        for (int i = 0; i < nc; ++i) {
            const auto& sp = cols[static_cast<size_t>(i)];
            for (int j = 0; j < nc; ++j) {
                if (i == j) continue;
                const auto& tp = cols[static_cast<size_t>(j)];
                for (int mode_b = 0; mode_b < 3; ++mode_b) {
                    const double* sl = (mode_b == 1) ? sA : sB;
                    const double* sr = (mode_b == 0) ? sB : sA;
                    double acc = 0.0;
                    for (int l1 = 0; l1 < 2; ++l1)
                        for (int l2 = 0; l2 < 2; ++l2)
                            for (int m1 = 0; m1 < 2; ++m1)
                                for (int m2 = 0; m2 < 2; ++m2)
                                    acc += 0.25 * sl[l1] * sl[l2] * sr[m1] * sr[m2] * c_conn(sp[l1], sp[l2], tp[m1], tp[m2]);
                    if (mode_b == 0) sum_bb += acc;
                    else if (mode_b == 1) sum_aa += acc;
                    else sum_ba += acc;
                }
            }
        }
        const double norm = static_cast<double>(nc);
        obs.pair_band_BB_nonlocal_sum = sum_bb / norm;
        obs.pair_band_AA_nonlocal_sum = sum_aa / norm;
        obs.pair_band_BA_interband_nonlocal_sum = sum_ba / norm;
        obs.pair_spm_band_contrast_nonlocal_sum =
            obs.pair_band_BB_nonlocal_sum + obs.pair_band_AA_nonlocal_sum - 2.0 * obs.pair_band_BA_interband_nonlocal_sum;
    }

    void build_pauli_hamiltonian_(double lam, BitPackedPauliSumCpp& out_tab, double& out_c0) const {
        std::map<PauliWordKey, double> acc;
        double c0 = 0.0;
        auto add_mono = [&](const std::vector<std::pair<int, bool>>& ops, double coeff) {
            if (std::abs(coeff) <= 1e-15) return;
            auto [sh, sub] = fermion_monomial_hermitian_bitpacked_cpp(P_, ops, std::complex<double>(coeff, 0.0));
            c0 += sh;
            for (int r = 0; r < sub.num_terms; ++r) {
                PauliWordKey k{sub.x_words[static_cast<size_t>(r)], sub.z_words[static_cast<size_t>(r)]};
                acc[k] += sub.signed_weight(r);
            }
        };
        auto add_z_pair = [&](double coeff, int qa, int qb) {
            if (std::abs(coeff) <= 1e-15) return;
            PauliWordKey k{};
            k.second[qa >> 6] |= (uint64_t{1} << (qa & 63));
            if (qb >= 0) k.second[qb >> 6] |= (uint64_t{1} << (qb & 63));
            acc[k] += coeff;
        };

        // 1. Hopping terms
        auto add_hop = [&](int sa, int sb, double amp) {
            if (std::abs(amp) <= 1e-15) return;
            for (int spin = 0; spin < 2; ++spin) {
                add_mono({{mode_index(sa, spin), true}, {mode_index(sb, spin), false}}, -2.0 * amp);
            }
        };
        for (const auto& b : intralayer_nn_bonds_) add_hop(b.a, b.b, t_);
        for (const auto& [a, b, _] : intralayer_nnn_bonds_) add_hop(a, b, t_prime_);
        for (const auto& vr : vertical_rungs_) add_hop(vr.a, vr.b, t_perp_);

        // 2. On-site U, layer potentials, Zeeman hz
        for (int s = 0; s < n_sites_; ++s) {
            const int qu = mode_index(s, 0), qd = mode_index(s, 1);
            const auto [_, __, ell] = site_coords(s);
            const double eps_l = layer_potentials_[static_cast<size_t>(ell)];
            if (std::abs(U_) > 1e-15) {
                c0 += 0.25 * U_;
                add_z_pair(-0.25 * U_, qu, -1);
                add_z_pair(-0.25 * U_, qd, -1);
                add_z_pair(+0.25 * U_, qu, qd);
            }
            if (std::abs(eps_l) > 1e-15) {
                c0 += eps_l;
                add_z_pair(-0.5 * eps_l, qu, -1);
                add_z_pair(-0.5 * eps_l, qd, -1);
            }
            if (std::abs(hz_) > 1e-15) {
                add_z_pair(+0.25 * hz_, qu, -1);
                add_z_pair(-0.25 * hz_, qd, -1);
            }
        }

        // 3. Density interactions V_perp, V_intra
        auto add_nn = [&](int sa, int sb, double vamp) {
            if (std::abs(vamp) <= 1e-15) return;
            const int qau = mode_index(sa, 0), qad = mode_index(sa, 1);
            const int qbu = mode_index(sb, 0), qbd = mode_index(sb, 1);
            c0 += vamp;
            for (int q : {qau, qad, qbu, qbd}) add_z_pair(-0.5 * vamp, q, -1);
            for (int qa : {qau, qad})
                for (int qb : {qbu, qbd})
                    add_z_pair(+0.25 * vamp, qa, qb);
        };
        if (std::abs(V_perp_) > 1e-15) {
            for (const auto& vr : vertical_rungs_) add_nn(vr.a, vr.b, V_perp_);
        }
        if (std::abs(V_intra_) > 1e-15) {
            for (const auto& b : intralayer_nn_bonds_) add_nn(b.a, b.b, V_intra_);
        }

        // 4. Interlayer Heisenberg spin exchange J_perp S_a . S_b
        if (std::abs(J_perp_) > 1e-15) {
            const double w_zz = J_perp_ / 16.0;
            for (const auto& vr : vertical_rungs_) {
                const int qau = mode_index(vr.a, 0), qad = mode_index(vr.a, 1);
                const int qbu = mode_index(vr.b, 0), qbd = mode_index(vr.b, 1);
                add_z_pair(+w_zz, qau, qbu);
                add_z_pair(-w_zz, qau, qbd);
                add_z_pair(-w_zz, qad, qbu);
                add_z_pair(+w_zz, qad, qbd);
                add_mono({{qau, true}, {qad, false}, {qbd, true}, {qbu, false}}, J_perp_);
            }
        }

        // 5. Canonical (N_up, N_down) quadratic penalty
        if (lam > 1e-15) {
            for (int spin = 0; spin < 2; ++spin) {
                const int nt = (spin == 0) ? n_up_ : n_down_;
                std::vector<int> qs;
                qs.reserve(static_cast<size_t>(n_sites_));
                for (int s = 0; s < n_sites_; ++s) qs.push_back(mode_index(s, spin));
                const double alpha = 0.5 * static_cast<double>(n_sites_) - static_cast<double>(nt);
                c0 += lam * (alpha * alpha + 0.25 * static_cast<double>(n_sites_));
                if (std::abs(alpha) > 1e-15) {
                    for (int q : qs) add_z_pair(-lam * alpha, q, -1);
                }
                for (size_t a = 0; a < qs.size(); ++a)
                    for (size_t b = a + 1; b < qs.size(); ++b)
                        add_z_pair(0.5 * lam, qs[a], qs[b]);
            }
        }

        out_tab = BitPackedPauliSumCpp(P_);
        for (const auto& [k, v] : acc) {
            if (std::abs(v) <= 1e-15) continue;
            out_tab.x_words.push_back(k.first);
            out_tab.z_words.push_back(k.second);
            out_tab.signs.push_back(v < 0.0 ? 1 : 0);
            out_tab.weights.push_back(std::abs(v));
            ++out_tab.num_terms;
        }
        out_c0 = c0;
    }

    std::vector<std::vector<int>> build_seed_states_(int chi_max, uint64_t seed) const {
        const int k_states = std::min(std::max(4, chi_max), 8);
        std::vector<int> up_order, dn_order;
        for (int s = 0; s < n_sites_; ++s) {
            const auto [x, y, ell] = site_coords(s);
            if (((x + y + ell) & 1) == 0) up_order.push_back(s);
            else dn_order.push_back(s);
        }
        std::vector<int> up_full = up_order;
        up_full.insert(up_full.end(), dn_order.begin(), dn_order.end());
        std::vector<int> dn_full = dn_order;
        dn_full.insert(dn_full.end(), up_order.begin(), up_order.end());

        auto bits_from_sites = [&](const std::vector<int>& us, const std::vector<int>& ds) {
            std::vector<int> bits(static_cast<size_t>(P_), 0);
            for (int i = 0; i < n_up_ && i < static_cast<int>(us.size()); ++i)
                bits[static_cast<size_t>(mode_index(us[static_cast<size_t>(i)], 0))] = 1;
            for (int i = 0; i < n_down_ && i < static_cast<int>(ds.size()); ++i)
                bits[static_cast<size_t>(mode_index(ds[static_cast<size_t>(i)], 1))] = 1;
            return bits;
        };

        auto append_remaining = [&](std::vector<int> base) {
            for (int s = 0; s < n_sites_; ++s) {
                if (std::find(base.begin(), base.end(), s) == base.end()) base.push_back(s);
            }
            return base;
        };
        std::vector<int> col_ua, col_da, col_ub, col_db;
        for (int col = 0; col < n_plane_sites_; ++col) {
            col_ua.push_back(col * n_layers_ + (col % n_layers_));
            col_da.push_back(col * n_layers_ + ((col + 1) % n_layers_));
            col_ub.push_back(col * n_layers_ + ((col + 1) % n_layers_));
            col_db.push_back(col * n_layers_ + (col % n_layers_));
        }

        std::vector<std::vector<int>> seeds = {
            bits_from_sites(up_full, dn_full),
            bits_from_sites(dn_full, up_full),
            bits_from_sites(append_remaining(col_ua), append_remaining(col_da)),
            bits_from_sites(append_remaining(col_ub), append_remaining(col_db)),
        };

        std::mt19937_64 rng(seed + 131ULL);
        std::vector<int> all_s(static_cast<size_t>(n_sites_));
        std::iota(all_s.begin(), all_s.end(), 0);
        while (static_cast<int>(seeds.size()) < k_states) {
            auto u_shuf = all_s;
            auto d_shuf = all_s;
            std::shuffle(u_shuf.begin(), u_shuf.end(), rng);
            std::shuffle(d_shuf.begin(), d_shuf.end(), rng);
            seeds.push_back(bits_from_sites(u_shuf, d_shuf));
        }
        seeds.resize(static_cast<size_t>(k_states));
        return seeds;
    }

    void build_multi_slater_tensors_(
        const std::vector<std::vector<int>>& basis_states,
        int chi_max,
        uint64_t seed,
        std::vector<SiteTensor>& tensors
    ) const {
        using cd = std::complex<double>;
        const int k = static_cast<int>(basis_states.size());
        std::mt19937_64 rng(seed + 509ULL);
        std::normal_distribution<double> nd(0.0, 1.0);

        std::vector<cd> amps(static_cast<size_t>(k));
        double norm_sq = 0.0;
        for (int m = 0; m < k; ++m) {
            amps[static_cast<size_t>(m)] = (m == 0) ? cd(1.5, 0.0) : cd(nd(rng), 0.3 * nd(rng));
            norm_sq += std::norm(amps[static_cast<size_t>(m)]);
        }
        const double inv_n = 1.0 / std::sqrt(std::max(1e-30, norm_sq));
        for (auto& a : amps) a *= inv_n;

        std::vector<std::vector<int>> cum_par(static_cast<size_t>(k), std::vector<int>(static_cast<size_t>(P_), 0));
        for (int m = 0; m < k; ++m) {
            int p_acc = 0;
            for (int q = 0; q < P_; ++q) {
                p_acc ^= (basis_states[static_cast<size_t>(m)][static_cast<size_t>(q)] & 1);
                cum_par[static_cast<size_t>(m)][static_cast<size_t>(q)] = p_acc;
            }
        }

        tensors.resize(static_cast<size_t>(P_));
        for (int q = 0; q < P_; ++q) {
            const int dl = (q == 0) ? 1 : k;
            const int dr = (q == P_ - 1) ? 1 : k;
            tensors[static_cast<size_t>(q)][0] = Eigen::MatrixXcd::Zero(dl, dr);
            tensors[static_cast<size_t>(q)][1] = Eigen::MatrixXcd::Zero(dl, dr);
            for (int m = 0; m < k; ++m) {
                const int occ_b = basis_states[static_cast<size_t>(m)][static_cast<size_t>(q)] & 1;
                const int rl = (q == 0) ? 0 : m;
                const int rr = (q == P_ - 1) ? 0 : m;
                tensors[static_cast<size_t>(q)][occ_b](rl, rr) += (q == 0) ? amps[static_cast<size_t>(m)] : cd(1.0, 0.0);
                if (dl > 1 && dr > 1) {
                    const int tp = cum_par[static_cast<size_t>(m)][static_cast<size_t>(q)];
                    std::vector<int> partners;
                    for (int kp = 0; kp < dr; ++kp) {
                        if (kp != rr && cum_par[static_cast<size_t>(kp)][static_cast<size_t>(q)] == tp) {
                            partners.push_back(kp);
                        }
                    }
                    if (!partners.empty()) {
                        const int kp_sel = partners[static_cast<size_t>(m) % partners.size()];
                        tensors[static_cast<size_t>(q)][occ_b](rl, kp_sel) += 0.025 * cd(nd(rng), 0.5 * nd(rng));
                    }
                }
            }
        }

        // Left-to-right thin SVD compression to chi_max
        for (int q = 0; q < P_ - 1; ++q) {
            const int dl = static_cast<int>(tensors[static_cast<size_t>(q)][0].rows());
            const int dr = static_cast<int>(tensors[static_cast<size_t>(q)][0].cols());
            Eigen::MatrixXcd mat(2 * dl, dr);
            mat.topRows(dl) = tensors[static_cast<size_t>(q)][0];
            mat.bottomRows(dl) = tensors[static_cast<size_t>(q)][1];
            Eigen::JacobiSVD<Eigen::MatrixXcd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const int rk = std::max(1, std::min(chi_max, static_cast<int>(svd.singularValues().size())));
            Eigen::MatrixXcd uk = svd.matrixU().leftCols(rk);
            tensors[static_cast<size_t>(q)][0] = uk.topRows(dl);
            tensors[static_cast<size_t>(q)][1] = uk.bottomRows(dl);
            Eigen::MatrixXcd sv_vh = svd.singularValues().head(rk).asDiagonal() * svd.matrixV().adjoint().topRows(rk);
            tensors[static_cast<size_t>(q + 1)][0] = sv_vh * tensors[static_cast<size_t>(q + 1)][0];
            tensors[static_cast<size_t>(q + 1)][1] = sv_vh * tensors[static_cast<size_t>(q + 1)][1];
        }
    }

    static void apply_2q_pauli_block_(const TwoSiteBlock& in, int pc, TwoSiteBlock& out) {
        using cd = std::complex<double>;
        const int p0 = (pc >> 2) & 3, p1 = pc & 3;
        TwoSiteBlock mid;
        if (p1 == 0) mid = in;
        else if (p1 == 1) { mid[0] = in[1]; mid[1] = in[0]; mid[2] = in[3]; mid[3] = in[2]; }
        else if (p1 == 2) { mid[0] = in[0]; mid[1] = -in[1]; mid[2] = in[2]; mid[3] = -in[3]; }
        else { mid[0] = cd(0, -1) * in[1]; mid[1] = cd(0, 1) * in[0]; mid[2] = cd(0, -1) * in[3]; mid[3] = cd(0, 1) * in[2]; }

        if (p0 == 0) out = std::move(mid);
        else if (p0 == 1) { out[0] = std::move(mid[2]); out[1] = std::move(mid[3]); out[2] = std::move(mid[0]); out[3] = std::move(mid[1]); }
        else if (p0 == 2) { out[0] = std::move(mid[0]); out[1] = std::move(mid[1]); out[2] = -mid[2]; out[3] = -mid[3]; }
        else { out[0] = cd(0, -1) * mid[2]; out[1] = cd(0, -1) * mid[3]; out[2] = cd(0, 1) * mid[0]; out[3] = cd(0, 1) * mid[1]; }
    }

    static local_shared_ptr<PooledComplexMatrixSlab> contract_left_step_(
        const BitPackedPauliSumCpp& tab,
        const local_shared_ptr<PooledComplexMatrixSlab>& l_prev,
        const SiteTensor& a_ten,
        int q
    ) {
        return camps_parallel::contract_left_step(tab, l_prev, a_ten, q);
    }

    static local_shared_ptr<PooledComplexMatrixSlab> contract_right_step_(
        const BitPackedPauliSumCpp& tab,
        const local_shared_ptr<PooledComplexMatrixSlab>& r_next,
        const SiteTensor& b_ten,
        int q
    ) {
        return camps_parallel::contract_right_step(tab, r_next, b_ten, q);
    }

    static Eigen::VectorXd measure_table_mps_(
        int /*P*/,
        BitPackedPauliSumCpp obs,
        const std::vector<CliffordGateOp>& clifford_gates,
        const std::vector<SiteTensor>& tensors
    ) {
        if (obs.num_terms == 0) return Eigen::VectorXd();
        if (!clifford_gates.empty()) obs.conjugate_gates_in_place(clifford_gates, true);
        return camps_parallel::eval_pauli_expectations(obs, tensors);
    }

    void finalize_variance_(
        const BitPackedPauliSumCpp& h_phys,
        double c_phys,
        MultilayerIncumbentState& inc
    ) const {
        auto [c0_sq, h_off_sq] = build_bitpacked_pauli_squared(h_phys);
        const double h_off_exp = inc.obs.energy - c_phys;
        const double h2_off_exp =
            (h_off_sq.num_terms > 0) ? measure_table_mps_(P_, h_off_sq, inc.clifford_gates, inc.tensors).sum() : 0.0;
        inc.obs.energy_variance = std::max(0.0, c0_sq + h2_off_exp - h_off_exp * h_off_exp);
    }

    void evaluate_camps_observables_(
        const std::vector<CliffordGateOp>& clifford_gates,
        const std::vector<SiteTensor>& tensors,
        MultilayerHubbardObservablesCpp& obs
    ) const {
        using cd = std::complex<double>;
        const int ns = n_sites_;

        // Deduplicated elementary Pauli word pool for single-pass MPS evaluation
        std::map<PauliWordKey, int> word_to_idx;
        BitPackedPauliSumCpp pool(P_);

        auto register_word = [&](const PauliWordKey& wk) -> int {
            auto it = word_to_idx.find(wk);
            if (it != word_to_idx.end()) return it->second;
            const int idx = pool.num_terms;
            word_to_idx.emplace(wk, idx);
            pool.x_words.push_back(wk.first);
            pool.z_words.push_back(wk.second);
            pool.signs.push_back(0);
            pool.weights.push_back(1.0);
            ++pool.num_terms;
            return idx;
        };

        auto register_z_list = [&](const std::vector<int>& z_qs) -> int {
            PauliWordKey wk{};
            for (int q : z_qs) wk.second[q >> 6] |= (uint64_t{1} << (q & 63));
            return register_word(wk);
        };

        struct DecompSpec {
            double c0 = 0.0;
            std::vector<std::pair<int, double>> terms;
        };

        auto register_monomial = [&](const std::vector<std::pair<int, bool>>& ops) -> DecompSpec {
            DecompSpec sp;
            auto [sh, sub] = fermion_monomial_hermitian_bitpacked_cpp(P_, ops, cd(1.0, 0.0));
            sp.c0 = sh;
            std::map<int, double> acc;
            for (int r = 0; r < sub.num_terms; ++r) {
                const double w = sub.signed_weight(r);
                if (std::abs(w) <= 1e-15) continue;
                PauliWordKey wk{sub.x_words[static_cast<size_t>(r)], sub.z_words[static_cast<size_t>(r)]};
                acc[register_word(wk)] += w;
            }
            for (const auto& [idx, w] : acc) {
                if (std::abs(w) > 1e-15) sp.terms.emplace_back(idx, w);
            }
            return sp;
        };

        // 1. Z_q, Z_u Z_d, and global parity
        std::vector<int> z1_idx(static_cast<size_t>(P_));
        for (int q = 0; q < P_; ++q) z1_idx[static_cast<size_t>(q)] = register_z_list({q});
        std::vector<int> docc_idx(static_cast<size_t>(ns));
        for (int s = 0; s < ns; ++s) docc_idx[static_cast<size_t>(s)] = register_z_list({mode_index(s, 0), mode_index(s, 1)});
        std::vector<int> all_qs(static_cast<size_t>(P_));
        std::iota(all_qs.begin(), all_qs.end(), 0);
        const int parity_idx = register_z_list(all_qs);

        // 2. 1-RDMs G_up(a, b), G_dn(a, b) for a < b
        std::map<std::pair<int, int>, DecompSpec> g_up_sp, g_dn_sp;
        for (int a = 0; a < ns; ++a) {
            for (int b = a + 1; b < ns; ++b) {
                g_up_sp[{a, b}] = register_monomial({{mode_index(a, 0), true}, {mode_index(b, 0), false}});
                g_dn_sp[{a, b}] = register_monomial({{mode_index(a, 1), true}, {mode_index(b, 1), false}});
            }
        }

        // 3. Spin correlation off-diagonals
        std::map<std::pair<int, int>, std::array<std::pair<double, int>, 4>> spin_zz_sp;
        std::map<std::pair<int, int>, DecompSpec> spin_xy_sp;
        for (int a = 0; a < ns; ++a) {
            for (int b = a + 1; b < ns; ++b) {
                std::array<std::pair<double, int>, 4> zz_arr;
                int k = 0;
                for (int sa = 0; sa < 2; ++sa) {
                    const double sga = (sa == 0) ? -1.0 : 1.0;
                    for (int sb = 0; sb < 2; ++sb) {
                        const double sgb = (sb == 0) ? -1.0 : 1.0;
                        zz_arr[static_cast<size_t>(k++)] = {
                            0.0625 * sga * sgb,
                            register_z_list({mode_index(a, sa), mode_index(b, sb)})
                        };
                    }
                }
                spin_zz_sp[{a, b}] = zz_arr;
                spin_xy_sp[{a, b}] = register_monomial({
                    {mode_index(a, 0), true}, {mode_index(a, 1), false},
                    {mode_index(b, 1), true}, {mode_index(b, 0), false}
                });
            }
        }

        // 4. Cached 4-fermion specs
        std::unordered_map<uint32_t, DecompSpec> four_pt_sp;
        four_pt_sp.reserve(2048);
        auto get_4pt_sp = [&](int a, int c, int b, int d) -> const DecompSpec& {
            const uint32_t key = static_cast<uint32_t>(((a * 32 + c) * 32 + b) * 32 + d);
            auto it = four_pt_sp.find(key);
            if (it != four_pt_sp.end()) return it->second;
            const uint32_t rev = static_cast<uint32_t>(((c * 32 + a) * 32 + d) * 32 + b);
            auto itr = four_pt_sp.find(rev);
            if (itr != four_pt_sp.end()) {
                return four_pt_sp.emplace(key, itr->second).first->second;
            }
            DecompSpec sp = register_monomial({
                {mode_index(a, 0), true}, {mode_index(c, 0), false},
                {mode_index(b, 1), true}, {mode_index(d, 1), false}
            });
            return four_pt_sp.emplace(key, std::move(sp)).first->second;
        };

        for (int a = 0; a < ns; ++a)
            for (int b = a + 1; b < ns; ++b)
                (void)get_4pt_sp(a, b, a, b);

        for (size_t i = 0; i < vertical_rungs_.size(); ++i) {
            const int sa = vertical_rungs_[i].a, sb = vertical_rungs_[i].b;
            for (size_t j = i; j < vertical_rungs_.size(); ++j) {
                const int sc = vertical_rungs_[j].a, sd = vertical_rungs_[j].b;
                (void)get_4pt_sp(sa, sc, sb, sd);
                (void)get_4pt_sp(sa, sd, sb, sc);
                (void)get_4pt_sp(sb, sc, sa, sd);
                (void)get_4pt_sp(sb, sd, sa, sc);
            }
        }
        if (n_layers_ == 2) {
            for (int x1 = 0; x1 < lx_; ++x1) {
                for (int y1 = 0; y1 < ly_; ++y1) {
                    const int s0 = site_index(x1, y1, 0), s1 = site_index(x1, y1, 1);
                    const int sp_arr[2] = {s0, s1};
                    for (int x2 = 0; x2 < lx_; ++x2) {
                        for (int y2 = 0; y2 < ly_; ++y2) {
                            if (x1 == x2 && y1 == y2) continue;
                            const int t0 = site_index(x2, y2, 0), t1 = site_index(x2, y2, 1);
                            const int tp_arr[2] = {t0, t1};
                            for (int l1 = 0; l1 < 2; ++l1)
                                for (int l2 = 0; l2 < 2; ++l2)
                                    for (int m1 = 0; m1 < 2; ++m1)
                                        for (int m2 = 0; m2 < 2; ++m2)
                                            (void)get_4pt_sp(sp_arr[l1], tp_arr[m1], sp_arr[l2], tp_arr[m2]);
                        }
                    }
                }
            }
        }
        for (size_t i = 0; i < intralayer_nn_bonds_.size(); ++i) {
            const int sa = intralayer_nn_bonds_[i].a, sb = intralayer_nn_bonds_[i].b;
            for (size_t j = i; j < intralayer_nn_bonds_.size(); ++j) {
                const int sc = intralayer_nn_bonds_[j].a, sd = intralayer_nn_bonds_[j].b;
                (void)get_4pt_sp(sa, sc, sb, sd);
                (void)get_4pt_sp(sa, sd, sb, sc);
                (void)get_4pt_sp(sb, sc, sa, sd);
                (void)get_4pt_sp(sb, sd, sa, sc);
            }
        }

        // Single batched Pauli contraction pass!
        const Eigen::VectorXd vals = measure_table_mps_(P_, pool, clifford_gates, tensors);
        auto eval_sp = [&](const DecompSpec& sp) -> double {
            double acc = sp.c0;
            for (const auto& [idx, w] : sp.terms) acc += w * vals(idx);
            return acc;
        };

        Eigen::VectorXd occ_u(ns), occ_d(ns);
        obs.site_double_occupancy.resize(ns);
        for (int s = 0; s < ns; ++s) {
            const double zu = vals(z1_idx[static_cast<size_t>(mode_index(s, 0))]);
            const double zd = vals(z1_idx[static_cast<size_t>(mode_index(s, 1))]);
            occ_u(s) = 0.5 * (1.0 - zu);
            occ_d(s) = 0.5 * (1.0 - zd);
            obs.site_double_occupancy(s) = 0.25 * (1.0 - zu - zd + vals(docc_idx[static_cast<size_t>(s)]));
        }
        obs.site_density = occ_u + occ_d;
        obs.site_sz = 0.5 * (occ_u - occ_d);
        obs.measured_n_up = occ_u.sum();
        obs.measured_n_down = occ_d.sum();
        obs.measured_n_elec = obs.site_density.sum();
        obs.fermion_parity_expectation = vals(parity_idx);

        Eigen::MatrixXd g_up = Eigen::MatrixXd::Zero(ns, ns);
        Eigen::MatrixXd g_dn = Eigen::MatrixXd::Zero(ns, ns);
        for (int s = 0; s < ns; ++s) {
            g_up(s, s) = occ_u(s);
            g_dn(s, s) = occ_d(s);
        }
        for (const auto& [ab, sp_u] : g_up_sp) {
            const double v = eval_sp(sp_u);
            g_up(ab.first, ab.second) = g_up(ab.second, ab.first) = v;
        }
        for (const auto& [ab, sp_d] : g_dn_sp) {
            const double v = eval_sp(sp_d);
            g_dn(ab.first, ab.second) = g_dn(ab.second, ab.first) = v;
        }

        obs.spin_corr_matrix = Eigen::MatrixXd::Zero(ns, ns);
        for (int s = 0; s < ns; ++s) {
            obs.spin_corr_matrix(s, s) = 0.75 * (obs.site_density(s) - 2.0 * obs.site_double_occupancy(s));
        }
        for (int a = 0; a < ns; ++a) {
            for (int b = a + 1; b < ns; ++b) {
                double vzz = 0.0;
                for (const auto& [wc, idx] : spin_zz_sp.at({a, b})) vzz += wc * vals(idx);
                const double vxy = eval_sp(spin_xy_sp.at({a, b}));
                obs.spin_corr_matrix(a, b) = obs.spin_corr_matrix(b, a) = vzz + vxy;
            }
        }

        auto eval_4pt_val = [&](int a, int c, int b, int d) -> double {
            return eval_sp(get_4pt_sp(a, c, b, d));
        };
        auto singlet_corr = [&](int a, int b, int c, int d) -> std::pair<double, double> {
            const double raw = 0.5 * (
                eval_4pt_val(a, c, b, d) + eval_4pt_val(a, d, b, c)
                + eval_4pt_val(b, c, a, d) + eval_4pt_val(b, d, a, c)
            );
            const double wick = 0.5 * (
                g_up(a, c) * g_dn(b, d) + g_up(a, d) * g_dn(b, c)
                + g_up(b, c) * g_dn(a, d) + g_up(b, d) * g_dn(a, c)
            );
            return {raw, raw - wick};
        };

        double sw_sum = 0.0;
        for (int a = 0; a < ns; ++a)
            for (int b = a + 1; b < ns; ++b)
                sw_sum += 2.0 * (eval_4pt_val(a, b, a, b) - g_up(a, b) * g_dn(a, b));
        obs.pair_onsite_swave_nonlocal_sum = sw_sum / static_cast<double>(ns);

        const int n_vr = static_cast<int>(vertical_rungs_.size());
        obs.pair_interlayer_rung_matrix_conn = Eigen::MatrixXd::Zero(n_vr, n_vr);
        obs.pair_interlayer_rung_matrix_raw = Eigen::MatrixXd::Zero(n_vr, n_vr);
        for (int i = 0; i < n_vr; ++i) {
            const int sa = vertical_rungs_[static_cast<size_t>(i)].a;
            const int sb = vertical_rungs_[static_cast<size_t>(i)].b;
            for (int j = i; j < n_vr; ++j) {
                const int sc = vertical_rungs_[static_cast<size_t>(j)].a;
                const int sd = vertical_rungs_[static_cast<size_t>(j)].b;
                const auto [rv, cv] = singlet_corr(sa, sb, sc, sd);
                obs.pair_interlayer_rung_matrix_raw(i, j) = obs.pair_interlayer_rung_matrix_raw(j, i) = rv;
                obs.pair_interlayer_rung_matrix_conn(i, j) = obs.pair_interlayer_rung_matrix_conn(j, i) = cv;
            }
        }

        compute_bilayer_band_pairing_(eval_4pt_val, g_up, g_dn, obs);

        const int n_ib = static_cast<int>(intralayer_nn_bonds_.size());
        obs.pair_intralayer_bond_matrix_conn = Eigen::MatrixXd::Zero(n_ib, n_ib);
        for (int i = 0; i < n_ib; ++i) {
            const int sa = intralayer_nn_bonds_[static_cast<size_t>(i)].a;
            const int sb = intralayer_nn_bonds_[static_cast<size_t>(i)].b;
            for (int j = i; j < n_ib; ++j) {
                const int sc = intralayer_nn_bonds_[static_cast<size_t>(j)].a;
                const int sd = intralayer_nn_bonds_[static_cast<size_t>(j)].b;
                const auto [_, cv] = singlet_corr(sa, sb, sc, sd);
                obs.pair_intralayer_bond_matrix_conn(i, j) = obs.pair_intralayer_bond_matrix_conn(j, i) = cv;
            }
        }
    }

    void run_single_trial_(
        const BitPackedPauliSumCpp& h_phys,
        double c_phys,
        const BitPackedPauliSumCpp& h_pen,
        double c_pen,
        double lam,
        int mode,
        int chi_max,
        int n_sweeps,
        uint64_t seed,
        int trial_idx,
        const MultilayerIncumbentState* warm_start,
        MultilayerIncumbentState* out_inc,
        bool compute_variance
    ) const {
        using cd = std::complex<double>;
        const bool allow_clifford = (mode == 1 || mode == 2);
        const auto& coset_list = (mode == 1) ? get_cl2_u1_number_cosets_cpp() : get_cl2_parity_even_fermion_cosets_cpp();

        BitPackedPauliSumCpp h_eff = h_pen;
        std::vector<CliffordGateOp> clifford_gates;
        std::vector<SiteTensor> tensors;

        if (warm_start != nullptr) {
            clifford_gates = warm_start->clifford_gates;
            tensors = warm_start->tensors;
            if (!clifford_gates.empty()) h_eff.conjugate_gates_in_place(clifford_gates, true);
        } else {
            auto seeds_b = build_seed_states_(chi_max, seed);
            const size_t rot = static_cast<size_t>(std::max(0, trial_idx)) % seeds_b.size();
            std::rotate(seeds_b.begin(), seeds_b.begin() + static_cast<std::ptrdiff_t>(rot), seeds_b.end());
            build_multi_slater_tensors_(seeds_b, chi_max, seed, tensors);
        }

        // Right-canonicalize from q = P - 1 down to 1
        for (int q = P_ - 1; q > 0; --q) {
            const int dl = static_cast<int>(tensors[static_cast<size_t>(q)][0].rows());
            const int dr = static_cast<int>(tensors[static_cast<size_t>(q)][0].cols());
            Eigen::MatrixXcd mat(dl, 2 * dr);
            mat.leftCols(dr) = tensors[static_cast<size_t>(q)][0];
            mat.rightCols(dr) = tensors[static_cast<size_t>(q)][1];
            Eigen::JacobiSVD<Eigen::MatrixXcd> svd(mat, Eigen::ComputeThinU | Eigen::ComputeThinV);
            const int rk = static_cast<int>(svd.singularValues().size());
            Eigen::MatrixXcd vh = svd.matrixV().adjoint().topRows(rk);
            tensors[static_cast<size_t>(q)][0] = vh.leftCols(dr);
            tensors[static_cast<size_t>(q)][1] = vh.rightCols(dr);
            Eigen::MatrixXcd us = svd.matrixU().leftCols(rk) * svd.singularValues().head(rk).asDiagonal();
            tensors[static_cast<size_t>(q - 1)][0] = tensors[static_cast<size_t>(q - 1)][0] * us;
            tensors[static_cast<size_t>(q - 1)][1] = tensors[static_cast<size_t>(q - 1)][1] * us;
        }
        const double n0 = std::sqrt(tensors[0][0].squaredNorm() + tensors[0][1].squaredNorm());
        tensors[0][0] /= n0;
        tensors[0][1] /= n0;

        std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> left_masks(static_cast<size_t>(P_ + 1));
        std::vector<std::array<uint64_t, BitPackedPauliSumCpp::kWords>> right_masks(static_cast<size_t>(P_ + 1));
        for (int k = 0; k <= P_; ++k) {
            left_masks[static_cast<size_t>(k)].fill(0ULL);
            right_masks[static_cast<size_t>(k)].fill(0ULL);
            for (int q = 0; q < k; ++q) left_masks[static_cast<size_t>(k)][q >> 6] |= (uint64_t{1} << (q & 63));
            for (int q = k; q < P_; ++q) right_masks[static_cast<size_t>(k)][q >> 6] |= (uint64_t{1} << (q & 63));
        }

        const int m_terms = h_eff.num_terms;
        std::vector<local_shared_ptr<PooledComplexMatrixSlab>> l_envs(static_cast<size_t>(P_ + 1));
        std::vector<local_shared_ptr<PooledComplexMatrixSlab>> r_envs(static_cast<size_t>(P_ + 1));
        l_envs[0].reset(new PooledComplexMatrixSlab(m_terms, 1, 1, true));
        r_envs[static_cast<size_t>(P_)].reset(new PooledComplexMatrixSlab(m_terms, 1, 1, true));
        for (int q = P_ - 1; q >= 1; --q) {
            r_envs[static_cast<size_t>(q)] =
                contract_right_step_(h_eff, r_envs[static_cast<size_t>(q + 1)], tensors[static_cast<size_t>(q)], q);
        }

        const int total_sweeps = std::max(1, n_sweeps);
        const int n_polish = (allow_clifford && total_sweeps >= 4) ? 2 : ((allow_clifford && total_sweeps >= 3) ? 1 : 0);
        Eigen::VectorXd bond_entropies = Eigen::VectorXd::Zero(P_ - 1);
        double cur_pen_off = 0.0, prev_pen_off = std::numeric_limits<double>::infinity();
        int disentangle_moves = 0;

        auto solve_bond = [&](int k, bool moving_right, bool allow_cl2) {
            const int dl = static_cast<int>(tensors[static_cast<size_t>(k)][0].rows());
            const int dr = static_cast<int>(tensors[static_cast<size_t>(k + 1)][0].cols());
            const int vec_dim = 4 * dl * dr, blk_sz = dl * dr;

            std::array<double, 16> pure_w{};
            bool has_pure = false;
            std::vector<std::pair<int, Eigen::MatrixXcd>> l_col, r_col;
            struct GenT { double w; const cd* lp; const cd* rp; };
            std::array<std::vector<GenT>, 16> gen_g;
            std::array<Eigen::MatrixXcd, 16> l_acc, r_acc;
            std::array<bool, 16> hl{}, hr{};

            const auto& lm = left_masks[static_cast<size_t>(k)];
            const auto& rm = right_masks[static_cast<size_t>(k + 2)];
            const auto& ls = *l_envs[static_cast<size_t>(k)];
            const auto& rs = *r_envs[static_cast<size_t>(k + 2)];

            for (int r = 0; r < m_terms; ++r) {
                const double sw = h_eff.signed_weight(r);
                if (sw == 0.0) continue;
                bool lid = true, rid = true;
                for (int w = 0; w < BitPackedPauliSumCpp::kWords; ++w) {
                    if ((h_eff.x_words[static_cast<size_t>(r)][w] | h_eff.z_words[static_cast<size_t>(r)][w]) & lm[w]) lid = false;
                    if ((h_eff.x_words[static_cast<size_t>(r)][w] | h_eff.z_words[static_cast<size_t>(r)][w]) & rm[w]) rid = false;
                }
                const int pc = (h_eff.pauli_at(r, k) << 2) | h_eff.pauli_at(r, k + 1);
                if (lid && rid) { pure_w[static_cast<size_t>(pc)] += sw; has_pure = true; }
                else if (lid) {
                    if (!hr[static_cast<size_t>(pc)]) { r_acc[static_cast<size_t>(pc)] = sw * rs.mat(r); hr[static_cast<size_t>(pc)] = true; }
                    else r_acc[static_cast<size_t>(pc)].noalias() += sw * rs.mat(r);
                } else if (rid) {
                    if (!hl[static_cast<size_t>(pc)]) { l_acc[static_cast<size_t>(pc)] = sw * ls.mat(r); hl[static_cast<size_t>(pc)] = true; }
                    else l_acc[static_cast<size_t>(pc)].noalias() += sw * ls.mat(r);
                } else {
                    gen_g[static_cast<size_t>(pc)].push_back({sw, ls.mat(r).data(), rs.mat(r).data()});
                }
            }
            std::vector<camps_parallel::FlatGenTerm> flat_gen;
            std::array<bool, 16> has_gen_pc{};
            for (int pc = 0; pc < 16; ++pc) {
                if (hl[static_cast<size_t>(pc)]) l_col.emplace_back(pc, std::move(l_acc[static_cast<size_t>(pc)]));
                if (hr[static_cast<size_t>(pc)]) r_col.emplace_back(pc, std::move(r_acc[static_cast<size_t>(pc)]));
                if (!gen_g[static_cast<size_t>(pc)].empty()) {
                    has_gen_pc[static_cast<size_t>(pc)] = true;
                    for (const auto& gt : gen_g[static_cast<size_t>(pc)]) {
                        flat_gen.push_back({pc, gt.w, gt.lp, gt.rp});
                    }
                }
            }

            TwoSiteBlock p_th;
            std::array<TwoSiteBlock, 16> p_th_by_pc;
            auto apply_mv = [&](const Eigen::VectorXcd& vin, Eigen::VectorXcd& vout) {
                TwoSiteBlock tin, tout;
                for (int s = 0; s < 4; ++s) {
                    tin[static_cast<size_t>(s)] = Eigen::Map<const Eigen::MatrixXcd>(vin.data() + s * blk_sz, dl, dr);
                    tout[static_cast<size_t>(s)] = Eigen::MatrixXcd::Zero(dl, dr);
                }
                if (has_pure) {
                    for (int pc = 0; pc < 16; ++pc) {
                        if (pure_w[static_cast<size_t>(pc)] == 0.0) continue;
                        apply_2q_pauli_block_(tin, pc, p_th);
                        for (int s = 0; s < 4; ++s) tout[static_cast<size_t>(s)].noalias() += pure_w[static_cast<size_t>(pc)] * p_th[static_cast<size_t>(s)];
                    }
                }
                for (const auto& [pc, rm_s] : r_col) {
                    apply_2q_pauli_block_(tin, pc, p_th);
                    for (int s = 0; s < 4; ++s) tout[static_cast<size_t>(s)].noalias() += p_th[static_cast<size_t>(s)] * rm_s;
                }
                for (const auto& [pc, lm_s] : l_col) {
                    apply_2q_pauli_block_(tin, pc, p_th);
                    for (int s = 0; s < 4; ++s) tout[static_cast<size_t>(s)].noalias() += lm_s * p_th[static_cast<size_t>(s)];
                }
                if (!flat_gen.empty()) {
                    for (int pc = 0; pc < 16; ++pc) {
                        if (has_gen_pc[static_cast<size_t>(pc)]) {
                            apply_2q_pauli_block_(tin, pc, p_th_by_pc[static_cast<size_t>(pc)]);
                        }
                    }
                    camps_parallel::accumulate_gen_terms_parallel(flat_gen, p_th_by_pc, dl, dr, tout);
                }
                vout.resize(vec_dim);
                for (int s = 0; s < 4; ++s) std::copy_n(tout[static_cast<size_t>(s)].data(), blk_sz, vout.data() + s * blk_sz);
            };

            Eigen::VectorXcd v0(vec_dim);
            for (int s = 0; s < 4; ++s) {
                Eigen::MatrixXcd blk = tensors[static_cast<size_t>(k)][(s >> 1) & 1] * tensors[static_cast<size_t>(k + 1)][s & 1];
                std::copy_n(blk.data(), blk_sz, v0.data() + s * blk_sz);
            }
            if (v0.norm() < 1e-14) v0.setOnes();
            v0.normalize();

            Eigen::VectorXcd v_opt(vec_dim);
            if (vec_dim <= 16) {
                Eigen::MatrixXcd hl_m(vec_dim, vec_dim);
                Eigen::VectorXcd ec = Eigen::VectorXcd::Zero(vec_dim), hc(vec_dim);
                for (int c = 0; c < vec_dim; ++c) { ec(c) = 1.0; apply_mv(ec, hc); hl_m.col(c) = hc; ec(c) = 0.0; }
                hl_m = 0.5 * (hl_m + hl_m.adjoint().eval());
                Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(hl_m);
                cur_pen_off = es.eigenvalues()(0);
                v_opt = es.eigenvectors().col(0);
            } else {
                const int m_st = std::min(24, vec_dim);
                Eigen::MatrixXcd V(vec_dim, m_st);
                V.col(0) = v0;
                std::vector<double> al(static_cast<size_t>(m_st), 0.0), be(static_cast<size_t>(m_st), 0.0);
                Eigen::VectorXcd w(vec_dim);
                double pe = std::numeric_limits<double>::infinity();
                for (int j = 0; j < m_st; ++j) {
                    apply_mv(V.col(j), w);
                    if (j > 0) w.noalias() -= be[static_cast<size_t>(j - 1)] * V.col(j - 1);
                    const double aj = std::real(V.col(j).dot(w));
                    al[static_cast<size_t>(j)] = aj;
                    w.noalias() -= aj * V.col(j);
                    if (j > 0) w.noalias() -= V.leftCols(j + 1) * (V.leftCols(j + 1).adjoint() * w);
                    const double bj = w.norm();
                    if (bj < 1e-13 || j >= 4 || j == m_st - 1) {
                        Eigen::MatrixXd tm = Eigen::MatrixXd::Zero(j + 1, j + 1);
                        for (int r = 0; r <= j; ++r) tm(r, r) = al[static_cast<size_t>(r)];
                        for (int r = 0; r < j; ++r) { tm(r, r + 1) = be[static_cast<size_t>(r)]; tm(r + 1, r) = be[static_cast<size_t>(r)]; }
                        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ts(tm);
                        const double ce = ts.eigenvalues()(0);
                        const double res = bj * std::abs(ts.eigenvectors()(j, 0));
                        if (bj < 1e-13 || (res < 1e-11 && std::abs(ce - pe) < 1e-11) || j == m_st - 1) {
                            cur_pen_off = ce;
                            Eigen::VectorXd c0 = ts.eigenvectors().col(0);
                            v_opt.setZero();
                            for (int r = 0; r <= j; ++r) v_opt.noalias() += c0(r) * V.col(r);
                            v_opt.normalize();
                            break;
                        }
                        pe = ce;
                    }
                    if (j + 1 < m_st) { be[static_cast<size_t>(j)] = bj; V.col(j + 1) = w / bj; }
                }
            }

            TwoSiteBlock th_opt;
            for (int s = 0; s < 4; ++s) th_opt[static_cast<size_t>(s)] = Eigen::Map<const Eigen::MatrixXcd>(v_opt.data() + s * blk_sz, dl, dr);

            if (allow_cl2) {
                TwoSiteBlock best_blk;
                const int best_c = camps_parallel::select_best_coset(th_opt, coset_list, chi_max, best_blk);
                if (best_c != 0) {
                    th_opt = std::move(best_blk);
                    const int q_map[2] = {k, k + 1};
                    std::vector<CliffordGateOp> remapped;
                    for (const auto& g : coset_list[static_cast<size_t>(best_c)].gates) {
                        remapped.push_back({g.op, q_map[g.q0], (g.q1 >= 0) ? q_map[g.q1] : -1});
                    }
                    h_eff.conjugate_gates_in_place(remapped, true);
                    clifford_gates.insert(clifford_gates.end(), remapped.begin(), remapped.end());
                    ++disentangle_moves;
                }
            }

            Eigen::MatrixXcd mat_svd(2 * dl, 2 * dr);
            mat_svd.topLeftCorner(dl, dr) = th_opt[0];
            mat_svd.topRightCorner(dl, dr) = th_opt[1];
            mat_svd.bottomLeftCorner(dl, dr) = th_opt[2];
            mat_svd.bottomRightCorner(dl, dr) = th_opt[3];
            Eigen::BDCSVD<Eigen::MatrixXcd> svd(mat_svd, Eigen::ComputeThinU | Eigen::ComputeThinV);
            Eigen::VectorXd sv = svd.singularValues();
            if (sv.norm() > 0.0) sv /= sv.norm();
            double s_vn = 0.0;
            int keep = 0;
            for (int i = 0; i < sv.size(); ++i) {
                const double p = sv(i) * sv(i);
                if (p > 1e-15) s_vn -= p * std::log(p);
                if (sv(i) > 1e-12) ++keep;
            }
            keep = std::max(1, std::min({keep, chi_max, static_cast<int>(sv.size())}));
            bond_entropies(k) = std::max(0.0, s_vn);
            Eigen::VectorXd sk = sv.head(keep);
            sk /= sk.norm();
            Eigen::MatrixXcd uk = svd.matrixU().leftCols(keep);
            Eigen::MatrixXcd vhk = svd.matrixV().adjoint().topRows(keep);
            if (moving_right) {
                tensors[static_cast<size_t>(k)][0] = uk.topRows(dl);
                tensors[static_cast<size_t>(k)][1] = uk.bottomRows(dl);
                Eigen::MatrixXcd sv_vh = sk.asDiagonal() * vhk;
                tensors[static_cast<size_t>(k + 1)][0] = sv_vh.leftCols(dr);
                tensors[static_cast<size_t>(k + 1)][1] = sv_vh.rightCols(dr);
                l_envs[static_cast<size_t>(k + 1)] =
                    contract_left_step_(h_eff, l_envs[static_cast<size_t>(k)], tensors[static_cast<size_t>(k)], k);
            } else {
                Eigen::MatrixXcd u_sv = uk * sk.asDiagonal();
                tensors[static_cast<size_t>(k)][0] = u_sv.topRows(dl);
                tensors[static_cast<size_t>(k)][1] = u_sv.bottomRows(dl);
                tensors[static_cast<size_t>(k + 1)][0] = vhk.leftCols(dr);
                tensors[static_cast<size_t>(k + 1)][1] = vhk.rightCols(dr);
                r_envs[static_cast<size_t>(k + 1)] =
                    contract_right_step_(h_eff, r_envs[static_cast<size_t>(k + 2)], tensors[static_cast<size_t>(k + 1)], k + 1);
            }
        };

        for (int sw = 0; sw < total_sweeps; ++sw) {
            if (tls_stop_requested()) break;
            const bool allow_cl2 = allow_clifford && (sw < total_sweeps - n_polish);
            for (int k = 0; k < P_ - 1; ++k) {
                if (tls_stop_requested()) break;
                solve_bond(k, true, allow_cl2);
            }
            for (int k = P_ - 2; k >= 0; --k) {
                if (tls_stop_requested()) break;
                solve_bond(k, false, allow_cl2);
            }
            if (tls_stop_requested()) break;
            if (auto rh = current_thread_run_handle()) {
                int cur_bd = 1;
                for (int q = 0; q < P_ - 1; ++q) cur_bd = std::max(cur_bd, static_cast<int>(tensors[static_cast<size_t>(q)][0].cols()));
                rh->publish_variational_sweep(
                    trial_idx, 1, sw + 1, total_sweeps, c_pen + cur_pen_off, static_cast<double>(P_),
                    cur_bd, bond_entropies(P_ / 2 - 1), std::max(0.0, bond_entropies.maxCoeff()), disentangle_moves
                );
            }
            if (sw >= 2 && !allow_cl2 && std::abs(cur_pen_off - prev_pen_off) < 1e-9) break;
            prev_pen_off = cur_pen_off;
        }

        const double pen_e = c_pen + measure_table_mps_(P_, h_eff, {}, tensors).sum();
        const double phys_e = c_phys + ((h_phys.num_terms > 0) ? measure_table_mps_(P_, h_phys, clifford_gates, tensors).sum() : 0.0);

        MultilayerHubbardObservablesCpp obs;
        init_obs_metadata_(obs, (mode == 0) ? "mps" : ((mode == 1) ? "camps_u1" : "camps"));
        obs.chi_max = chi_max;
        obs.n_sweeps = n_sweeps;
        obs.penalty_weight = lam;
        obs.energy = phys_e;
        obs.penalized_energy = pen_e;
        obs.energy_per_site = phys_e / static_cast<double>(n_sites_);
        obs.energy_per_spin = phys_e / static_cast<double>(P_);
        obs.mps_bond_entropies = bond_entropies;
        obs.mps_max_entropy = std::max(0.0, bond_entropies.maxCoeff());
        double s_half_exact = 0.0;
        const int la_ml = n_sites_ / 2;
        if (la_ml <= 0 || la_ml >= n_sites_) {
            s_half_exact = 0.0;
        } else if (la_ml % n_layers_ == 0) {
            const int hb_ml = std::clamp((la_ml / n_layers_) * 2 * n_layers_ - 1, 0, static_cast<int>(bond_entropies.size()) - 1);
            s_half_exact = bond_entropies(hb_ml);
        } else if (mode == 0 && n_layers_ <= 4) {
            // Exact whole-site half-cut entropy across sites 0..la_ml-1 by mixed-canonical contraction
            // of the central column [q0, q1) with exact fermionic Koszul swap sign (-1)^(n_uB * n_dA).
            const int col_cut = la_ml / n_layers_;
            const int r_rem = la_ml % n_layers_;
            const int q0 = col_cut * 2 * n_layers_;
            const int q1 = q0 + 2 * n_layers_;
            auto t_work = tensors;
            for (int q = 0; q < q0; ++q) {
                const Eigen::Index dl = t_work[static_cast<size_t>(q)][0].rows();
                const Eigen::Index dr = t_work[static_cast<size_t>(q)][0].cols();
                Eigen::MatrixXcd m_l(2 * dl, dr);
                m_l.topRows(dl) = t_work[static_cast<size_t>(q)][0];
                m_l.bottomRows(dl) = t_work[static_cast<size_t>(q)][1];
                Eigen::HouseholderQR<Eigen::MatrixXcd> qr(m_l);
                const Eigen::Index k_r = std::min(2 * dl, dr);
                Eigen::MatrixXcd q_mat = qr.householderQ() * Eigen::MatrixXcd::Identity(2 * dl, k_r);
                Eigen::MatrixXcd r_mat = qr.matrixQR().topLeftCorner(k_r, dr).template triangularView<Eigen::Upper>();
                t_work[static_cast<size_t>(q)][0] = q_mat.topRows(dl);
                t_work[static_cast<size_t>(q)][1] = q_mat.bottomRows(dl);
                t_work[static_cast<size_t>(q + 1)][0] = r_mat * t_work[static_cast<size_t>(q + 1)][0];
                t_work[static_cast<size_t>(q + 1)][1] = r_mat * t_work[static_cast<size_t>(q + 1)][1];
            }
            for (int q = P_ - 1; q >= q1; --q) {
                const Eigen::Index dl = t_work[static_cast<size_t>(q)][0].rows();
                const Eigen::Index dr = t_work[static_cast<size_t>(q)][0].cols();
                Eigen::MatrixXcd m_rt(2 * dr, dl);
                m_rt.topRows(dr) = t_work[static_cast<size_t>(q)][0].transpose();
                m_rt.bottomRows(dr) = t_work[static_cast<size_t>(q)][1].transpose();
                Eigen::HouseholderQR<Eigen::MatrixXcd> qr(m_rt);
                const Eigen::Index k_r = std::min(2 * dr, dl);
                Eigen::MatrixXcd q_mat = qr.householderQ() * Eigen::MatrixXcd::Identity(2 * dr, k_r);
                Eigen::MatrixXcd r_mat = qr.matrixQR().topLeftCorner(k_r, dl).template triangularView<Eigen::Upper>();
                t_work[static_cast<size_t>(q)][0] = q_mat.topRows(dr).transpose();
                t_work[static_cast<size_t>(q)][1] = q_mat.bottomRows(dr).transpose();
                Eigen::MatrixXcd rt = r_mat.transpose();
                t_work[static_cast<size_t>(q - 1)][0] = t_work[static_cast<size_t>(q - 1)][0] * rt;
                t_work[static_cast<size_t>(q - 1)][1] = t_work[static_cast<size_t>(q - 1)][1] * rt;
            }
            const Eigen::Index chi_l = t_work[static_cast<size_t>(q0)][0].rows();
            const Eigen::Index chi_r = t_work[static_cast<size_t>(q1 - 1)][0].cols();
            const int n_left_bits = 2 * r_rem;
            const int n_right_bits = 2 * (n_layers_ - r_rem);
            const int dim_l = 1 << n_left_bits;
            const int dim_r = 1 << n_right_bits;
            Eigen::MatrixXcd m_cut = Eigen::MatrixXcd::Zero(chi_l * dim_l, chi_r * dim_r);
            const int n_masks = 1 << (2 * n_layers_);
            for (int mask = 0; mask < n_masks; ++mask) {
                Eigen::MatrixXcd prod = t_work[static_cast<size_t>(q0)][mask & 1];
                for (int k = 1; k < 2 * n_layers_; ++k) {
                    prod = prod * t_work[static_cast<size_t>(q0 + k)][(mask >> k) & 1];
                }
                int idx_l = 0, idx_r = 0, n_ub = 0, n_da = 0;
                for (int l = 0; l < r_rem; ++l) {
                    const int bu = (mask >> l) & 1;
                    const int bd = (mask >> (n_layers_ + l)) & 1;
                    idx_l |= (bu << l) | (bd << (r_rem + l));
                    n_da += bd;
                }
                for (int l = r_rem; l < n_layers_; ++l) {
                    const int bu = (mask >> l) & 1;
                    const int bd = (mask >> (n_layers_ + l)) & 1;
                    const int lr = l - r_rem;
                    idx_r |= (bu << lr) | (bd << ((n_layers_ - r_rem) + lr));
                    n_ub += bu;
                }
                const double sgn = ((n_ub * n_da) & 1) ? -1.0 : 1.0;
                m_cut.block(idx_l * chi_l, idx_r * chi_r, chi_l, chi_r) += sgn * prod;
            }
            Eigen::JacobiSVD<Eigen::MatrixXcd> svd(m_cut);
            const Eigen::VectorXd sv = svd.singularValues();
            Eigen::VectorXd probs = sv.array().square();
            const double p_sum = probs.sum();
            if (p_sum > 1e-30) {
                probs /= p_sum;
                double s_vn = 0.0;
                for (Eigen::Index i = 0; i < probs.size(); ++i) {
                    if (probs(i) > 1e-15) s_vn -= probs(i) * std::log(probs(i));
                }
                s_half_exact = std::max(0.0, s_vn);
            }
        } else {
            const int hb_ml = std::clamp(std::max(1, n_plane_sites_ / 2) * 2 * n_layers_ - 1, 0, static_cast<int>(bond_entropies.size()) - 1);
            s_half_exact = bond_entropies(hb_ml);
        }
        obs.half_cut_entropy = s_half_exact;
        obs.num_clifford_gates = static_cast<int>(clifford_gates.size());
        obs.disentangle_moves = disentangle_moves;
        int max_bd = 1;
        for (int q = 0; q < P_ - 1; ++q) max_bd = std::max(max_bd, static_cast<int>(tensors[static_cast<size_t>(q)][0].cols()));
        obs.max_bond_dim_used = max_bd;

        double sum_intra = 0.0, sum_inter = 0.0;
        int cnt_intra = 0, cnt_inter = 0;
        for (int q = 0; q < P_ - 1; ++q) {
            const int rem = q % (2 * n_layers_);
            if (rem < n_layers_ - 1 || (n_layers_ <= rem && rem < 2 * n_layers_ - 1)) {
                sum_intra += bond_entropies(q);
                ++cnt_intra;
            } else if (rem == 2 * n_layers_ - 1) {
                sum_inter += bond_entropies(q);
                ++cnt_inter;
            }
        }
        obs.mean_interlayer_bond_entropy = (cnt_intra > 0) ? (sum_intra / static_cast<double>(cnt_intra)) : 0.0;
        obs.mean_intercolumn_bond_entropy = (cnt_inter > 0) ? (sum_inter / static_cast<double>(cnt_inter)) : 0.0;

        evaluate_camps_observables_(clifford_gates, tensors, obs);

        out_inc->energy = pen_e;
        out_inc->physical_energy = phys_e;
        out_inc->half_cut_entropy = obs.half_cut_entropy;
        out_inc->max_entropy = obs.mps_max_entropy;
        out_inc->max_bond_dim_used = max_bd;
        out_inc->disentangle_moves = disentangle_moves;
        out_inc->penalized_energy = pen_e;
        out_inc->obs = std::move(obs);
        out_inc->clifford_gates = std::move(clifford_gates);
        out_inc->tensors = std::move(tensors);
        if (compute_variance && P_ <= 28 && h_phys.num_terms <= 260) {
            finalize_variance_(h_phys, c_phys, *out_inc);
        }
    }
};

} // namespace equipoise
