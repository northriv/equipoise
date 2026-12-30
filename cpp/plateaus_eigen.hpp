// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// plateaus_eigen.hpp — Multi-threaded C++20 + Eigen bipartite U(1)_{S^z} Kronecker Lanczos engine
// for 2D frustrated spin-1/2 magnetization plateaus (`triangular_2d`, `kagome_2d`, `shastry_sutherland_2d`):
//   1. Zero-hash-table bipartite (N_A, N_B) basis decomposition (N_active <= 36, N_A, N_B <= 18) with
//      pure destination-row gather matvec (100% lock-free, atomic-free, race-free, and deterministic
//      across thread counts), O(1) L1-cached 2x9-bit lookup tables for cut S_A^z S_B^z couplings, and
//      disjoint involution bond-pair tables on sub-block B.
//   2. Full-reorthogonalized Krylov Lanczos for small/medium sectors (`dim <= full_reorth_max_dim`)
//      and memory-lean 2-pass 3-term Hermitian Lanczos (`only 3 vectors in RAM` during Pass 1, e.g.
//      481 MB at N=27 n_down=13 [dim = 20,058,300] and 2.26 GB at N=36 n_down=9 [dim = 94,143,280])
//      with Cullum-Willoughby ghost filtering and stateless counter-based SplitMix64 Box-Muller seeding.
//   3. Exact site-resolved <S_i^z> and longitudinal <S_i^z S_j^z> correlation matrix evaluation.
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "kame_concurrency.hpp"

namespace equipoise {

struct U1SzBondInputCpp {
    int u = 0;
    int v = 0;
    double j_xy = 0.0;
    double j_z = 0.0;
    double dz = 0.0;
};

struct U1SzSectorResultCpp {
    int n_active = 0;
    int n_down = 0;
    int two_sz = 0;
    int64_t sector_dimension = 0;
    int lanczos_iterations = 0;
    bool used_three_term_mode = false;
    double energy = 0.0;
    double energy_variance = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd lowest_eigenvalues;
    bool has_local_sz = false;
    Eigen::VectorXd local_sz_active;
    bool has_szz_matrix = false;
    Eigen::MatrixXd szz_matrix_active;
    double elapsed_s = 0.0;
};

namespace detail_plateaus {

inline int64_t binom_i64(int n, int k) {
    if (k < 0 || k > n) return 0;
    if (k == 0 || k == n) return 1;
    const int kk = std::min(k, n - k);
    int64_t res = 1;
    for (int i = 1; i <= kk; ++i) {
        res = (res * static_cast<int64_t>(n - kk + i)) / static_cast<int64_t>(i);
    }
    return res;
}

// Generates all k-bit masks in [0, 2^n) in lexicographic combination order (matching Python itertools.combinations)
inline void build_k_bit_masks(int n, int k, std::vector<uint32_t>& masks_out, std::vector<int32_t>& lut_out) {
    const int64_t cnt = binom_i64(n, k);
    masks_out.clear();
    lut_out.assign(size_t{1} << static_cast<unsigned>(n), -1);
    if (cnt <= 0) return;
    masks_out.reserve(static_cast<size_t>(cnt));
    if (k == 0) {
        masks_out.push_back(0U);
        lut_out[0] = 0;
        return;
    }
    std::vector<int> idx(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) idx[static_cast<size_t>(i)] = i;
    while (true) {
        uint32_t m = 0U;
        for (int i = 0; i < k; ++i) {
            m |= (uint32_t{1} << static_cast<unsigned>(idx[static_cast<size_t>(i)]));
        }
        const int32_t pos = static_cast<int32_t>(masks_out.size());
        masks_out.push_back(m);
        lut_out[m] = pos;

        int p = k - 1;
        while (p >= 0 && idx[static_cast<size_t>(p)] == n - k + p) {
            --p;
        }
        if (p < 0) break;
        ++idx[static_cast<size_t>(p)];
        for (int j = p + 1; j < k; ++j) {
            idx[static_cast<size_t>(j)] = idx[static_cast<size_t>(j - 1)] + 1;
        }
    }
}

// Stateless SplitMix64 normal pair keyed on (seed, index) for thread-invariant O(1) reproducible initialization
inline std::pair<double, double> stateless_normal_pair(uint64_t seed, uint64_t idx) noexcept {
    auto mix = [](uint64_t z) noexcept -> uint64_t {
        z += 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    const uint64_t h1 = mix(seed ^ (idx * 0xD1B54A32D192ED03ULL));
    const uint64_t h2 = mix((seed + 0x9E3779B97F4A7C15ULL) ^ (idx * 0x94D049BB133111EBULL + 1ULL));
    double u1 = (static_cast<double>(h1 >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    if (u1 < 1.0e-300) u1 = 1.0e-300;
    const double u2 = static_cast<double>(h2 >> 11) * (6.28318530717958647692 / 9007199254740992.0);
    const double r = std::sqrt(-2.0 * std::log(u1));
    return {r * std::cos(u2), r * std::sin(u2)};
}

// Reusable thread team within a single sector Lanczos solve (avoids spawning threads on every matvec)
class SectorThreadTeam {
public:
    explicit SectorThreadTeam(size_t requested_workers) {
        parent_run_ = current_thread_run_handle();
        parent_ptr_ = parent_run_.get();
        n_workers_ = std::max<size_t>(1, requested_workers);
        if (n_workers_ > 1) {
            workers_.reserve(n_workers_ - 1);
            for (size_t t = 1; t < n_workers_; ++t) {
                workers_.emplace_back([this, t]() { this->worker_loop(t); });
            }
        }
    }

    ~SectorThreadTeam() {
        if (n_workers_ > 1) {
            {
                std::lock_guard<std::mutex> lk(mtx_);
                shutdown_ = true;
                ++epoch_;
            }
            cv_start_.notify_all();
            for (auto& th : workers_) {
                if (th.joinable()) th.join();
            }
        }
    }

    SectorThreadTeam(const SectorThreadTeam&) = delete;
    SectorThreadTeam& operator=(const SectorThreadTeam&) = delete;

    size_t num_workers() const noexcept { return n_workers_; }

    template <typename Fn>
    void parallel_for_chunks(size_t num_chunks, Fn&& fn) {
        if (num_chunks == 0) return;
        if (n_workers_ <= 1 || num_chunks == 1) {
            for (size_t c = 0; c < num_chunks; ++c) {
                fn(c, size_t{0});
            }
            return;
        }
        task_fn_ = [&](size_t chunk_id, size_t worker_id) { fn(chunk_id, worker_id); };
        num_chunks_ = num_chunks;
        next_chunk_.store(0, std::memory_order_relaxed);
        worker_exc_ = nullptr;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            active_remaining_ = n_workers_ - 1;
            ++epoch_;
        }
        cv_start_.notify_all();

        // Master participates as worker 0
        run_chunks(0);

        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [this]() { return active_remaining_ == 0; });
        }
        task_fn_ = nullptr;
        if (worker_exc_) {
            std::rethrow_exception(worker_exc_);
        }
    }

private:
    void run_chunks(size_t worker_id) {
        try {
            while (true) {
                const size_t c = next_chunk_.fetch_add(1, std::memory_order_relaxed);
                if (c >= num_chunks_) break;
                task_fn_(c, worker_id);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(exc_mtx_);
            if (!worker_exc_) worker_exc_ = std::current_exception();
        }
    }

    void worker_loop(size_t worker_id) {
        StmRunHandleCpp::WorkerPoolGuard guard(parent_ptr_);
        uint64_t seen_epoch = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_start_.wait(lk, [&]() { return epoch_ != seen_epoch; });
                seen_epoch = epoch_;
                if (shutdown_) return;
            }
            run_chunks(worker_id);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                --active_remaining_;
                if (active_remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::shared_ptr<StmRunHandleCpp> parent_run_;
    StmRunHandleCpp* parent_ptr_ = nullptr;
    size_t n_workers_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t epoch_ = 0;
    size_t active_remaining_ = 0;
    bool shutdown_ = false;

    std::atomic<size_t> next_chunk_{0};
    size_t num_chunks_ = 0;
    std::function<void(size_t, size_t)> task_fn_;
    std::mutex exc_mtx_;
    std::exception_ptr worker_exc_ = nullptr;
};

template <typename Scalar>
inline Scalar conj_val(const Scalar& x) noexcept {
    if constexpr (std::is_same_v<Scalar, std::complex<double>>) {
        return std::conj(x);
    } else {
        return x;
    }
}

template <typename Scalar>
inline double real_val(const Scalar& x) noexcept {
    if constexpr (std::is_same_v<Scalar, std::complex<double>>) {
        return x.real();
    } else {
        return x;
    }
}

template <typename Scalar>
inline double norm2_val(const Scalar& x) noexcept {
    if constexpr (std::is_same_v<Scalar, std::complex<double>>) {
        return std::norm(x);
    } else {
        return x * x;
    }
}

template <typename Scalar>
inline Scalar make_amp(double re, double im) noexcept {
    if constexpr (std::is_same_v<Scalar, std::complex<double>>) {
        return std::complex<double>(re, im);
    } else {
        (void)im;
        return re;
    }
}

template <typename Scalar>
class BipartiteU1SzOperator {
public:
    struct BondPairListB {
        Scalar amp_10{};  // dst[c0 (u=0,v=1)] += amp_10 * src[c1 (u=1,v=0)], where amp_10 = 0.5*jxy + 0.5i*dz
        Scalar amp_01{};  // dst[c1 (u=1,v=0)] += amp_01 * src[c0 (u=0,v=1)], where amp_01 = 0.5*jxy - 0.5i*dz
        std::vector<int32_t> c0;  // ket/bra index with bit(u)=0, bit(v)=1
        std::vector<int32_t> c1;  // ket/bra index with bit(u)=1, bit(v)=0
    };

    struct LowerMapB {
        std::vector<int32_t> col_up;  // bit(ib) == 0 in kb_low
        std::vector<int32_t> col_dn;  // bit(ib) == 1 in kb_low + 1
    };

    struct CutNeighbor {
        int ib_slot = 0;  // index into active_cut_b_xy_
        Scalar amp_mp{};  // S_ia^- S_ib^+ (bra: ia=1,ib=0 <- ket: ia=0,ib=1): 0.5*jxy - 0.5i*dz_ab
        Scalar amp_pm{};  // S_ia^+ S_ib^- (bra: ia=0,ib=1 <- ket: ia=1,ib=0): 0.5*jxy + 0.5i*dz_ab
    };

    struct BlockData {
        int ka = 0;
        int kb = 0;
        int64_t offset = 0;
        int32_t da = 0;
        int32_t db = 0;
        int prev_valid_idx = -1;  // index in blocks_ for ka - 1 (if valid)
        int next_valid_idx = -1;  // index in blocks_ for ka + 1 (if valid)

        std::vector<double> diag_a;
        // CSR for intra-A off-diagonal H_A: row ra gathers from cols_a[row_ptr_a[ra] .. row_ptr_a[ra+1])
        std::vector<int32_t> row_ptr_a;
        std::vector<int32_t> cols_a;
        std::vector<Scalar> vals_a;

        std::vector<double> diag_b;
        std::vector<uint32_t> cut_b_zz_code;  // packed bit code (<= 18 bits: low 9 + high 9) on active_cut_b_zz_
        std::vector<BondPairListB> bonds_b_xy;

        // Precomputed LowerMapB for (kb, ib_slot) [used when coupling to ka - 1 / kb + 1]
        // and for (kb - 1, ib_slot) [used when coupling to ka + 1 / kb - 1]
        std::vector<LowerMapB> lower_b_from_km1;  // indexed by ib_slot: col_up in kb, col_dn in kb + 1
        std::vector<LowerMapB> lower_b_from_kp1;  // indexed by ib_slot: col_up in kb - 1, col_dn in kb
    };

    struct RowChunk {
        int blk_idx = 0;
        int32_t ra_begin = 0;
        int32_t ra_end = 0;
    };

    BipartiteU1SzOperator(
        int n_act,
        int n_down,
        const std::vector<double>& hz_act,
        const std::vector<U1SzBondInputCpp>& bonds
    )
        : n_act_(n_act), n_down_(n_down), na_(n_act / 2), nb_(n_act - (n_act / 2)) {
        if (n_act_ < 1 || n_act_ > 36) {
            throw std::invalid_argument("BipartiteU1SzOperator requires 1 <= n_active <= 36");
        }
        if (n_down_ < 0 || n_down_ > n_act_) {
            throw std::invalid_argument("n_down outside [0, n_active]");
        }
        dim_ = binom_i64(n_act_, n_down_);

        std::vector<U1SzBondInputCpp> bonds_a_raw;
        std::vector<U1SzBondInputCpp> bonds_b_raw;
        std::vector<U1SzBondInputCpp> bonds_cut_raw;  // u = ia in [0, na), v = ib in [0, nb)
        for (const auto& b : bonds) {
            if (b.u < na_ && b.v < na_) {
                bonds_a_raw.push_back(b);
            } else if (b.u >= na_ && b.v >= na_) {
                bonds_b_raw.push_back({b.u - na_, b.v - na_, b.j_xy, b.j_z, b.dz});
            } else if (b.u < na_ && b.v >= na_) {
                bonds_cut_raw.push_back({b.u, b.v - na_, b.j_xy, b.j_z, +b.dz});
            } else {
                // b.u in B, b.v in A => flipping u <-> v negates D_z (S_u x S_v)_z
                bonds_cut_raw.push_back({b.v, b.u - na_, b.j_xy, b.j_z, -b.dz});
            }
        }

        // Identify active cut sites for ZZ (up to 18 sites in B -> 2 x 9-bit L1 LUTs!)
        std::vector<int> b_zz_slot(static_cast<size_t>(std::max(1, nb_)), -1);
        for (const auto& bc : bonds_cut_raw) {
            if (std::abs(bc.j_z) > 1.0e-15) {
                if (b_zz_slot[static_cast<size_t>(bc.v)] < 0) {
                    b_zz_slot[static_cast<size_t>(bc.v)] = static_cast<int>(active_cut_b_zz_.size());
                    active_cut_b_zz_.push_back(bc.v);
                }
            }
        }
        n_cut_b_zz_ = static_cast<int>(active_cut_b_zz_.size());
        n_cut_b_lo_ = std::min(9, n_cut_b_zz_);
        n_cut_b_hi_ = std::max(0, n_cut_b_zz_ - 9);
        j_cut_zz_mat_.assign(static_cast<size_t>(na_ * std::max(1, n_cut_b_zz_)), 0.0);
        for (const auto& bc : bonds_cut_raw) {
            if (std::abs(bc.j_z) > 1.0e-15) {
                const int slot = b_zz_slot[static_cast<size_t>(bc.v)];
                j_cut_zz_mat_[static_cast<size_t>(bc.u * n_cut_b_zz_ + slot)] += bc.j_z;
            }
        }

        // Identify active cut sites for off-diagonal XY / Dz
        std::vector<int> b_xy_slot(static_cast<size_t>(std::max(1, nb_)), -1);
        cut_by_ia_.assign(static_cast<size_t>(std::max(1, na_)), {});
        for (const auto& bc : bonds_cut_raw) {
            if (std::abs(bc.j_xy) > 1.0e-15 || std::abs(bc.dz) > 1.0e-15) {
                if (b_xy_slot[static_cast<size_t>(bc.v)] < 0) {
                    b_xy_slot[static_cast<size_t>(bc.v)] = static_cast<int>(active_cut_b_xy_.size());
                    active_cut_b_xy_.push_back(bc.v);
                }
                const int sl_b = b_xy_slot[static_cast<size_t>(bc.v)];
                CutNeighbor cn;
                cn.ib_slot = sl_b;
                cn.amp_mp = make_amp<Scalar>(0.5 * bc.j_xy, -0.5 * bc.dz);
                cn.amp_pm = make_amp<Scalar>(0.5 * bc.j_xy, +0.5 * bc.dz);
                cut_by_ia_[static_cast<size_t>(bc.u)].push_back(cn);
            }
        }
        for (int ia = 0; ia < na_; ++ia) {
            if (!cut_by_ia_[static_cast<size_t>(ia)].empty()) {
                active_cut_a_xy_.push_back(ia);
            }
        }

        const int ka_min = std::max(0, n_down_ - nb_);
        const int ka_max = std::min(na_, n_down_);
        masks_a_.resize(static_cast<size_t>(na_ + 1));
        lut_a_.resize(static_cast<size_t>(na_ + 1));
        for (int ka = std::max(0, ka_min - 1); ka <= std::min(na_, ka_max + 1); ++ka) {
            build_k_bit_masks(na_, ka, masks_a_[static_cast<size_t>(ka)], lut_a_[static_cast<size_t>(ka)]);
        }

        const int kb_lo = std::max(0, n_down_ - ka_max - 1);
        const int kb_hi = std::min(nb_, n_down_ - ka_min + 1);
        masks_b_.resize(static_cast<size_t>(nb_ + 1));
        lut_b_.resize(static_cast<size_t>(nb_ + 1));
        for (int kb = kb_lo; kb <= kb_hi; ++kb) {
            build_k_bit_masks(nb_, kb, masks_b_[static_cast<size_t>(kb)], lut_b_[static_cast<size_t>(kb)]);
        }

        // Build valid blocks ka_min .. ka_max
        std::vector<int> ka_to_blk(static_cast<size_t>(na_ + 1), -1);
        int64_t cur_off = 0;
        for (int ka = ka_min; ka <= ka_max; ++ka) {
            const int kb = n_down_ - ka;
            const int32_t da = static_cast<int32_t>(masks_a_[static_cast<size_t>(ka)].size());
            const int32_t db = static_cast<int32_t>(masks_b_[static_cast<size_t>(kb)].size());
            if (da <= 0 || db <= 0) continue;
            const int b_idx = static_cast<int>(blocks_.size());
            ka_to_blk[static_cast<size_t>(ka)] = b_idx;
            BlockData blk;
            blk.ka = ka;
            blk.kb = kb;
            blk.offset = cur_off;
            blk.da = da;
            blk.db = db;
            cur_off += static_cast<int64_t>(da) * static_cast<int64_t>(db);
            blocks_.push_back(std::move(blk));
        }
        if (cur_off != dim_) {
            throw std::runtime_error("Internal bipartite U(1)_Sz dimension mismatch");
        }

        for (size_t bi = 0; bi < blocks_.size(); ++bi) {
            auto& blk = blocks_[bi];
            if (blk.ka > 0) blk.prev_valid_idx = ka_to_blk[static_cast<size_t>(blk.ka - 1)];
            if (blk.ka + 1 <= na_) blk.next_valid_idx = ka_to_blk[static_cast<size_t>(blk.ka + 1)];
        }

        // Populate intra-A CSR, intra-B disjoint pair lists, cut_zz codes, and lower_b maps in parallel across blocks
        auto build_lower_b = [&](int kb_low, int ib_site) -> LowerMapB {
            LowerMapB lm;
            if (kb_low < 0 || kb_low + 1 > nb_) return lm;
            const auto& st_low = masks_b_[static_cast<size_t>(kb_low)];
            const auto& lut_hi = lut_b_[static_cast<size_t>(kb_low + 1)];
            const uint32_t bit_b = uint32_t{1} << static_cast<unsigned>(ib_site);
            const size_t cap = static_cast<size_t>(std::max<int64_t>(0, binom_i64(nb_ - 1, kb_low)));
            lm.col_up.reserve(cap);
            lm.col_dn.reserve(cap);
            for (int32_t r = 0; r < static_cast<int32_t>(st_low.size()); ++r) {
                const uint32_t m = st_low[static_cast<size_t>(r)];
                if ((m & bit_b) == 0U) {
                    lm.col_up.push_back(r);
                    lm.col_dn.push_back(lut_hi[m | bit_b]);
                }
            }
            return lm;
        };

        parallel_for_std_threads(blocks_.size(), [&](size_t bi) {
            auto& blk = blocks_[bi];
            const auto& st_a = masks_a_[static_cast<size_t>(blk.ka)];
            const auto& lut_sa = lut_a_[static_cast<size_t>(blk.ka)];
            const auto& st_b = masks_b_[static_cast<size_t>(blk.kb)];
            const auto& lut_sb = lut_b_[static_cast<size_t>(blk.kb)];

            // 1. diag_a and CSR H_A (sorted destination row by destination row!)
            blk.diag_a.assign(static_cast<size_t>(blk.da), 0.0);
            blk.row_ptr_a.assign(static_cast<size_t>(blk.da + 1), 0);
            std::vector<int32_t> tmp_cols;
            std::vector<Scalar> tmp_vals;
            tmp_cols.reserve(static_cast<size_t>(blk.da) * std::max<size_t>(1, bonds_a_raw.size() / 2 + 1));
            tmp_vals.reserve(tmp_cols.capacity());

            for (int32_t ra = 0; ra < blk.da; ++ra) {
                const uint32_t ma = st_a[static_cast<size_t>(ra)];
                double d_val = 0.0;
                for (int ia = 0; ia < na_; ++ia) {
                    const double sza = ((ma >> static_cast<unsigned>(ia)) & 1U) ? -0.5 : +0.5;
                    d_val -= hz_act[static_cast<size_t>(ia)] * sza;
                }
                for (const auto& ba : bonds_a_raw) {
                    const uint32_t bu = (ma >> static_cast<unsigned>(ba.u)) & 1U;
                    const uint32_t bv = (ma >> static_cast<unsigned>(ba.v)) & 1U;
                    if (std::abs(ba.j_z) > 1.0e-15) {
                        d_val += (bu == bv) ? (0.25 * ba.j_z) : (-0.25 * ba.j_z);
                    }
                    if ((bu != bv) && (std::abs(ba.j_xy) > 1.0e-15 || std::abs(ba.dz) > 1.0e-15)) {
                        const uint32_t m_ket = ma ^ ((uint32_t{1} << static_cast<unsigned>(ba.u)) |
                                                     (uint32_t{1} << static_cast<unsigned>(ba.v)));
                        const int32_t ca = lut_sa[m_ket];
                        // If bra has (bu=1, bv=0), ket had (0, 1) -> S_u^- S_v^+ -> 0.5*jxy - 0.5i*dz
                        // If bra has (bu=0, bv=1), ket had (1, 0) -> S_u^+ S_v^- -> 0.5*jxy + 0.5i*dz
                        const Scalar amp = (bu == 1U)
                                               ? make_amp<Scalar>(0.5 * ba.j_xy, -0.5 * ba.dz)
                                               : make_amp<Scalar>(0.5 * ba.j_xy, +0.5 * ba.dz);
                        tmp_cols.push_back(ca);
                        tmp_vals.push_back(amp);
                    }
                }
                blk.diag_a[static_cast<size_t>(ra)] = d_val;
                blk.row_ptr_a[static_cast<size_t>(ra + 1)] = static_cast<int32_t>(tmp_cols.size());
            }
            blk.cols_a = std::move(tmp_cols);
            blk.vals_a = std::move(tmp_vals);

            // 2. diag_b and cut_b_zz_code
            blk.diag_b.assign(static_cast<size_t>(blk.db), 0.0);
            if (n_cut_b_zz_ > 0) {
                blk.cut_b_zz_code.assign(static_cast<size_t>(blk.db), 0U);
            }
            for (int32_t cb = 0; cb < blk.db; ++cb) {
                const uint32_t mb = st_b[static_cast<size_t>(cb)];
                double d_val = 0.0;
                for (int ib = 0; ib < nb_; ++ib) {
                    const double szb = ((mb >> static_cast<unsigned>(ib)) & 1U) ? -0.5 : +0.5;
                    d_val -= hz_act[static_cast<size_t>(na_ + ib)] * szb;
                }
                for (const auto& bb : bonds_b_raw) {
                    if (std::abs(bb.j_z) > 1.0e-15) {
                        const uint32_t bu = (mb >> static_cast<unsigned>(bb.u)) & 1U;
                        const uint32_t bv = (mb >> static_cast<unsigned>(bb.v)) & 1U;
                        d_val += (bu == bv) ? (0.25 * bb.j_z) : (-0.25 * bb.j_z);
                    }
                }
                blk.diag_b[static_cast<size_t>(cb)] = d_val;
                if (n_cut_b_zz_ > 0) {
                    uint32_t code = 0U;
                    for (int s = 0; s < n_cut_b_zz_; ++s) {
                        const int ib = active_cut_b_zz_[static_cast<size_t>(s)];
                        code |= (((mb >> static_cast<unsigned>(ib)) & 1U) << static_cast<unsigned>(s));
                    }
                    blk.cut_b_zz_code[static_cast<size_t>(cb)] = code;
                }
            }

            // 3. Disjoint involution pair lists for intra-B off-diagonal bonds
            for (const auto& bb : bonds_b_raw) {
                if (std::abs(bb.j_xy) <= 1.0e-15 && std::abs(bb.dz) <= 1.0e-15) continue;
                BondPairListB plist;
                plist.amp_01 = make_amp<Scalar>(0.5 * bb.j_xy, -0.5 * bb.dz);  // bra(1,0) <- ket(0,1)
                plist.amp_10 = make_amp<Scalar>(0.5 * bb.j_xy, +0.5 * bb.dz);  // bra(0,1) <- ket(1,0)
                const uint32_t bit_u = uint32_t{1} << static_cast<unsigned>(bb.u);
                const uint32_t bit_v = uint32_t{1} << static_cast<unsigned>(bb.v);
                const uint32_t flip_uv = bit_u | bit_v;
                for (int32_t cb = 0; cb < blk.db; ++cb) {
                    const uint32_t mb = st_b[static_cast<size_t>(cb)];
                    if (((mb & bit_u) == 0U) && ((mb & bit_v) != 0U)) {
                        plist.c0.push_back(cb);
                        plist.c1.push_back(lut_sb[mb ^ flip_uv]);
                    }
                }
                if (!plist.c0.empty()) {
                    blk.bonds_b_xy.push_back(std::move(plist));
                }
            }

            // 4. Cut B lowering maps
            const size_t n_bxy = active_cut_b_xy_.size();
            if (blk.prev_valid_idx >= 0 && n_bxy > 0) {
                blk.lower_b_from_km1.resize(n_bxy);
                for (size_t s = 0; s < n_bxy; ++s) {
                    blk.lower_b_from_km1[s] = build_lower_b(blk.kb, active_cut_b_xy_[s]);
                }
            }
            if (blk.next_valid_idx >= 0 && n_bxy > 0) {
                blk.lower_b_from_kp1.resize(n_bxy);
                for (size_t s = 0; s < n_bxy; ++s) {
                    blk.lower_b_from_kp1[s] = build_lower_b(blk.kb - 1, active_cut_b_xy_[s]);
                }
            }
        });

        // Build balanced row chunks across all blocks for zero-contention parallel matvec
        const size_t hw = std::max<size_t>(1, static_cast<size_t>(std::thread::hardware_concurrency()));
        const int64_t target_elems = std::max<int64_t>(8192, dim_ / static_cast<int64_t>(6 * hw));
        for (size_t bi = 0; bi < blocks_.size(); ++bi) {
            const auto& blk = blocks_[bi];
            const int32_t step_ra = static_cast<int32_t>(
                std::max<int64_t>(1, std::min<int64_t>(blk.da, (target_elems + blk.db - 1) / blk.db))
            );
            for (int32_t r0 = 0; r0 < blk.da; r0 += step_ra) {
                row_chunks_.push_back({static_cast<int>(bi), r0, std::min<int32_t>(blk.da, r0 + step_ra)});
            }
        }
    }

    int64_t dim() const noexcept { return dim_; }
    int n_act() const noexcept { return n_act_; }
    int na() const noexcept { return na_; }
    int nb() const noexcept { return nb_; }
    const std::vector<BlockData>& blocks() const noexcept { return blocks_; }
    const std::vector<uint32_t>& masks_a(int ka) const noexcept { return masks_a_[static_cast<size_t>(ka)]; }
    const std::vector<uint32_t>& masks_b(int kb) const noexcept { return masks_b_[static_cast<size_t>(kb)]; }

    void apply(const Scalar* psi, Scalar* out, SectorThreadTeam& team) const {
        if (team.num_workers() <= 1 || dim_ < 8192) {
            std::array<double, 512> vz_lo{};
            std::array<double, 512> vz_hi{};
            for (const auto& ch : row_chunks_) {
                apply_row_range(ch, psi, out, vz_lo, vz_hi);
            }
            return;
        }
        team.parallel_for_chunks(row_chunks_.size(), [&](size_t cid, size_t /*wid*/) {
            std::array<double, 512> vz_lo{};
            std::array<double, 512> vz_hi{};
            apply_row_range(row_chunks_[cid], psi, out, vz_lo, vz_hi);
        });
    }

private:
    void apply_row_range(
        const RowChunk& ch,
        const Scalar* psi,
        Scalar* out,
        std::array<double, 512>& vz_lo,
        std::array<double, 512>& vz_hi
    ) const noexcept {
        const BlockData& blk = blocks_[static_cast<size_t>(ch.blk_idx)];
        const int32_t db = blk.db;
        const auto& st_a = masks_a_[static_cast<size_t>(blk.ka)];
        const Scalar* psi_blk = psi + blk.offset;
        Scalar* out_blk = out + blk.offset;

        const bool has_prev = (blk.prev_valid_idx >= 0) && !active_cut_a_xy_.empty();
        const bool has_next = (blk.next_valid_idx >= 0) && !active_cut_a_xy_.empty();
        const Scalar* psi_prev = has_prev ? (psi + blocks_[static_cast<size_t>(blk.prev_valid_idx)].offset) : nullptr;
        const Scalar* psi_next = has_next ? (psi + blocks_[static_cast<size_t>(blk.next_valid_idx)].offset) : nullptr;
        const int32_t db_prev = has_prev ? blocks_[static_cast<size_t>(blk.prev_valid_idx)].db : 0;
        const int32_t db_next = has_next ? blocks_[static_cast<size_t>(blk.next_valid_idx)].db : 0;
        const auto* lut_am1 = has_prev ? &lut_a_[static_cast<size_t>(blk.ka - 1)] : nullptr;
        const auto* lut_ap1 = has_next ? &lut_a_[static_cast<size_t>(blk.ka + 1)] : nullptr;

        const int n_lo = n_cut_b_lo_;
        const int n_hi = n_cut_b_hi_;
        const int sz_lo = 1 << n_lo;
        const int sz_hi = 1 << n_hi;
        double c_b_eff[18];

        for (int32_t ra = ch.ra_begin; ra < ch.ra_end; ++ra) {
            const uint32_t ma = st_a[static_cast<size_t>(ra)];
            Scalar* __restrict dst = out_blk + static_cast<int64_t>(ra) * db;
            const Scalar* __restrict psi_row = psi_blk + static_cast<int64_t>(ra) * db;
            const double da_val = blk.diag_a[static_cast<size_t>(ra)];

            // 1. Diagonal (H_A_diag + H_B_diag + O(1) L1-table cut_zz)
            if (n_cut_b_zz_ == 0) {
                const double* __restrict db_ptr = blk.diag_b.data();
                for (int32_t cb = 0; cb < db; ++cb) {
                    dst[cb] = (da_val + db_ptr[cb]) * psi_row[cb];
                }
            } else {
                for (int s = 0; s < n_cut_b_zz_; ++s) {
                    double acc = 0.0;
                    for (int ia = 0; ia < na_; ++ia) {
                        const double jz_val = j_cut_zz_mat_[static_cast<size_t>(ia * n_cut_b_zz_ + s)];
                        if (jz_val != 0.0) {
                            acc += ((ma >> static_cast<unsigned>(ia)) & 1U) ? (-0.5 * jz_val) : (+0.5 * jz_val);
                        }
                    }
                    c_b_eff[s] = acc;
                }
                // Build 2^n_lo and 2^n_hi tables (bit 0 -> +0.5*c, bit 1 -> -0.5*c)
                double base_lo = 0.0;
                for (int s = 0; s < n_lo; ++s) base_lo += 0.5 * c_b_eff[s];
                vz_lo[0] = base_lo;
                for (int s = 0; s < n_lo; ++s) {
                    const int bit = 1 << s;
                    const double delta = -c_b_eff[s];
                    for (int m = 0; m < bit; ++m) {
                        vz_lo[static_cast<size_t>(m | bit)] = vz_lo[static_cast<size_t>(m)] + delta;
                    }
                }
                if (n_hi == 0) {
                    const double* __restrict db_ptr = blk.diag_b.data();
                    const uint32_t* __restrict code_ptr = blk.cut_b_zz_code.data();
                    for (int32_t cb = 0; cb < db; ++cb) {
                        dst[cb] = (da_val + db_ptr[cb] + vz_lo[code_ptr[cb]]) * psi_row[cb];
                    }
                } else {
                    double base_hi = 0.0;
                    for (int s = 0; s < n_hi; ++s) base_hi += 0.5 * c_b_eff[9 + s];
                    vz_hi[0] = base_hi;
                    for (int s = 0; s < n_hi; ++s) {
                        const int bit = 1 << s;
                        const double delta = -c_b_eff[9 + s];
                        for (int m = 0; m < bit; ++m) {
                            vz_hi[static_cast<size_t>(m | bit)] = vz_hi[static_cast<size_t>(m)] + delta;
                        }
                    }
                    const double* __restrict db_ptr = blk.diag_b.data();
                    const uint32_t* __restrict code_ptr = blk.cut_b_zz_code.data();
                    (void)sz_lo;
                    (void)sz_hi;
                    for (int32_t cb = 0; cb < db; ++cb) {
                        const uint32_t cd = code_ptr[cb];
                        dst[cb] = (da_val + db_ptr[cb] + vz_lo[cd & 511U] + vz_hi[cd >> 9U]) * psi_row[cb];
                    }
                }
            }

            // 2. Intra-A off-diagonal CSR gather (contiguous length-db vector FMA!)
            const int32_t e_beg = blk.row_ptr_a[static_cast<size_t>(ra)];
            const int32_t e_end = blk.row_ptr_a[static_cast<size_t>(ra + 1)];
            for (int32_t e = e_beg; e < e_end; ++e) {
                const int32_t ca = blk.cols_a[static_cast<size_t>(e)];
                const Scalar va = blk.vals_a[static_cast<size_t>(e)];
                const Scalar* __restrict src_a = psi_blk + static_cast<int64_t>(ca) * db;
                for (int32_t cb = 0; cb < db; ++cb) {
                    dst[cb] += va * src_a[cb];
                }
            }

            // 3. Intra-B off-diagonal disjoint involution bond pairs
            for (const auto& bp : blk.bonds_b_xy) {
                const Scalar a10 = bp.amp_10;
                const Scalar a01 = bp.amp_01;
                const int32_t* __restrict p0 = bp.c0.data();
                const int32_t* __restrict p1 = bp.c1.data();
                const int32_t np = static_cast<int32_t>(bp.c0.size());
                for (int32_t k = 0; k < np; ++k) {
                    const int32_t c0 = p0[k];
                    const int32_t c1 = p1[k];
                    dst[c0] += a10 * psi_row[c1];
                    dst[c1] += a01 * psi_row[c0];
                }
            }

            // 4. Cut off-diagonal transitions from ka - 1 (where bra has bit(ia)==1) and ka + 1 (where bra has bit(ia)==0)
            if (has_prev || has_next) {
                for (int ia : active_cut_a_xy_) {
                    const uint32_t bit_a = uint32_t{1} << static_cast<unsigned>(ia);
                    const auto& nbrs = cut_by_ia_[static_cast<size_t>(ia)];
                    if ((ma & bit_a) != 0U) {
                        // bra has ia=1 (dn) -> came from ket in ka - 1 with ia=0 (up) via S_ia^- S_ib^+ (amp_mp)
                        if (!has_prev) continue;
                        const int32_t ra_up = (*lut_am1)[ma ^ bit_a];
                        if (ra_up < 0) continue;
                        const Scalar* __restrict src_up = psi_prev + static_cast<int64_t>(ra_up) * db_prev;
                        for (const auto& cn : nbrs) {
                            const auto& lm = blk.lower_b_from_km1[static_cast<size_t>(cn.ib_slot)];
                            const int32_t* __restrict cup = lm.col_up.data();
                            const int32_t* __restrict cdn = lm.col_dn.data();
                            const int32_t nt = static_cast<int32_t>(lm.col_up.size());
                            const Scalar amp = cn.amp_mp;
                            for (int32_t t = 0; t < nt; ++t) {
                                dst[cup[t]] += amp * src_up[cdn[t]];
                            }
                        }
                    } else {
                        // bra has ia=0 (up) -> came from ket in ka + 1 with ia=1 (dn) via S_ia^+ S_ib^- (amp_pm)
                        if (!has_next) continue;
                        const int32_t ra_dn = (*lut_ap1)[ma | bit_a];
                        if (ra_dn < 0) continue;
                        const Scalar* __restrict src_dn = psi_next + static_cast<int64_t>(ra_dn) * db_next;
                        for (const auto& cn : nbrs) {
                            const auto& lm = blk.lower_b_from_kp1[static_cast<size_t>(cn.ib_slot)];
                            const int32_t* __restrict cup = lm.col_up.data();
                            const int32_t* __restrict cdn = lm.col_dn.data();
                            const int32_t nt = static_cast<int32_t>(lm.col_up.size());
                            const Scalar amp = cn.amp_pm;
                            for (int32_t t = 0; t < nt; ++t) {
                                dst[cdn[t]] += amp * src_dn[cup[t]];
                            }
                        }
                    }
                }
            }
        }
    }

    int n_act_ = 0;
    int n_down_ = 0;
    int na_ = 0;
    int nb_ = 0;
    int64_t dim_ = 0;

    std::vector<int> active_cut_b_zz_;
    int n_cut_b_zz_ = 0;
    int n_cut_b_lo_ = 0;
    int n_cut_b_hi_ = 0;
    std::vector<double> j_cut_zz_mat_;

    std::vector<int> active_cut_a_xy_;
    std::vector<int> active_cut_b_xy_;
    std::vector<std::vector<CutNeighbor>> cut_by_ia_;

    std::vector<std::vector<uint32_t>> masks_a_;
    std::vector<std::vector<int32_t>> lut_a_;
    std::vector<std::vector<uint32_t>> masks_b_;
    std::vector<std::vector<int32_t>> lut_b_;

    std::vector<BlockData> blocks_;
    std::vector<RowChunk> row_chunks_;
};

// Parallel deterministic vector utilities over length `n`
template <typename Scalar>
void fill_random_unit_vector(std::vector<Scalar>& v, int64_t n, uint64_t seed, SectorThreadTeam& team) {
    v.resize(static_cast<size_t>(n));
    constexpr int64_t kChunk = 262144;
    const size_t n_ch = static_cast<size_t>((n + kChunk - 1) / kChunk);
    std::vector<double> part_n2(n_ch, 0.0);

    team.parallel_for_chunks(n_ch, [&](size_t cid, size_t /*wid*/) {
        const int64_t i0 = static_cast<int64_t>(cid) * kChunk;
        const int64_t i1 = std::min<int64_t>(n, i0 + kChunk);
        double loc = 0.0;
        if constexpr (std::is_same_v<Scalar, std::complex<double>>) {
            for (int64_t i = i0; i < i1; ++i) {
                auto [g0, g1] = stateless_normal_pair(seed, static_cast<uint64_t>(i));
                v[static_cast<size_t>(i)] = std::complex<double>(g0, g1);
                loc += g0 * g0 + g1 * g1;
            }
        } else {
            int64_t i = i0;
            for (; i + 1 < i1; i += 2) {
                auto [g0, g1] = stateless_normal_pair(seed, static_cast<uint64_t>(i >> 1));
                v[static_cast<size_t>(i)] = g0;
                v[static_cast<size_t>(i + 1)] = g1;
                loc += g0 * g0 + g1 * g1;
            }
            if (i < i1) {
                auto [g0, g1] = stateless_normal_pair(seed, static_cast<uint64_t>(i >> 1));
                const double val = (i & 1) ? g1 : g0;
                v[static_cast<size_t>(i)] = val;
                loc += val * val;
            }
        }
        part_n2[cid] = loc;
    });

    double n2 = 0.0;
    for (double x : part_n2) n2 += x;
    const double inv_nrm = 1.0 / std::max(1.0e-30, std::sqrt(n2));
    team.parallel_for_chunks(n_ch, [&](size_t cid, size_t /*wid*/) {
        const int64_t i0 = static_cast<int64_t>(cid) * kChunk;
        const int64_t i1 = std::min<int64_t>(n, i0 + kChunk);
        for (int64_t i = i0; i < i1; ++i) {
            v[static_cast<size_t>(i)] *= inv_nrm;
        }
    });
}

template <typename Scalar>
Scalar parallel_vdot(const Scalar* x, const Scalar* y, int64_t n, SectorThreadTeam& team) {
    if (team.num_workers() <= 1 || n < 65536) {
        Scalar s{};
        for (int64_t i = 0; i < n; ++i) s += conj_val(x[i]) * y[i];
        return s;
    }
    constexpr int64_t kChunk = 262144;
    const size_t n_ch = static_cast<size_t>((n + kChunk - 1) / kChunk);
    std::vector<Scalar> part(n_ch, Scalar{});
    team.parallel_for_chunks(n_ch, [&](size_t cid, size_t /*wid*/) {
        const int64_t i0 = static_cast<int64_t>(cid) * kChunk;
        const int64_t i1 = std::min<int64_t>(n, i0 + kChunk);
        Scalar loc{};
        for (int64_t i = i0; i < i1; ++i) loc += conj_val(x[i]) * y[i];
        part[cid] = loc;
    });
    Scalar tot{};
    for (const auto& p : part) tot += p;
    return tot;
}

template <typename Scalar>
double parallel_norm(const Scalar* x, int64_t n, SectorThreadTeam& team) {
    if (team.num_workers() <= 1 || n < 65536) {
        double s = 0.0;
        for (int64_t i = 0; i < n; ++i) s += norm2_val(x[i]);
        return std::sqrt(s);
    }
    constexpr int64_t kChunk = 262144;
    const size_t n_ch = static_cast<size_t>((n + kChunk - 1) / kChunk);
    std::vector<double> part(n_ch, 0.0);
    team.parallel_for_chunks(n_ch, [&](size_t cid, size_t /*wid*/) {
        const int64_t i0 = static_cast<int64_t>(cid) * kChunk;
        const int64_t i1 = std::min<int64_t>(n, i0 + kChunk);
        double loc = 0.0;
        for (int64_t i = i0; i < i1; ++i) loc += norm2_val(x[i]);
        part[cid] = loc;
    });
    double tot = 0.0;
    for (double p : part) tot += p;
    return std::sqrt(tot);
}

template <typename Scalar>
void parallel_axpy(Scalar alpha, const Scalar* x, Scalar* y, int64_t n, SectorThreadTeam& team) {
    if (team.num_workers() <= 1 || n < 65536) {
        for (int64_t i = 0; i < n; ++i) y[i] += alpha * x[i];
        return;
    }
    constexpr int64_t kChunk = 262144;
    const size_t n_ch = static_cast<size_t>((n + kChunk - 1) / kChunk);
    team.parallel_for_chunks(n_ch, [&](size_t cid, size_t /*wid*/) {
        const int64_t i0 = static_cast<int64_t>(cid) * kChunk;
        const int64_t i1 = std::min<int64_t>(n, i0 + kChunk);
        for (int64_t i = i0; i < i1; ++i) y[i] += alpha * x[i];
    });
}

template <typename Scalar>
void parallel_scale_copy(double scale, const Scalar* src, Scalar* dst, int64_t n, SectorThreadTeam& team) {
    if (team.num_workers() <= 1 || n < 65536) {
        for (int64_t i = 0; i < n; ++i) dst[i] = scale * src[i];
        return;
    }
    constexpr int64_t kChunk = 262144;
    const size_t n_ch = static_cast<size_t>((n + kChunk - 1) / kChunk);
    team.parallel_for_chunks(n_ch, [&](size_t cid, size_t /*wid*/) {
        const int64_t i0 = static_cast<int64_t>(cid) * kChunk;
        const int64_t i1 = std::min<int64_t>(n, i0 + kChunk);
        for (int64_t i = i0; i < i1; ++i) dst[i] = scale * src[i];
    });
}

inline void solve_tridiagonal_sym(
    const std::vector<double>& alphas,
    const std::vector<double>& betas,
    Eigen::VectorXd& evals_out,
    Eigen::MatrixXd& evecs_out
) {
    const int m = static_cast<int>(alphas.size());
    Eigen::MatrixXd t_mat = Eigen::MatrixXd::Zero(m, m);
    for (int i = 0; i < m; ++i) {
        t_mat(i, i) = alphas[static_cast<size_t>(i)];
        if (i + 1 < m) {
            const double b = betas[static_cast<size_t>(i)];
            t_mat(i, i + 1) = b;
            t_mat(i + 1, i) = b;
        }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(t_mat);
    evals_out = es.eigenvalues();
    evecs_out = es.eigenvectors();
}

// Cullum-Willoughby ghost-filtered lowest Ritz eigenvalues for 3-term Lanczos
inline Eigen::VectorXd filter_cullum_willoughby_evals(
    const std::vector<double>& alphas,
    const std::vector<double>& betas,
    const Eigen::VectorXd& evals,
    const Eigen::MatrixXd& evecs,
    int max_keep
) {
    const int m = static_cast<int>(alphas.size());
    if (m <= 2) return evals.head(std::min(m, max_keep));

    Eigen::MatrixXd t_sub = Eigen::MatrixXd::Zero(m - 1, m - 1);
    for (int i = 1; i < m; ++i) {
        t_sub(i - 1, i - 1) = alphas[static_cast<size_t>(i)];
        if (i + 1 < m) {
            const double b = betas[static_cast<size_t>(i)];
            t_sub(i - 1, i) = b;
            t_sub(i, i - 1) = b;
        }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es_sub(t_sub, Eigen::EigenvaluesOnly);
    const Eigen::VectorXd sub_ev = es_sub.eigenvalues();

    std::vector<double> kept;
    kept.reserve(static_cast<size_t>(std::min(m, max_keep)));
    for (int k = 0; k < m && static_cast<int>(kept.size()) < max_keep; ++k) {
        const double lam = evals(k);
        if (k == 0) {
            kept.push_back(lam);
            continue;
        }
        // Duplicate of an already accepted eigenvalue with tiny first-component weight -> ghost copy
        if (!kept.empty() && std::abs(lam - kept.back()) < 1.0e-8 && std::abs(evecs(0, k)) < 1.0e-5) {
            continue;
        }
        // Cullum-Willoughby test: spurious eigenvalue iff |u_{0,k}| is tiny AND lam matches T_{2..m}
        if (std::abs(evecs(0, k)) < 1.0e-7) {
            double min_d = std::numeric_limits<double>::infinity();
            for (int j = 0; j < sub_ev.size(); ++j) {
                min_d = std::min(min_d, std::abs(lam - sub_ev(j)));
            }
            if (min_d < 1.0e-8) continue;
        }
        kept.push_back(lam);
    }
    Eigen::VectorXd out(static_cast<Eigen::Index>(kept.size()));
    for (size_t i = 0; i < kept.size(); ++i) out(static_cast<Eigen::Index>(i)) = kept[i];
    return out;
}

template <typename Scalar>
void measure_sz_and_szz_from_state(
    const BipartiteU1SzOperator<Scalar>& op,
    const Scalar* gs,
    bool compute_local_sz,
    bool compute_szz,
    Eigen::VectorXd& local_sz_out,
    Eigen::MatrixXd& szz_out
) {
    const int n_act = op.n_act();
    const int na = op.na();
    const int nb = op.nb();
    if (compute_local_sz || compute_szz) {
        local_sz_out = Eigen::VectorXd::Zero(n_act);
    }
    if (compute_szz) {
        szz_out = Eigen::MatrixXd::Zero(n_act, n_act);
    }
    if (!compute_local_sz && !compute_szz) return;

    const auto& blocks = op.blocks();
    for (const auto& blk : blocks) {
        const auto& st_a = op.masks_a(blk.ka);
        const auto& st_b = op.masks_b(blk.kb);
        const int32_t da = blk.da;
        const int32_t db = blk.db;
        const Scalar* blk_ptr = gs + blk.offset;

        Eigen::VectorXd w_a = Eigen::VectorXd::Zero(da);
        Eigen::VectorXd w_b = Eigen::VectorXd::Zero(db);
        // S_A^z matrix (da x na) and S_B^z matrix (db x nb)
        Eigen::MatrixXd sza(da, na);
        for (int32_t ra = 0; ra < da; ++ra) {
            const uint32_t ma = st_a[static_cast<size_t>(ra)];
            for (int ia = 0; ia < na; ++ia) {
                sza(ra, ia) = ((ma >> static_cast<unsigned>(ia)) & 1U) ? -0.5 : +0.5;
            }
        }
        Eigen::MatrixXd szb(db, nb);
        for (int32_t cb = 0; cb < db; ++cb) {
            const uint32_t mb = st_b[static_cast<size_t>(cb)];
            for (int ib = 0; ib < nb; ++ib) {
                szb(cb, ib) = ((mb >> static_cast<unsigned>(ib)) & 1U) ? -0.5 : +0.5;
            }
        }

        if (!compute_szz) {
            for (int32_t ra = 0; ra < da; ++ra) {
                const Scalar* row_p = blk_ptr + static_cast<int64_t>(ra) * db;
                double row_sum = 0.0;
                for (int32_t cb = 0; cb < db; ++cb) {
                    const double p = norm2_val(row_p[cb]);
                    row_sum += p;
                    w_b(cb) += p;
                }
                w_a(ra) = row_sum;
            }
            if (na > 0) local_sz_out.head(na).noalias() += sza.transpose() * w_a;
            if (nb > 0) local_sz_out.tail(nb).noalias() += szb.transpose() * w_b;
        } else {
            // Stream over rows ra in chunks of <= 1024 to avoid allocating a full (da x db) double matrix!
            constexpr int32_t kRowTile = 1024;
            Eigen::MatrixXd cross_ab = Eigen::MatrixXd::Zero(na, nb);
            for (int32_t r0 = 0; r0 < da; r0 += kRowTile) {
                const int32_t r_cnt = std::min<int32_t>(kRowTile, da - r0);
                Eigen::MatrixXd p_tile(r_cnt, db);
                for (int32_t dr = 0; dr < r_cnt; ++dr) {
                    const Scalar* row_p = blk_ptr + static_cast<int64_t>(r0 + dr) * db;
                    double r_sum = 0.0;
                    for (int32_t cb = 0; cb < db; ++cb) {
                        const double p = norm2_val(row_p[cb]);
                        p_tile(dr, cb) = p;
                        r_sum += p;
                        w_b(cb) += p;
                    }
                    w_a(r0 + dr) = r_sum;
                }
                if (na > 0 && nb > 0) {
                    // (na x r_cnt) * ((r_cnt x db) * (db x nb)) => O(r_cnt * db * nb) FLOPs, tiny RAM!
                    Eigen::MatrixXd pb = p_tile * szb;
                    cross_ab.noalias() += sza.middleRows(r0, r_cnt).transpose() * pb;
                }
            }
            if (na > 0) {
                local_sz_out.head(na).noalias() += sza.transpose() * w_a;
                szz_out.topLeftCorner(na, na).noalias() += sza.transpose() * (w_a.asDiagonal() * sza);
            }
            if (nb > 0) {
                local_sz_out.tail(nb).noalias() += szb.transpose() * w_b;
                szz_out.bottomRightCorner(nb, nb).noalias() += szb.transpose() * (w_b.asDiagonal() * szb);
            }
            if (na > 0 && nb > 0) {
                szz_out.topRightCorner(na, nb).noalias() += cross_ab;
                szz_out.bottomLeftCorner(nb, na).noalias() += cross_ab.transpose();
            }
        }
    }
}

template <typename Scalar>
U1SzSectorResultCpp run_u1_sz_sector_typed(
    int n_act,
    int n_down,
    const std::vector<double>& hz_act,
    const std::vector<U1SzBondInputCpp>& bonds,
    int k_lowest,
    int max_iter,
    double tol,
    uint64_t seed,
    bool compute_local_sz,
    bool compute_szz,
    bool compute_variance,
    int64_t full_reorth_max_dim
) {
    const auto t_start = std::chrono::steady_clock::now();
    auto run_h = current_thread_run_handle();
    if (run_h) run_h->check_or_throw_stopped();

    BipartiteU1SzOperator<Scalar> op(n_act, n_down, hz_act, bonds);
    const int64_t dim = op.dim();
    const size_t hw = std::max<size_t>(1, static_cast<size_t>(std::thread::hardware_concurrency()));
    const size_t n_workers = (dim >= 8192) ? std::min<size_t>(hw, 24) : size_t{1};
    SectorThreadTeam team(n_workers);

    U1SzSectorResultCpp out;
    out.n_active = n_act;
    out.n_down = n_down;
    out.two_sz = n_act - 2 * n_down;
    out.sector_dimension = dim;

    const int n_want = std::max(1, k_lowest);
    const bool need_gs_for_gap = (n_want >= 2 && dim > 128);
    const bool need_state = compute_local_sz || compute_szz || compute_variance || need_gs_for_gap;
    std::vector<Scalar> gs_vec;

    if (dim == 1) {
        std::vector<Scalar> v1(1, make_amp<Scalar>(1.0, 0.0));
        std::vector<Scalar> w1(1, Scalar{});
        op.apply(v1.data(), w1.data(), team);
        const double e0 = real_val(w1[0]);
        out.energy = e0;
        out.energy_variance = 0.0;
        out.lanczos_iterations = 1;
        out.lowest_eigenvalues = Eigen::VectorXd::Constant(1, e0);
        gs_vec = std::move(v1);
    } else if (dim <= 128) {
        using DenseMat = std::conditional_t<
            std::is_same_v<Scalar, std::complex<double>>,
            Eigen::MatrixXcd,
            Eigen::MatrixXd
        >;
        DenseMat h_dense = DenseMat::Zero(dim, dim);
        std::vector<Scalar> ecol(static_cast<size_t>(dim), Scalar{});
        std::vector<Scalar> hcol(static_cast<size_t>(dim), Scalar{});
        for (int64_t c = 0; c < dim; ++c) {
            ecol[static_cast<size_t>(c)] = make_amp<Scalar>(1.0, 0.0);
            op.apply(ecol.data(), hcol.data(), team);
            for (int64_t r = 0; r < dim; ++r) {
                h_dense(r, c) = hcol[static_cast<size_t>(r)];
            }
            ecol[static_cast<size_t>(c)] = Scalar{};
        }
        h_dense = Scalar(0.5) * (h_dense + h_dense.adjoint().eval());
        Eigen::SelfAdjointEigenSolver<DenseMat> es(
            h_dense, need_state ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly
        );
        const int keep_n = static_cast<int>(std::min<int64_t>(dim, std::max(n_want, 8)));
        out.lowest_eigenvalues = es.eigenvalues().head(keep_n);
        out.energy = out.lowest_eigenvalues(0);
        out.energy_variance = 0.0;
        out.lanczos_iterations = static_cast<int>(dim);
        if (need_state) {
            gs_vec.resize(static_cast<size_t>(dim));
            for (int64_t i = 0; i < dim; ++i) {
                gs_vec[static_cast<size_t>(i)] = es.eigenvectors()(i, 0);
            }
        }
    } else if (dim <= full_reorth_max_dim) {
        // Full-reorthogonalized Lanczos (2-pass CGS)
        out.used_three_term_mode = false;
        const int n_steps = static_cast<int>(std::min<int64_t>(max_iter, dim));
        std::vector<std::vector<Scalar>> basis;
        basis.reserve(static_cast<size_t>(n_steps));
        std::vector<Scalar> v0;
        fill_random_unit_vector(v0, dim, seed, team);
        basis.push_back(std::move(v0));

        std::vector<Scalar> w(static_cast<size_t>(dim), Scalar{});
        std::vector<double> alphas;
        std::vector<double> betas;
        alphas.reserve(static_cast<size_t>(n_steps));
        betas.reserve(static_cast<size_t>(n_steps));

        op.apply(basis[0].data(), w.data(), team);
        const double a0 = real_val(parallel_vdot(basis[0].data(), w.data(), dim, team));
        alphas.push_back(a0);
        parallel_axpy(make_amp<Scalar>(-a0, 0.0), basis[0].data(), w.data(), dim, team);

        double prev_e0 = std::numeric_limits<double>::quiet_NaN();
        for (int step = 1; step < n_steps; ++step) {
            if (run_h && (step % 4 == 0)) run_h->check_or_throw_stopped();
            const double b_val = parallel_norm(w.data(), dim, team);
            if (b_val < 1.0e-14) break;
            std::vector<Scalar> v_nxt(static_cast<size_t>(dim));
            parallel_scale_copy(1.0 / b_val, w.data(), v_nxt.data(), dim, team);

            // Fused 2-pass Classical Gram-Schmidt (2 barriers total per step instead of 4 * basis.size()!)
            const size_t m_cur = basis.size();
            for (int pass = 0; pass < 2; ++pass) {
                std::vector<Scalar> ovs(m_cur, Scalar{});
                if (team.num_workers() <= 1 || dim < 65536) {
                    for (size_t j = 0; j < m_cur; ++j) {
                        const Scalar* bj = basis[j].data();
                        Scalar s{};
                        for (int64_t i = 0; i < dim; ++i) s += conj_val(bj[i]) * v_nxt[static_cast<size_t>(i)];
                        ovs[j] = s;
                    }
                    for (size_t j = 0; j < m_cur; ++j) {
                        const Scalar neg_ov = -ovs[j];
                        const Scalar* bj = basis[j].data();
                        for (int64_t i = 0; i < dim; ++i) v_nxt[static_cast<size_t>(i)] += neg_ov * bj[i];
                    }
                } else {
                    constexpr int64_t kGsChunk = 65536;
                    const size_t n_ch = static_cast<size_t>((dim + kGsChunk - 1) / kGsChunk);
                    std::vector<Scalar> part_ov(n_ch * m_cur, Scalar{});
                    team.parallel_for_chunks(n_ch, [&](size_t cid, size_t /*wid*/) {
                        const int64_t i0 = static_cast<int64_t>(cid) * kGsChunk;
                        const int64_t i1 = std::min<int64_t>(dim, i0 + kGsChunk);
                        for (size_t j = 0; j < m_cur; ++j) {
                            const Scalar* bj = basis[j].data();
                            Scalar loc{};
                            for (int64_t i = i0; i < i1; ++i) loc += conj_val(bj[i]) * v_nxt[static_cast<size_t>(i)];
                            part_ov[cid * m_cur + j] = loc;
                        }
                    });
                    for (size_t cid = 0; cid < n_ch; ++cid) {
                        for (size_t j = 0; j < m_cur; ++j) ovs[j] += part_ov[cid * m_cur + j];
                    }
                    team.parallel_for_chunks(n_ch, [&](size_t cid, size_t /*wid*/) {
                        const int64_t i0 = static_cast<int64_t>(cid) * kGsChunk;
                        const int64_t i1 = std::min<int64_t>(dim, i0 + kGsChunk);
                        for (size_t j = 0; j < m_cur; ++j) {
                            const Scalar neg_ov = -ovs[j];
                            const Scalar* bj = basis[j].data();
                            for (int64_t i = i0; i < i1; ++i) v_nxt[static_cast<size_t>(i)] += neg_ov * bj[i];
                        }
                    });
                }
            }
            const double nrm = parallel_norm(v_nxt.data(), dim, team);
            if (nrm < 1.0e-13) break;
            parallel_scale_copy(1.0 / nrm, v_nxt.data(), v_nxt.data(), dim, team);

            betas.push_back(b_val);
            basis.push_back(std::move(v_nxt));

            op.apply(basis.back().data(), w.data(), team);
            parallel_axpy(make_amp<Scalar>(-b_val, 0.0), basis[basis.size() - 2].data(), w.data(), dim, team);
            const double ak = real_val(parallel_vdot(basis.back().data(), w.data(), dim, team));
            alphas.push_back(ak);
            parallel_axpy(make_amp<Scalar>(-ak, 0.0), basis.back().data(), w.data(), dim, team);

            if (step >= std::max(16, 2 * n_want) && (step % 8 == 0)) {
                Eigen::VectorXd ev_chk;
                Eigen::MatrixXd ec_chk;
                solve_tridiagonal_sym(alphas, betas, ev_chk, ec_chk);
                const double cur_e0 = ev_chk(0);
                if (!std::isnan(prev_e0) && std::abs(cur_e0 - prev_e0) < tol) {
                    if (n_want <= 1 || (ev_chk.size() >= 2 && step >= 36)) {
                        break;
                    }
                }
                prev_e0 = cur_e0;
            }
        }

        Eigen::VectorXd evals;
        Eigen::MatrixXd evecs;
        solve_tridiagonal_sym(alphas, betas, evals, evecs);
        const int m_k = static_cast<int>(alphas.size());
        out.lanczos_iterations = m_k;
        out.lowest_eigenvalues = evals.head(std::min(m_k, std::max(n_want, 4)));
        out.energy = evals(0);

        const double b_end = parallel_norm(w.data(), dim, team);
        const double ritz_res = b_end * std::abs(evecs(m_k - 1, 0));
        out.energy_variance = ritz_res * ritz_res;

        if (need_state) {
            gs_vec.assign(static_cast<size_t>(dim), Scalar{});
            for (int k = 0; k < m_k; ++k) {
                const double c_k = evecs(k, 0);
                if (std::abs(c_k) > 1.0e-16) {
                    parallel_axpy(make_amp<Scalar>(c_k, 0.0), basis[static_cast<size_t>(k)].data(), gs_vec.data(), dim, team);
                }
            }
            const double gs_nrm = std::max(1.0e-15, parallel_norm(gs_vec.data(), dim, team));
            parallel_scale_copy(1.0 / gs_nrm, gs_vec.data(), gs_vec.data(), dim, team);

            if (compute_variance) {
                op.apply(gs_vec.data(), w.data(), team);
                parallel_axpy(make_amp<Scalar>(-out.energy, 0.0), gs_vec.data(), w.data(), dim, team);
                const double res = parallel_norm(w.data(), dim, team);
                out.energy_variance = res * res;
            }
        }
    } else {
        // Memory-Lean 2-Pass 3-Term Hermitian Lanczos (`only 3 vectors in RAM` during Pass 1!)
        out.used_three_term_mode = true;
        const int n_steps = static_cast<int>(std::min<int64_t>(max_iter, dim));
        std::vector<Scalar> v_prev(static_cast<size_t>(dim), Scalar{});
        std::vector<Scalar> v_cur;
        fill_random_unit_vector(v_cur, dim, seed, team);
        std::vector<Scalar> w(static_cast<size_t>(dim), Scalar{});

        std::vector<double> alphas;
        std::vector<double> betas;
        alphas.reserve(static_cast<size_t>(n_steps));
        betas.reserve(static_cast<size_t>(n_steps));

        op.apply(v_cur.data(), w.data(), team);
        const double a0 = real_val(parallel_vdot(v_cur.data(), w.data(), dim, team));
        alphas.push_back(a0);
        parallel_axpy(make_amp<Scalar>(-a0, 0.0), v_cur.data(), w.data(), dim, team);

        double prev_e0 = std::numeric_limits<double>::quiet_NaN();
        const double res_target = std::max(1.0e-7, std::sqrt(std::max(1.0e-15, tol)));

        for (int step = 1; step < n_steps; ++step) {
            if (run_h && (step % 2 == 0)) run_h->check_or_throw_stopped();
            const double b_val = parallel_norm(w.data(), dim, team);
            if (b_val < 1.0e-14) break;

            // Rotate buffers: v_prev <- v_cur, v_cur <- w / b_val
            std::swap(v_prev, v_cur);
            parallel_scale_copy(1.0 / b_val, w.data(), v_cur.data(), dim, team);
            betas.push_back(b_val);

            op.apply(v_cur.data(), w.data(), team);
            parallel_axpy(make_amp<Scalar>(-b_val, 0.0), v_prev.data(), w.data(), dim, team);
            const double ak = real_val(parallel_vdot(v_cur.data(), w.data(), dim, team));
            alphas.push_back(ak);
            parallel_axpy(make_amp<Scalar>(-ak, 0.0), v_cur.data(), w.data(), dim, team);

            if (step >= 20 && (step % 4 == 0)) {
                Eigen::VectorXd ev_chk;
                Eigen::MatrixXd ec_chk;
                solve_tridiagonal_sym(alphas, betas, ev_chk, ec_chk);
                const double cur_e0 = ev_chk(0);
                const double b_next = parallel_norm(w.data(), dim, team);
                const double ritz_res = b_next * std::abs(ec_chk(step, 0));
                if (run_h) {
                    run_h->publish_krylov_iter(
                        "u1_sz_3term_lanczos", dim, step, n_steps, cur_e0, static_cast<double>(n_act), ritz_res
                    );
                }
                if (!std::isnan(prev_e0) && std::abs(cur_e0 - prev_e0) < tol &&
                    (ritz_res <= res_target || (step >= 40 && ritz_res <= 1.0e-4))) {
                    break;
                }
                prev_e0 = cur_e0;
            }
        }

        Eigen::VectorXd evals;
        Eigen::MatrixXd evecs;
        solve_tridiagonal_sym(alphas, betas, evals, evecs);
        const int m_k = static_cast<int>(alphas.size());
        out.lanczos_iterations = m_k;
        out.energy = evals(0);
        out.lowest_eigenvalues = filter_cullum_willoughby_evals(
            alphas, betas, evals, evecs, std::max(n_want, 4)
        );
        const double b_end = parallel_norm(w.data(), dim, team);
        const double ritz_res = b_end * std::abs(evecs(m_k - 1, 0));
        out.energy_variance = ritz_res * ritz_res;
        if (need_state) {
            // Pass 2: replay deterministic 3-term recurrence from identical seed to accumulate gs_vec
            gs_vec.assign(static_cast<size_t>(dim), Scalar{});
            std::fill(v_prev.begin(), v_prev.end(), Scalar{});
            fill_random_unit_vector(v_cur, dim, seed, team);
            parallel_axpy(make_amp<Scalar>(evecs(0, 0), 0.0), v_cur.data(), gs_vec.data(), dim, team);

            for (int step = 0; step + 1 < m_k; ++step) {
                if (run_h && (step % 4 == 0)) run_h->check_or_throw_stopped();
                op.apply(v_cur.data(), w.data(), team);
                if (step > 0) {
                    parallel_axpy(
                        make_amp<Scalar>(-betas[static_cast<size_t>(step - 1)], 0.0),
                        v_prev.data(),
                        w.data(),
                        dim,
                        team
                    );
                }
                parallel_axpy(
                    make_amp<Scalar>(-alphas[static_cast<size_t>(step)], 0.0),
                    v_cur.data(),
                    w.data(),
                    dim,
                    team
                );
                const double b_step = betas[static_cast<size_t>(step)];
                std::swap(v_prev, v_cur);
                parallel_scale_copy(1.0 / b_step, w.data(), v_cur.data(), dim, team);
                const double c_next = evecs(step + 1, 0);
                if (std::abs(c_next) > 1.0e-16) {
                    parallel_axpy(make_amp<Scalar>(c_next, 0.0), v_cur.data(), gs_vec.data(), dim, team);
                }
            }
            // Free v_prev and v_cur before optional variance / observable pass
            std::vector<Scalar>().swap(v_prev);
            std::vector<Scalar>().swap(v_cur);

            const double gs_nrm = std::max(1.0e-15, parallel_norm(gs_vec.data(), dim, team));
            parallel_scale_copy(1.0 / gs_nrm, gs_vec.data(), gs_vec.data(), dim, team);

            if (compute_variance) {
                op.apply(gs_vec.data(), w.data(), team);
                const double e_rayleigh = real_val(parallel_vdot(gs_vec.data(), w.data(), dim, team));
                out.energy = e_rayleigh;
                parallel_axpy(make_amp<Scalar>(-e_rayleigh, 0.0), gs_vec.data(), w.data(), dim, team);
                const double res = parallel_norm(w.data(), dim, team);
                out.energy_variance = res * res;
            }
        }
    }

    // A single start vector can miss intra-sector ground-state degeneracy (or lose accuracy on the 2nd level
    // in 3-term mode without full reorthogonalization); run a dedicated 2nd Lanczos pass orthogonal to gs_vec.
    if (dim > 128 && n_want >= 2 && !gs_vec.empty()) {
        const int n_steps2 = static_cast<int>(std::min<int64_t>(max_iter, dim - 1));
        std::vector<Scalar> v_cur2;
        fill_random_unit_vector(v_cur2, dim, seed + 7919ULL, team);
        for (int pass = 0; pass < 2; ++pass) {
            const Scalar ov0 = parallel_vdot(gs_vec.data(), v_cur2.data(), dim, team);
            parallel_axpy(-ov0, gs_vec.data(), v_cur2.data(), dim, team);
        }
        const double vn0 = parallel_norm(v_cur2.data(), dim, team);
        if (vn0 > 1.0e-13) {
            parallel_scale_copy(1.0 / vn0, v_cur2.data(), v_cur2.data(), dim, team);
            std::vector<Scalar> w2(static_cast<size_t>(dim), Scalar{});
            std::vector<double> al2;
            std::vector<double> be2;
            al2.reserve(static_cast<size_t>(n_steps2));
            be2.reserve(static_cast<size_t>(n_steps2));
            const double res_target2 = std::max(1.0e-7, std::sqrt(std::max(1.0e-15, tol)));

            if (!out.used_three_term_mode) {
                std::vector<std::vector<Scalar>> basis2;
                basis2.reserve(static_cast<size_t>(n_steps2));
                basis2.push_back(std::move(v_cur2));

                op.apply(basis2[0].data(), w2.data(), team);
                const Scalar ov_w0 = parallel_vdot(gs_vec.data(), w2.data(), dim, team);
                parallel_axpy(-ov_w0, gs_vec.data(), w2.data(), dim, team);
                const double a20 = real_val(parallel_vdot(basis2[0].data(), w2.data(), dim, team));
                al2.push_back(a20);
                parallel_axpy(make_amp<Scalar>(-a20, 0.0), basis2[0].data(), w2.data(), dim, team);

                double prev_e1_o = std::numeric_limits<double>::quiet_NaN();
                for (int step = 1; step < n_steps2; ++step) {
                    if (run_h && (step % 4 == 0)) run_h->check_or_throw_stopped();
                    const double b2v = parallel_norm(w2.data(), dim, team);
                    if (b2v < 1.0e-14) break;
                    std::vector<Scalar> v_nxt2(static_cast<size_t>(dim));
                    parallel_scale_copy(1.0 / b2v, w2.data(), v_nxt2.data(), dim, team);

                    const size_t m_cur2 = 1 + basis2.size();
                    for (int pass = 0; pass < 2; ++pass) {
                        std::vector<Scalar> ovs(m_cur2, Scalar{});
                        if (team.num_workers() <= 1 || dim < 65536) {
                            for (size_t j = 0; j < m_cur2; ++j) {
                                const Scalar* bj = (j == 0) ? gs_vec.data() : basis2[j - 1].data();
                                Scalar s{};
                                for (int64_t i = 0; i < dim; ++i) s += conj_val(bj[i]) * v_nxt2[static_cast<size_t>(i)];
                                ovs[j] = s;
                            }
                            for (size_t j = 0; j < m_cur2; ++j) {
                                const Scalar neg_ov = -ovs[j];
                                const Scalar* bj = (j == 0) ? gs_vec.data() : basis2[j - 1].data();
                                for (int64_t i = 0; i < dim; ++i) v_nxt2[static_cast<size_t>(i)] += neg_ov * bj[i];
                            }
                        } else {
                            constexpr int64_t kGsChunk = 65536;
                            const size_t n_ch = static_cast<size_t>((dim + kGsChunk - 1) / kGsChunk);
                            std::vector<Scalar> part_ov(n_ch * m_cur2, Scalar{});
                            team.parallel_for_chunks(n_ch, [&](size_t cid, size_t /*wid*/) {
                                const int64_t i0 = static_cast<int64_t>(cid) * kGsChunk;
                                const int64_t i1 = std::min<int64_t>(dim, i0 + kGsChunk);
                                for (size_t j = 0; j < m_cur2; ++j) {
                                    const Scalar* bj = (j == 0) ? gs_vec.data() : basis2[j - 1].data();
                                    Scalar loc{};
                                    for (int64_t i = i0; i < i1; ++i) loc += conj_val(bj[i]) * v_nxt2[static_cast<size_t>(i)];
                                    part_ov[cid * m_cur2 + j] = loc;
                                }
                            });
                            for (size_t cid = 0; cid < n_ch; ++cid) {
                                for (size_t j = 0; j < m_cur2; ++j) ovs[j] += part_ov[cid * m_cur2 + j];
                            }
                            team.parallel_for_chunks(n_ch, [&](size_t cid, size_t /*wid*/) {
                                const int64_t i0 = static_cast<int64_t>(cid) * kGsChunk;
                                const int64_t i1 = std::min<int64_t>(dim, i0 + kGsChunk);
                                for (size_t j = 0; j < m_cur2; ++j) {
                                    const Scalar neg_ov = -ovs[j];
                                    const Scalar* bj = (j == 0) ? gs_vec.data() : basis2[j - 1].data();
                                    for (int64_t i = i0; i < i1; ++i) v_nxt2[static_cast<size_t>(i)] += neg_ov * bj[i];
                                }
                            });
                        }
                    }
                    const double nrm2 = parallel_norm(v_nxt2.data(), dim, team);
                    if (nrm2 < 1.0e-13) break;
                    parallel_scale_copy(1.0 / nrm2, v_nxt2.data(), v_nxt2.data(), dim, team);

                    be2.push_back(b2v);
                    basis2.push_back(std::move(v_nxt2));

                    op.apply(basis2.back().data(), w2.data(), team);
                    parallel_axpy(make_amp<Scalar>(-b2v, 0.0), basis2[basis2.size() - 2].data(), w2.data(), dim, team);
                    const Scalar ov_s = parallel_vdot(gs_vec.data(), w2.data(), dim, team);
                    parallel_axpy(-ov_s, gs_vec.data(), w2.data(), dim, team);
                    const double a2k = real_val(parallel_vdot(basis2.back().data(), w2.data(), dim, team));
                    al2.push_back(a2k);
                    parallel_axpy(make_amp<Scalar>(-a2k, 0.0), basis2.back().data(), w2.data(), dim, team);

                    if (step >= 16 && (step % 8 == 0)) {
                        Eigen::VectorXd ev2_chk;
                        Eigen::MatrixXd ec2_chk;
                        solve_tridiagonal_sym(al2, be2, ev2_chk, ec2_chk);
                        const double cur_e1 = ev2_chk(0);
                        const double b_n2 = parallel_norm(w2.data(), dim, team);
                        const double rr2 = b_n2 * std::abs(ec2_chk(step, 0));
                        if (!std::isnan(prev_e1_o) && std::abs(cur_e1 - prev_e1_o) < tol && rr2 <= res_target2) {
                            break;
                        }
                        prev_e1_o = cur_e1;
                    }
                }
            } else {
                std::vector<Scalar> v_prev2(static_cast<size_t>(dim), Scalar{});
                op.apply(v_cur2.data(), w2.data(), team);
                const Scalar ov_w0 = parallel_vdot(gs_vec.data(), w2.data(), dim, team);
                parallel_axpy(-ov_w0, gs_vec.data(), w2.data(), dim, team);
                const double a20 = real_val(parallel_vdot(v_cur2.data(), w2.data(), dim, team));
                al2.push_back(a20);
                parallel_axpy(make_amp<Scalar>(-a20, 0.0), v_cur2.data(), w2.data(), dim, team);
                const Scalar ov_w0c = parallel_vdot(gs_vec.data(), w2.data(), dim, team);
                parallel_axpy(-ov_w0c, gs_vec.data(), w2.data(), dim, team);

                double prev_e1_o = std::numeric_limits<double>::quiet_NaN();
                for (int step = 1; step < n_steps2; ++step) {
                    if (run_h && (step % 2 == 0)) run_h->check_or_throw_stopped();
                    const double b2v = parallel_norm(w2.data(), dim, team);
                    if (b2v < 1.0e-14) break;
                    std::swap(v_prev2, v_cur2);
                    parallel_scale_copy(1.0 / b2v, w2.data(), v_cur2.data(), dim, team);
                    be2.push_back(b2v);

                    op.apply(v_cur2.data(), w2.data(), team);
                    parallel_axpy(make_amp<Scalar>(-b2v, 0.0), v_prev2.data(), w2.data(), dim, team);
                    const Scalar ov_s = parallel_vdot(gs_vec.data(), w2.data(), dim, team);
                    parallel_axpy(-ov_s, gs_vec.data(), w2.data(), dim, team);
                    const double a2k = real_val(parallel_vdot(v_cur2.data(), w2.data(), dim, team));
                    al2.push_back(a2k);
                    parallel_axpy(make_amp<Scalar>(-a2k, 0.0), v_cur2.data(), w2.data(), dim, team);
                    const Scalar ov_sc = parallel_vdot(gs_vec.data(), w2.data(), dim, team);
                    parallel_axpy(-ov_sc, gs_vec.data(), w2.data(), dim, team);

                    if (step >= 20 && (step % 4 == 0)) {
                        Eigen::VectorXd ev2_chk;
                        Eigen::MatrixXd ec2_chk;
                        solve_tridiagonal_sym(al2, be2, ev2_chk, ec2_chk);
                        const double cur_e1 = ev2_chk(0);
                        const double b_n2 = parallel_norm(w2.data(), dim, team);
                        const double rr2 = b_n2 * std::abs(ec2_chk(step, 0));
                        if (!std::isnan(prev_e1_o) && std::abs(cur_e1 - prev_e1_o) < tol &&
                            (rr2 <= res_target2 || (step >= 40 && rr2 <= 1.0e-4))) {
                            break;
                        }
                        prev_e1_o = cur_e1;
                    }
                }
            }

            Eigen::VectorXd ev2;
            Eigen::MatrixXd ec2;
            solve_tridiagonal_sym(al2, be2, ev2, ec2);
            const double e1_orth = std::max(out.energy, ev2(0));
            if (out.lowest_eigenvalues.size() < 2) {
                Eigen::VectorXd tmp_ev(2);
                tmp_ev(0) = out.energy;
                tmp_ev(1) = e1_orth;
                out.lowest_eigenvalues = tmp_ev;
            } else {
                out.lowest_eigenvalues(0) = out.energy;
                out.lowest_eigenvalues(1) = e1_orth;
            }
        }
    }

    if ((compute_local_sz || compute_szz) && !gs_vec.empty()) {
        measure_sz_and_szz_from_state(
            op, gs_vec.data(), compute_local_sz, compute_szz, out.local_sz_active, out.szz_matrix_active
        );
        out.has_local_sz = true;
        out.has_szz_matrix = compute_szz;
    }

    const auto t_end = std::chrono::steady_clock::now();
    out.elapsed_s = std::chrono::duration<double>(t_end - t_start).count();
    return out;
}

}  // namespace detail_plateaus

inline U1SzSectorResultCpp u1_sz_sector_lanczos_cpp(
    int n_act,
    int n_down,
    const std::vector<double>& hz_act,
    const std::vector<U1SzBondInputCpp>& bonds,
    int k_lowest = 1,
    int max_iter = 180,
    double tol = 1.0e-12,
    uint64_t seed = 42,
    bool compute_local_sz = true,
    bool compute_szz = false,
    bool compute_variance = true,
    int64_t full_reorth_max_dim = 65536
) {
    bool has_dz = false;
    for (const auto& b : bonds) {
        if (std::abs(b.dz) > 1.0e-15) {
            has_dz = true;
            break;
        }
    }
    if (has_dz) {
        return detail_plateaus::run_u1_sz_sector_typed<std::complex<double>>(
            n_act, n_down, hz_act, bonds, k_lowest, max_iter, tol, seed,
            compute_local_sz, compute_szz, compute_variance, full_reorth_max_dim
        );
    }
    return detail_plateaus::run_u1_sz_sector_typed<double>(
        n_act, n_down, hz_act, bonds, k_lowest, max_iter, tol, seed,
        compute_local_sz, compute_szz, compute_variance, full_reorth_max_dim
    );
}

}  // namespace equipoise
