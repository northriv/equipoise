// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// flex_eigen.hpp — C++20 + Eigen + kamestm/kamepoolalloc engine for multi-orbital 2D/3D
// Self-Consistent Fluctuation-Exchange (FLEX) Normal State, Dynamic Linearized Gap Equation
// (Arnoldi), and Cooperative Lock-Free STM Parameter Continuation (`scan_flex_parameter_stm_cpp`):
//   - 2D `(n1, n2, 1)` and 3D `(n1, n2, n3)` Brillouin-zone meshes (`M` Wannier orbitals, `P`
//     pair-basis states, `q`-independent or `q`-dependent `U^s(q)`, `U^c(q)`).
//   - Portable O(N log N) Cooley-Tukey radix-2 + Bluestein chirp-z 1D/3D FFT plans (exact for any
//     composite or prime mesh dimension without external FFTW dependencies).
//   - Streaming pair-chunked `(r, tau)` bubble and self-energy evaluation backed by 64-byte-aligned
//     `kamepoolalloc` buffers (`KameComplexBuf`) + positive-bosonic-frequency Hermiticity reduction
//     (`X0(q, -i W_m) = X0(q, +i W_m)^dagger`, halving `P x P` linear solves and reducing peak RAM).
//   - Exact analytic `c1 / (i W_m)` bosonic jump tail subtraction and Nyquist Hermiticity projection
//     preserving `Sigma(-i w_n) = Sigma(i w_n)^dagger` and Cooper-channel Pauli symmetry across the
//     entire Matsubara grid.
//   - Optional Pulay/DIIS fixed-point acceleration with automatic Stoner-safe linear fallback.
//   - Lock-free `kamestm` (`CampsFieldStmNode` + `PooledFlexSigmaSlab`) work-stealing multi-point
//     parameter / temperature / doping continuation with O(1) wait-free neighbor warm-starting.
#pragma once

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <atomic>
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

namespace flex_detail {

constexpr double kPi = 3.141592653589793238462643383279502884;
using cd = std::complex<double>;
using RowMatXcd = Eigen::Matrix<cd, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

// 64-byte-aligned complex128 buffer backed directly by kamepoolalloc's lock-free slabs.
class KameComplexBuf {
public:
    KameComplexBuf() noexcept = default;
    explicit KameComplexBuf(std::size_t n, bool zero_init = false) {
        resize(n, zero_init);
    }
    ~KameComplexBuf() {
        reset();
    }
    KameComplexBuf(const KameComplexBuf&) = delete;
    KameComplexBuf& operator=(const KameComplexBuf&) = delete;

    KameComplexBuf(KameComplexBuf&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), cap_(other.cap_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.cap_ = 0;
    }
    KameComplexBuf& operator=(KameComplexBuf&& other) noexcept {
        if (this != &other) {
            reset();
            ptr_ = other.ptr_;
            size_ = other.size_;
            cap_ = other.cap_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.cap_ = 0;
        }
        return *this;
    }

    void reset() noexcept {
        if (ptr_) {
            kame_pool_free(ptr_);
            ptr_ = nullptr;
        }
        size_ = 0;
        cap_ = 0;
    }

    void resize(std::size_t n, bool zero_init = false) {
        if (n > cap_) {
            if (ptr_) {
                kame_pool_free(ptr_);
                ptr_ = nullptr;
            }
            const std::size_t alloc_elems = std::max<std::size_t>(1, n);
            void* mem = kame_pool_aligned_alloc(64, alloc_elems * sizeof(cd));
            if (!mem) throw std::bad_alloc();
            ptr_ = static_cast<cd*>(mem);
            cap_ = alloc_elems;
        }
        size_ = n;
        if (zero_init && size_ > 0) {
            std::fill_n(ptr_, size_, cd(0.0, 0.0));
        }
    }

    void set_zero() noexcept {
        if (ptr_ && size_ > 0) {
            std::fill_n(ptr_, size_, cd(0.0, 0.0));
        }
    }

    cd* data() noexcept { return ptr_; }
    const cd* data() const noexcept { return ptr_; }
    std::size_t size() const noexcept { return size_; }
    cd& operator[](std::size_t i) noexcept { return ptr_[i]; }
    const cd& operator[](std::size_t i) const noexcept { return ptr_[i]; }

private:
    cd* ptr_ = nullptr;
    std::size_t size_ = 0;
    std::size_t cap_ = 0;
};

// Intrusive refcounted kamepoolalloc slab holding a full self-energy array Sigma(w, k, a, b)
// inside kamestm transactional nodes for O(1) wait-free Snapshot reads across workers.
struct PooledFlexSigmaSlab : public atomic_countable, public KamePooledObject {
    std::size_t size = 0;
    cd* data_ptr = nullptr;

    explicit PooledFlexSigmaSlab(std::size_t n_elems, const cd* src = nullptr) : size(n_elems) {
        const std::size_t bytes = std::max<std::size_t>(1, n_elems) * sizeof(cd);
        void* mem = kame_pool_aligned_alloc(64, bytes);
        if (!mem) throw std::bad_alloc();
        data_ptr = static_cast<cd*>(mem);
        if (src && n_elems > 0) {
            std::memcpy(data_ptr, src, n_elems * sizeof(cd));
        } else if (n_elems > 0) {
            std::fill_n(data_ptr, n_elems, cd(0.0, 0.0));
        }
    }

    ~PooledFlexSigmaSlab() {
        if (data_ptr) {
            kame_pool_free(data_ptr);
            data_ptr = nullptr;
        }
    }

    PooledFlexSigmaSlab(const PooledFlexSigmaSlab&) = delete;
    PooledFlexSigmaSlab& operator=(const PooledFlexSigmaSlab&) = delete;
};

inline int& flex_parallel_depth_slot() noexcept {
    thread_local int depth = 0;
    return depth;
}

struct FlexParallelDepthGuard {
    bool active = false;
    explicit FlexParallelDepthGuard(bool enable = true) noexcept : active(enable) {
        if (active) ++flex_parallel_depth_slot();
    }
    ~FlexParallelDepthGuard() {
        if (active) --flex_parallel_depth_slot();
    }
    FlexParallelDepthGuard(const FlexParallelDepthGuard&) = delete;
    FlexParallelDepthGuard& operator=(const FlexParallelDepthGuard&) = delete;
};

// Zero-spawn persistent-pool parallel loop with once-per-worker thread-local state initialization
// and automatic StmRunHandleCpp::WorkerPoolGuard / nesting-guard propagation.
template <typename InitFn, typename StepFn>
inline void parallel_for_workers(std::size_t count, InitFn&& init_worker, StepFn&& step_fn) {
    if (count == 0) return;
    const std::size_t hw = static_cast<std::size_t>(effective_worker_threads());
    if (count == 1 || hw <= 1 || flex_parallel_depth_slot() > 0 || tls_parallel_nesting_depth() > 0) {
        auto state = init_worker();
        for (std::size_t idx = 0; idx < count; ++idx) {
            if (tls_stop_requested()) break;
            invoke_worker_body(step_fn, idx, state);
        }
        return;
    }
    auto parent_run = current_thread_run_handle();
    StmRunHandleCpp* parent_ptr = parent_run.get();
    const std::size_t n_workers = std::min<std::size_t>(count, hw);
    std::atomic<std::size_t> next_idx{0};
    PersistentChunkWorkerPool::instance().run_chunks(
        n_workers,
        1,
        static_cast<int64_t>(n_workers),
        2,
        [&](std::size_t, std::size_t, std::size_t, std::size_t) {
            FlexParallelDepthGuard d_guard(true);
            auto tls = init_worker();
            while (true) {
                if (parent_ptr && parent_ptr->stop_requested()) break;
                const std::size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (idx >= count) break;
                invoke_worker_body(step_fn, idx, tls);
            }
        }
    );
}

// Persistent chunked parallel loop respecting both FLEX and global concurrency nesting guards.
template <typename ChunkFn>
inline std::size_t parallel_for_chunks_flex(
    std::size_t count,
    std::size_t min_items_per_worker,
    int64_t total_work_units,
    int64_t min_work_to_parallelize,
    ChunkFn&& chunk_fn
) {
    if (count == 0) return 0;
    if (flex_parallel_depth_slot() > 0 || tls_parallel_nesting_depth() > 0 ||
        effective_worker_threads() <= 1 || total_work_units < min_work_to_parallelize) {
        invoke_chunk_body(chunk_fn, 0, count, 0, 1);
        return 1;
    }
    return PersistentChunkWorkerPool::instance().run_chunks(
        count,
        min_items_per_worker,
        total_work_units,
        min_work_to_parallelize,
        [&](std::size_t lo, std::size_t hi, std::size_t w_idx, std::size_t n_w) {
            FlexParallelDepthGuard d_guard(true);
            invoke_chunk_body(chunk_fn, lo, hi, w_idx, n_w);
        }
    );
}

// Bit-identical parallel max-norm residual `(max_i |a[i] - b[i]|, max_i |a[i]|)` with explicit NaN/Inf propagation.
inline std::pair<double, double> max_diff_norm_parallel_(const cd* a, const cd* b, std::size_t n) {
    std::array<double, 32> loc_diff{};
    std::array<double, 32> loc_new{};
    const std::size_t nw = parallel_for_chunks_flex(
        n,
        4096,
        static_cast<int64_t>(n),
        16384,
        [&](std::size_t lo, std::size_t hi, std::size_t w_idx, std::size_t) {
            double md = 0.0;
            double mn = 0.0;
            for (std::size_t i = lo; i < hi; ++i) {
                const double d = std::abs(a[i] - b[i]);
                const double v = std::abs(a[i]);
                if (!std::isfinite(d) || !std::isfinite(v)) {
                    md = std::numeric_limits<double>::quiet_NaN();
                    mn = std::numeric_limits<double>::quiet_NaN();
                    break;
                }
                if (d > md) md = d;
                if (v > mn) mn = v;
            }
            loc_diff[w_idx] = md;
            loc_new[w_idx] = mn;
        }
    );
    double max_diff = 0.0;
    double max_new = 0.0;
    for (std::size_t w = 0; w < nw; ++w) {
        if (!std::isfinite(loc_diff[w]) || !std::isfinite(loc_new[w])) {
            const double qnan = std::numeric_limits<double>::quiet_NaN();
            return {qnan, qnan};
        }
        if (loc_diff[w] > max_diff) max_diff = loc_diff[w];
        if (loc_new[w] > max_new) max_new = loc_new[w];
    }
    return {max_diff, max_new};
}

// Precomputed 1D DFT/FFT plan supporting arbitrary N >= 1 in O(N log N) via
// in-place radix-2 Cooley-Tukey (when N is a power of 2) or Bluestein chirp-z.
class FlexFft1DPlan {
public:
    FlexFft1DPlan() = default;
    explicit FlexFft1DPlan(int n) : n_(n) {
        if (n_ < 1) throw std::invalid_argument("FlexFft1DPlan requires n >= 1");
        if (n_ == 1) {
            pow2_ = true;
            l_ = 1;
            return;
        }
        pow2_ = ((n_ & (n_ - 1)) == 0);
        l_ = pow2_ ? n_ : next_pow2_(2 * n_ - 1);
        init_radix2_tables_(l_, bitrev_, roots_);
        if (!pow2_) {
            chirp_fwd_.resize(static_cast<std::size_t>(n_));
            for (int m = 0; m < n_; ++m) {
                const int64_t m2_mod = (static_cast<int64_t>(m) * static_cast<int64_t>(m)) % static_cast<int64_t>(2 * n_);
                const double ang = -kPi * static_cast<double>(m2_mod) / static_cast<double>(n_);
                chirp_fwd_[static_cast<std::size_t>(m)] = cd(std::cos(ang), std::sin(ang));
            }
            b_hat_fwd_.assign(static_cast<std::size_t>(l_), cd(0.0, 0.0));
            b_hat_fwd_[0] = std::conj(chirp_fwd_[0]);
            for (int m = 1; m < n_; ++m) {
                const cd val = std::conj(chirp_fwd_[static_cast<std::size_t>(m)]);
                b_hat_fwd_[static_cast<std::size_t>(m)] = val;
                b_hat_fwd_[static_cast<std::size_t>(l_ - m)] = val;
            }
            radix2_exec_(b_hat_fwd_.data(), l_, bitrev_, roots_, false);
        }
    }

    int n() const noexcept { return n_; }
    std::size_t scratch_len() const noexcept { return pow2_ ? 0 : static_cast<std::size_t>(l_); }

    void exec(cd* x, bool inverse, cd* scratch) const noexcept {
        if (n_ <= 1) return;
        if (pow2_) {
            radix2_exec_(x, n_, bitrev_, roots_, inverse);
            return;
        }
        for (int j = 0; j < n_; ++j) {
            const cd xj = inverse ? std::conj(x[j]) : x[j];
            scratch[j] = xj * chirp_fwd_[static_cast<std::size_t>(j)];
        }
        std::fill(scratch + n_, scratch + l_, cd(0.0, 0.0));
        radix2_exec_(scratch, l_, bitrev_, roots_, false);
        for (int q = 0; q < l_; ++q) {
            scratch[q] *= b_hat_fwd_[static_cast<std::size_t>(q)];
        }
        radix2_exec_(scratch, l_, bitrev_, roots_, true);
        const double inv_n = 1.0 / static_cast<double>(n_);
        for (int k = 0; k < n_; ++k) {
            const cd yk = scratch[k] * chirp_fwd_[static_cast<std::size_t>(k)];
            x[k] = inverse ? (std::conj(yk) * inv_n) : yk;
        }
    }

private:
    static int next_pow2_(int m) noexcept {
        int p = 1;
        while (p < m) p <<= 1;
        return p;
    }

    static void init_radix2_tables_(int m, std::vector<int>& bitrev, std::vector<cd>& roots) {
        int lg = 0;
        while ((1 << lg) < m) ++lg;
        bitrev.resize(static_cast<std::size_t>(m));
        for (int i = 0; i < m; ++i) {
            int r = 0;
            for (int b = 0; b < lg; ++b) {
                if ((i >> b) & 1) r |= (1 << (lg - 1 - b));
            }
            bitrev[static_cast<std::size_t>(i)] = r;
        }
        roots.resize(static_cast<std::size_t>(m / 2));
        for (int k = 0; k < m / 2; ++k) {
            const double ang = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(m);
            roots[static_cast<std::size_t>(k)] = cd(std::cos(ang), std::sin(ang));
        }
    }

    static void radix2_exec_(
        cd* buf,
        int m,
        const std::vector<int>& bitrev,
        const std::vector<cd>& roots,
        bool inverse
    ) noexcept {
        for (int i = 0; i < m; ++i) {
            const int j = bitrev[static_cast<std::size_t>(i)];
            if (i < j) std::swap(buf[i], buf[j]);
        }
        for (int len = 2; len <= m; len <<= 1) {
            const int half = len >> 1;
            const int step = m / len;
            for (int base = 0; base < m; base += len) {
                for (int j = 0; j < half; ++j) {
                    cd w = roots[static_cast<std::size_t>(j * step)];
                    if (inverse) w = std::conj(w);
                    const cd u = buf[base + j];
                    const cd v = w * buf[base + j + half];
                    buf[base + j] = u + v;
                    buf[base + j + half] = u - v;
                }
            }
        }
        if (inverse) {
            const double inv_m = 1.0 / static_cast<double>(m);
            for (int i = 0; i < m; ++i) buf[i] *= inv_m;
        }
    }

    int n_ = 1;
    int l_ = 1;
    bool pow2_ = true;
    std::vector<int> bitrev_;
    std::vector<cd> roots_;
    std::vector<cd> chirp_fwd_;
    std::vector<cd> b_hat_fwd_;
};

// Precomputed 3D spatial FFT plan on C-order (n1, n2, n3) grids (`n3 = 1` for 2D lattices).
class FlexFft3DPlan {
public:
    FlexFft3DPlan(int n1, int n2, int n3)
        : n1_(n1), n2_(n2), n3_(n3), nk_(n1 * n2 * n3), p1_(n1), p2_(n2), p3_(n3) {
        if (n1_ < 1 || n2_ < 1 || n3_ < 1) {
            throw std::invalid_argument("FlexFft3DPlan requires positive mesh dimensions");
        }
        minus_idx_.resize(static_cast<std::size_t>(nk_));
        for (int i1 = 0; i1 < n1_; ++i1) {
            const int m1 = (n1_ - i1) % n1_;
            for (int i2 = 0; i2 < n2_; ++i2) {
                const int m2 = (n2_ - i2) % n2_;
                for (int i3 = 0; i3 < n3_; ++i3) {
                    const int m3 = (n3_ - i3) % n3_;
                    const int idx = (i1 * n2_ + i2) * n3_ + i3;
                    minus_idx_[static_cast<std::size_t>(idx)] = (m1 * n2_ + m2) * n3_ + m3;
                }
            }
        }
    }

    int n1() const noexcept { return n1_; }
    int n2() const noexcept { return n2_; }
    int n3() const noexcept { return n3_; }
    int nk() const noexcept { return nk_; }
    int minus_index(int ik) const noexcept { return minus_idx_[static_cast<std::size_t>(ik)]; }

    std::size_t scratch_len() const noexcept {
        const std::size_t max_line = static_cast<std::size_t>(std::max({n1_, n2_, n3_}));
        const std::size_t max_plan = std::max({p1_.scratch_len(), p2_.scratch_len(), p3_.scratch_len()});
        return max_line + max_plan;
    }

    // In-place 3D FFT (`inverse = false`: sum exp(-2 pi i k.r); `inverse = true`: (1/Nk) sum exp(+2 pi i k.r)).
    void exec(cd* grid, bool inverse, cd* scratch) const noexcept {
        if (nk_ <= 1) return;
        cd* line = scratch;
        cd* sub = scratch + std::max({n1_, n2_, n3_});

        if (n3_ > 1) {
            const int n12 = n1_ * n2_;
            for (int i12 = 0; i12 < n12; ++i12) {
                p3_.exec(grid + static_cast<std::size_t>(i12 * n3_), inverse, sub);
            }
        }
        if (n2_ > 1) {
            if (n3_ == 1) {
                for (int i1 = 0; i1 < n1_; ++i1) {
                    p2_.exec(grid + static_cast<std::size_t>(i1 * n2_), inverse, sub);
                }
            } else {
                for (int i1 = 0; i1 < n1_; ++i1) {
                    for (int i3 = 0; i3 < n3_; ++i3) {
                        for (int i2 = 0; i2 < n2_; ++i2) {
                            line[i2] = grid[(i1 * n2_ + i2) * n3_ + i3];
                        }
                        p2_.exec(line, inverse, sub);
                        for (int i2 = 0; i2 < n2_; ++i2) {
                            grid[(i1 * n2_ + i2) * n3_ + i3] = line[i2];
                        }
                    }
                }
            }
        }
        if (n1_ > 1) {
            const int n23 = n2_ * n3_;
            for (int rem = 0; rem < n23; ++rem) {
                for (int i1 = 0; i1 < n1_; ++i1) {
                    line[i1] = grid[i1 * n23 + rem];
                }
                p1_.exec(line, inverse, sub);
                for (int i1 = 0; i1 < n1_; ++i1) {
                    grid[i1 * n23 + rem] = line[i1];
                }
            }
        }
    }

private:
    int n1_ = 1;
    int n2_ = 1;
    int n3_ = 1;
    int nk_ = 1;
    FlexFft1DPlan p1_;
    FlexFft1DPlan p2_;
    FlexFft1DPlan p3_;
    std::vector<int> minus_idx_;
};

// Precomputed Matsubara / imaginary-time grid matching `fluctuation_flex._Grid` bit-for-bit.
struct FlexTimeGridCpp {
    double kT = 0.1;
    double beta = 10.0;
    int n_freq = 64;
    int n_tau = 128;
    double dtau = 10.0 / 128.0;

    std::vector<double> omegas;      // [2N]: (2*(l - N) + 1) * pi * kT
    std::vector<double> taus;        // [2N + 1]: beta * j / n_tau
    std::vector<cd> phase;           // [2N]: exp(i * pi * (n_tau - 1) * j / n_tau)
    std::vector<double> w_ferm;      // [2N]: 2*(1 - cos(theta)) / theta^2
    std::vector<cd> a_ferm;          // [2N]: (1 + i*theta - exp(i*theta)) / theta^2
    std::vector<double> w_bos;       // [2N]: piecewise-linear bosonic interior weight
    std::vector<cd> a_bos;           // [2N]: piecewise-linear bosonic endpoint weight
    std::vector<cd> inv_iw_bos;      // [2N]: 0 for m == 0 else 1 / (i * W_m)
    std::vector<double> saw_bos;     // [2N + 1]: j / n_tau - 0.5
    FlexFft1DPlan fft_tau;

    FlexTimeGridCpp(double kT_in, int n_freq_in)
        : kT(kT_in),
          beta(1.0 / kT_in),
          n_freq(n_freq_in),
          n_tau(2 * n_freq_in),
          dtau((1.0 / kT_in) / static_cast<double>(2 * n_freq_in)),
          fft_tau(2 * n_freq_in) {
        if (!(kT > 0.0) || n_freq < 1) {
            throw std::invalid_argument("FlexTimeGridCpp requires kT > 0 and n_freq >= 1");
        }
        const int nt = n_tau;
        omegas.resize(static_cast<std::size_t>(nt));
        taus.resize(static_cast<std::size_t>(nt + 1));
        phase.resize(static_cast<std::size_t>(nt));
        w_ferm.resize(static_cast<std::size_t>(nt));
        a_ferm.resize(static_cast<std::size_t>(nt));
        w_bos.resize(static_cast<std::size_t>(nt));
        a_bos.resize(static_cast<std::size_t>(nt));
        inv_iw_bos.resize(static_cast<std::size_t>(nt));
        saw_bos.resize(static_cast<std::size_t>(nt + 1));

        for (int l = 0; l < nt; ++l) {
            const int n = l - n_freq;
            const double om = (2.0 * static_cast<double>(n) + 1.0) * kPi * kT;
            omegas[static_cast<std::size_t>(l)] = om;
            const double th = om * dtau;
            w_ferm[static_cast<std::size_t>(l)] = 2.0 * (1.0 - std::cos(th)) / (th * th);
            a_ferm[static_cast<std::size_t>(l)] =
                (cd(1.0, th) - cd(std::cos(th), std::sin(th))) / (th * th);
        }
        for (int j = 0; j < nt; ++j) {
            const double ang = kPi * static_cast<double>(nt - 1) * static_cast<double>(j) / static_cast<double>(nt);
            phase[static_cast<std::size_t>(j)] = cd(std::cos(ang), std::sin(ang));
        }
        for (int j = 0; j <= nt; ++j) {
            taus[static_cast<std::size_t>(j)] = beta * static_cast<double>(j) / static_cast<double>(nt);
            saw_bos[static_cast<std::size_t>(j)] = static_cast<double>(j) / static_cast<double>(nt) - 0.5;
        }
        for (int idx = 0; idx < nt; ++idx) {
            const int m = (idx < n_freq) ? idx : (idx - nt);
            if (m == 0) {
                w_bos[static_cast<std::size_t>(idx)] = 1.0;
                a_bos[static_cast<std::size_t>(idx)] = cd(0.5, 0.0);
                inv_iw_bos[static_cast<std::size_t>(idx)] = cd(0.0, 0.0);
            } else {
                const double th = 2.0 * kPi * static_cast<double>(m) / static_cast<double>(nt);
                w_bos[static_cast<std::size_t>(idx)] = 2.0 * (1.0 - std::cos(th)) / (th * th);
                a_bos[static_cast<std::size_t>(idx)] =
                    (cd(1.0, th) - cd(std::cos(th), std::sin(th))) / (th * th);
                const double wm = 2.0 * kPi * kT * static_cast<double>(m);
                inv_iw_bos[static_cast<std::size_t>(idx)] = cd(0.0, -1.0 / wm);  // 1 / (i * W_m)
            }
        }
    }

    std::size_t scratch_len() const noexcept {
        return static_cast<std::size_t>(n_tau) + fft_tau.scratch_len();
    }

    // F(i w_l) [l = 0..nt-1] -> F(tau_j) [j = 0..nt] with tails c1/(i w) + c2/(i w)^2.
    void fermion_to_tau_1d(
        const cd* f_w,
        std::size_t stride_w,
        cd c1,
        cd c2,
        cd* out_tau,
        std::size_t stride_tau,
        cd* scratch
    ) const noexcept {
        const int nt = n_tau;
        cd* buf = scratch;
        cd* sub = scratch + nt;
        for (int l = 0; l < nt; ++l) {
            const double om = omegas[static_cast<std::size_t>(l)];
            const cd inv_iw(0.0, -1.0 / om);
            const double inv_iw2 = -1.0 / (om * om);
            buf[l] = f_w[static_cast<std::size_t>(l) * stride_w] - c1 * inv_iw - c2 * inv_iw2;
        }
        fft_tau.exec(buf, false, sub);
        const cd part0 = kT * phase[0] * buf[0];
        for (int j = 0; j < nt; ++j) {
            const cd part = (j == 0) ? part0 : (kT * phase[static_cast<std::size_t>(j)] * buf[j]);
            const double lin = (2.0 * taus[static_cast<std::size_t>(j)] - beta) * 0.25;
            out_tau[static_cast<std::size_t>(j) * stride_tau] = part - 0.5 * c1 + lin * c2;
        }
        out_tau[static_cast<std::size_t>(nt) * stride_tau] = -part0 - 0.5 * c1 + (0.25 * beta) * c2;
    }

    // F(tau_j) [j = 0..nt] -> F(i w_l) [l = 0..nt-1] via piecewise-linear quadrature.
    void tau_to_fermion_1d(
        const cd* f_tau,
        std::size_t stride_tau,
        cd* out_w,
        std::size_t stride_w,
        cd* scratch
    ) const noexcept {
        const int nt = n_tau;
        cd* buf = scratch;
        cd* sub = scratch + nt;
        const cd f0 = f_tau[0];
        const cd f_end = f_tau[static_cast<std::size_t>(nt) * stride_tau];
        buf[0] = cd(0.0, 0.0);
        for (int j = 1; j < nt; ++j) {
            buf[j] = f_tau[static_cast<std::size_t>(j) * stride_tau] * std::conj(phase[static_cast<std::size_t>(j)]);
        }
        fft_tau.exec(buf, true, sub);  // ifft divides by nt
        const double nt_d = static_cast<double>(nt);
        for (int l = 0; l < nt; ++l) {
            const cd s_l = nt_d * buf[l];
            const cd a_l = a_ferm[static_cast<std::size_t>(l)];
            out_w[static_cast<std::size_t>(l) * stride_w] =
                dtau * (w_ferm[static_cast<std::size_t>(l)] * s_l + a_l * f0 - std::conj(a_l) * f_end);
        }
    }

    // F(tau_j) [j = 0..nt] -> F(i W_m) stored at non-negative indices m = 0..N (m = N is Nyquist -N).
    void tau_to_boson_pos_1d(
        const cd* f_tau,
        std::size_t stride_tau,
        cd* out_m_pos,
        std::size_t stride_m,
        cd* scratch
    ) const noexcept {
        const int nt = n_tau;
        cd* buf = scratch;
        cd* sub = scratch + nt;
        const cd f0 = f_tau[0];
        const cd f_end = f_tau[static_cast<std::size_t>(nt) * stride_tau];
        buf[0] = cd(0.0, 0.0);
        for (int j = 1; j < nt; ++j) {
            buf[j] = f_tau[static_cast<std::size_t>(j) * stride_tau];
        }
        fft_tau.exec(buf, true, sub);
        const double nt_d = static_cast<double>(nt);
        for (int idx = 0; idx <= n_freq; ++idx) {
            const cd s_m = nt_d * buf[idx];
            const cd a_m = a_bos[static_cast<std::size_t>(idx)];
            out_m_pos[static_cast<std::size_t>(idx) * stride_m] =
                dtau * (w_bos[static_cast<std::size_t>(idx)] * s_m + a_m * f0 + std::conj(a_m) * f_end);
        }
    }

    // Full F(tau_j) [j = 0..nt] -> F(i W_m) [idx = 0..nt-1] (used when full x0 is requested).
    void tau_to_boson_full_1d(
        const cd* f_tau,
        std::size_t stride_tau,
        cd* out_m,
        std::size_t stride_m,
        cd* scratch
    ) const noexcept {
        const int nt = n_tau;
        cd* buf = scratch;
        cd* sub = scratch + nt;
        const cd f0 = f_tau[0];
        const cd f_end = f_tau[static_cast<std::size_t>(nt) * stride_tau];
        buf[0] = cd(0.0, 0.0);
        for (int j = 1; j < nt; ++j) {
            buf[j] = f_tau[static_cast<std::size_t>(j) * stride_tau];
        }
        fft_tau.exec(buf, true, sub);
        const double nt_d = static_cast<double>(nt);
        for (int idx = 0; idx < nt; ++idx) {
            const cd s_m = nt_d * buf[idx];
            const cd a_m = a_bos[static_cast<std::size_t>(idx)];
            out_m[static_cast<std::size_t>(idx) * stride_m] =
                dtau * (w_bos[static_cast<std::size_t>(idx)] * s_m + a_m * f0 + std::conj(a_m) * f_end);
        }
    }

    // Bosonic F(i W_m) [idx = 0..nt-1, already tail-subtracted & Nyquist-symmetrized in `delta_in`]
    // -> F(tau_j) [j = 0..nt] = kT * FFT(delta_in) + (j/nt - 1/2) * c1.
    void boson_delta_to_tau_1d(
        cd* delta_in_inplace,
        cd c1,
        cd* out_tau,
        std::size_t stride_tau,
        cd* fft_sub_scratch
    ) const noexcept {
        const int nt = n_tau;
        fft_tau.exec(delta_in_inplace, false, fft_sub_scratch);
        for (int j = 0; j < nt; ++j) {
            out_tau[static_cast<std::size_t>(j) * stride_tau] =
                kT * delta_in_inplace[j] + saw_bos[static_cast<std::size_t>(j)] * c1;
        }
        out_tau[static_cast<std::size_t>(nt) * stride_tau] =
            kT * delta_in_inplace[0] + saw_bos[static_cast<std::size_t>(nt)] * c1;
    }
};

}  // namespace flex_detail

struct FlexModelInputCpp {
    int n1 = 1;
    int n2 = 1;
    int n3 = 1;
    int num_orb = 1;
    int num_pairs = 1;
    int n_freq = 64;
    double kT = 0.1;
    double density = 1.0;

    std::vector<int> pair_first;
    std::vector<int> pair_second;
    std::vector<std::complex<double>> h_k;             // [Nk * M * M]
    std::vector<std::complex<double>> u_spin_local;    // [P * P]
    std::vector<std::complex<double>> u_charge_local;  // [P * P]
    std::vector<std::complex<double>> u_bare_local;    // [P * P]
    bool u_is_q_dependent = false;
    std::vector<std::complex<double>> u_spin_q;        // [Nk * P * P] if u_is_q_dependent
    std::vector<std::complex<double>> u_charge_q;      // [Nk * P * P] if u_is_q_dependent

    int nk_total() const noexcept { return n1 * n2 * n3; }

    void validate() const {
        if (n1 < 1 || n2 < 1 || n3 < 1) {
            throw std::invalid_argument("FlexModelInputCpp: nk dimensions must be >= 1");
        }
        if (num_orb < 1 || num_pairs < 1) {
            throw std::invalid_argument("FlexModelInputCpp: num_orb and num_pairs must be >= 1");
        }
        if (n_freq < 4) {
            throw std::invalid_argument("FlexModelInputCpp: n_freq must be >= 4");
        }
        if (!(kT > 0.0) || !std::isfinite(kT)) {
            throw std::invalid_argument("FlexModelInputCpp: kT must be positive and finite");
        }
    }
};

struct FlexRunOptionsCpp {
    double mixing = 0.5;
    double tol = 1.0e-6;
    int max_iter = 200;
    std::vector<double> ramp = {0.5, 1.0};
    int max_ramp_splits = 40;
    int diis_history = 0;
    bool return_full_x0 = true;

    bool has_initial_sigma = false;
    double initial_mu = 0.0;
    const std::complex<double>* initial_sigma_ptr = nullptr;

    // Optional integrated static Hartree-Fock self-energy (`"none"`, `"relative"`, `"full"`).
    std::string hf_mode = "none";
    bool dynamic = true;
    double hf_mixing = 0.5;
    double hf_tol = 1.0e-5;
    int hf_max_iter = 60;
    bool has_initial_sigma_static = false;
    const std::complex<double>* initial_sigma_static_ptr = nullptr;
};

struct FlexHistoryEntryCpp {
    double fraction = 1.0;
    double iteration = 0.0;
    double residual = 0.0;
    double alpha_spin = 0.0;
    double alpha_charge = 0.0;
    double mu = 0.0;
    double hf_change = 0.0;
};

struct FlexRunResultCpp {
    double mu = 0.0;
    double mu_noninteracting = 0.0;
    double alpha_spin = 0.0;
    double alpha_charge = 0.0;
    double alpha_spin_bare = 0.0;
    Eigen::VectorXd orbital_occupations_per_spin;
    bool converged = false;
    int iterations = 0;
    bool warm_started = false;
    double interaction_fraction = 1.0;
    std::vector<FlexHistoryEntryCpp> history;

    flex_detail::KameComplexBuf sigma;    // [2N * Nk * M * M]
    flex_detail::KameComplexBuf green;    // [2N * Nk * M * M]
    flex_detail::KameComplexBuf x0;       // [2N * Nk * P * P] if return_full_x0
    flex_detail::KameComplexBuf x0_jump;  // [Nk * P * P]

    // Populated when `opts.hf_mode != "none"`:
    std::string hf_mode = "none";
    bool dynamic = true;
    flex_detail::KameComplexBuf sigma_static;                   // [M * M]
    flex_detail::KameComplexBuf density_matrix;                 // [M * M]
    flex_detail::KameComplexBuf reference_density_matrix;       // [M * M]
    flex_detail::KameComplexBuf noninteracting_density_matrix;  // [M * M]
    flex_detail::KameComplexBuf h_k_effective;                  // [Nk * M * M]

    // Non-empty when refused due to Stoner instability along the ramp
    std::string refusal_reason;
    double failed_fraction = 1.0;
    double last_converged_fraction = 0.0;
    int n_splits = 0;
    double elapsed_s = 0.0;
};

struct FlexGapResultCpp {
    std::string channel = "singlet";
    std::string vertex = "dynamic";
    Eigen::VectorXd eigenvalues;
    Eigen::VectorXd eigenvalue_imaginary_parts;
    Eigen::VectorXd residuals;
    Eigen::VectorXd frequency_parity;
    flex_detail::KameComplexBuf d_inf;  // [n_found * Nk * M * M]
    flex_detail::KameComplexBuf d_dyn;  // [n_found * 2N * Nk * M * M] when dynamic
    int n_found = 0;
    int iterations = 0;
    bool converged = false;
    double elapsed_s = 0.0;
};

struct FlexScanPointResultCpp {
    double param_value = 0.0;
    bool stable = true;
    std::string refusal_reason;
    bool converged = false;
    bool warm_started = false;
    int iterations = 0;
    double mu = 0.0;
    double mu_noninteracting = 0.0;
    double alpha_spin = 0.0;
    double alpha_charge = 0.0;
    double alpha_spin_bare = 0.0;
    double residual = 0.0;
    double hf_change = 0.0;
    Eigen::VectorXd orbital_occupations_per_spin;
    Eigen::MatrixXcd sigma_static;
    Eigen::MatrixXcd density_matrix;
    Eigen::VectorXd gap_eigenvalues;
    Eigen::VectorXd gap_residuals;
    Eigen::VectorXd gap_frequency_parity;
    bool gap_converged = false;
    int gap_iterations = 0;
    bool gap_warm_started = false;
};

struct FlexScanStmResultCpp {
    std::string param_name;
    int n_points = 0;
    int64_t stm_commits = 0;
    int64_t coop_improvements = 0;
    double elapsed_s = 0.0;
    std::vector<FlexScanPointResultCpp> points;
};

namespace flex_detail {

inline void compute_green_(
    const FlexModelInputCpp& model,
    const FlexTimeGridCpp& grid,
    double mu,
    const cd* sigma_ptr,
    cd* g_out,
    const cd* hk_override = nullptr
) {
    const int nt = grid.n_tau;
    const int nk = model.nk_total();
    const int m = model.num_orb;
    const std::size_t mm = static_cast<std::size_t>(m * m);
    const std::size_t total = static_cast<std::size_t>(nt) * static_cast<std::size_t>(nk);
    const cd* hk_base = hk_override ? hk_override : model.h_k.data();

    struct WorkerTls {
        Eigen::PartialPivLU<RowMatXcd> lu;
        RowMatXcd a_mat;
        RowMatXcd id_mat;
        explicit WorkerTls(int dim)
            : lu(dim), a_mat(dim, dim), id_mat(RowMatXcd::Identity(dim, dim)) {}
    };

    parallel_for_workers(
        total,
        [m]() { return WorkerTls(m); },
        [&](std::size_t idx, WorkerTls& tls) {
            const int l = static_cast<int>(idx / static_cast<std::size_t>(nk));
            const int ik = static_cast<int>(idx % static_cast<std::size_t>(nk));
            const cd z(mu, grid.omegas[static_cast<std::size_t>(l)]);
            const cd* hk = hk_base + static_cast<std::size_t>(ik) * mm;
            const cd* sig = sigma_ptr ? (sigma_ptr + idx * mm) : nullptr;
            cd* dst = g_out + idx * mm;

            if (m == 1) {
                const cd a00 = z - hk[0] - (sig ? sig[0] : cd(0.0, 0.0));
                dst[0] = cd(1.0, 0.0) / a00;
                return;
            }
            if (m == 2) {
                const cd a00 = z - hk[0] - (sig ? sig[0] : cd(0.0, 0.0));
                const cd a01 = -hk[1] - (sig ? sig[1] : cd(0.0, 0.0));
                const cd a10 = -hk[2] - (sig ? sig[2] : cd(0.0, 0.0));
                const cd a11 = z - hk[3] - (sig ? sig[3] : cd(0.0, 0.0));
                const cd inv_det = cd(1.0, 0.0) / (a00 * a11 - a01 * a10);
                dst[0] = a11 * inv_det;
                dst[1] = -a01 * inv_det;
                dst[2] = -a10 * inv_det;
                dst[3] = a00 * inv_det;
                return;
            }
            Eigen::Map<const RowMatXcd> hk_map(hk, m, m);
            tls.a_mat = -hk_map;
            tls.a_mat.diagonal().array() += z;
            if (sig) {
                Eigen::Map<const RowMatXcd> sig_map(sig, m, m);
                tls.a_mat.noalias() -= sig_map;
            }
            tls.lu.compute(tls.a_mat);
            Eigen::Map<RowMatXcd> dst_map(dst, m, m);
            dst_map.noalias() = tls.lu.solve(tls.id_mat);
        }
    );
}

inline std::pair<double, Eigen::VectorXd> compute_density_(
    const FlexModelInputCpp& model,
    const FlexTimeGridCpp& grid,
    const cd* g_w,
    double mu,
    const cd* hk_override = nullptr
) {
    const int nt = grid.n_tau;
    const int nk = model.nk_total();
    const int m = model.num_orb;
    const std::size_t mm = static_cast<std::size_t>(m * m);
    const cd* hk_base = hk_override ? hk_override : model.h_k.data();
    Eigen::VectorXd occ = Eigen::VectorXd::Zero(m);

    const int64_t work = static_cast<int64_t>(nt) * static_cast<int64_t>(nk) * static_cast<int64_t>(m);
    if (work >= 8192 && nk >= 16) {
        std::vector<double> occ_k(static_cast<std::size_t>(nk) * static_cast<std::size_t>(m), 0.0);
        parallel_for_chunks_flex(
            static_cast<std::size_t>(nk),
            4,
            work,
            8192,
            [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                for (std::size_t ik = lo; ik < hi; ++ik) {
                    const cd* hk = hk_base + ik * mm;
                    double* dst = occ_k.data() + ik * static_cast<std::size_t>(m);
                    for (int a = 0; a < m; ++a) {
                        const double c2 = std::real(hk[static_cast<std::size_t>(a * m + a)]) - mu;
                        double sum_re = 0.0;
                        for (int l = 0; l < nt; ++l) {
                            const double om = grid.omegas[static_cast<std::size_t>(l)];
                            const cd g_aa = g_w[(static_cast<std::size_t>(l) * static_cast<std::size_t>(nk) + ik) * mm +
                                                static_cast<std::size_t>(a * m + a)];
                            sum_re += std::real(g_aa) + c2 / (om * om);
                        }
                        dst[a] = grid.kT * sum_re + 0.5 - c2 * grid.beta * 0.25;
                    }
                }
            }
        );
        for (int ik = 0; ik < nk; ++ik) {
            const double* src = occ_k.data() + static_cast<std::size_t>(ik) * static_cast<std::size_t>(m);
            for (int a = 0; a < m; ++a) occ(a) += src[a];
        }
    } else {
        for (int ik = 0; ik < nk; ++ik) {
            const cd* hk = hk_base + static_cast<std::size_t>(ik) * mm;
            for (int a = 0; a < m; ++a) {
                const double c2 = std::real(hk[static_cast<std::size_t>(a * m + a)]) - mu;
                double sum_re = 0.0;
                for (int l = 0; l < nt; ++l) {
                    const double om = grid.omegas[static_cast<std::size_t>(l)];
                    const cd g_aa = g_w[(static_cast<std::size_t>(l * nk + ik)) * mm + static_cast<std::size_t>(a * m + a)];
                    // Re[g_aa - 1/(i w) - c2/(i w)^2] = Re[g_aa] + c2 / w^2
                    sum_re += std::real(g_aa) + c2 / (om * om);
                }
                occ(a) += grid.kT * sum_re + 0.5 - c2 * grid.beta * 0.25;
            }
        }
    }
    occ /= static_cast<double>(nk);
    return {2.0 * occ.sum(), occ};
}

// Local one-body density matrix per spin `D_ab = <c^dag_b c_a> = -(1/Nk) sum_k G_ab(k, tau = beta^-)`
// with analytic `1/(i w) + c2/(i w)^2` tail summation, matching `fluctuation_flex_hf.density_matrix`.
inline RowMatXcd compute_density_matrix_(
    const FlexModelInputCpp& model,
    const FlexTimeGridCpp& grid,
    const cd* g_w,
    double mu,
    const cd* hk_override = nullptr
) {
    const int nt = grid.n_tau;
    const int nk = model.nk_total();
    const int m = model.num_orb;
    const std::size_t mm = static_cast<std::size_t>(m * m);
    const cd* hk_base = hk_override ? hk_override : model.h_k.data();

    double inv_om2_sum = 0.0;
    for (int l = 0; l < nt; ++l) {
        const double om = grid.omegas[static_cast<std::size_t>(l)];
        inv_om2_sum += 1.0 / (om * om);
    }

    RowMatXcd c2_sum = RowMatXcd::Zero(m, m);
    for (int ik = 0; ik < nk; ++ik) {
        Eigen::Map<const RowMatXcd> hk_map(hk_base + static_cast<std::size_t>(ik) * mm, m, m);
        c2_sum.noalias() += hk_map;
    }
    c2_sum.diagonal().array() -= cd(mu * static_cast<double>(nk), 0.0);

    RowMatXcd g_sum = RowMatXcd::Zero(m, m);
    const std::size_t lk_tot = static_cast<std::size_t>(nt) * static_cast<std::size_t>(nk);
    const int64_t work = static_cast<int64_t>(lk_tot * mm);
    if (work >= 16384 && nk >= 16) {
        std::vector<cd> g_k_sum(static_cast<std::size_t>(nk) * mm, cd(0.0, 0.0));
        parallel_for_chunks_flex(
            static_cast<std::size_t>(nk),
            4,
            work,
            16384,
            [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                for (std::size_t ik = lo; ik < hi; ++ik) {
                    Eigen::Map<RowMatXcd> dst(g_k_sum.data() + ik * mm, m, m);
                    for (int l = 0; l < nt; ++l) {
                        Eigen::Map<const RowMatXcd> g_map(
                            g_w + (static_cast<std::size_t>(l) * static_cast<std::size_t>(nk) + ik) * mm, m, m
                        );
                        dst.noalias() += g_map;
                    }
                }
            }
        );
        for (int ik = 0; ik < nk; ++ik) {
            g_sum.noalias() += Eigen::Map<const RowMatXcd>(g_k_sum.data() + static_cast<std::size_t>(ik) * mm, m, m);
        }
    } else {
        for (std::size_t lk = 0; lk < lk_tot; ++lk) {
            Eigen::Map<const RowMatXcd> g_map(g_w + lk * mm, m, m);
            g_sum.noalias() += g_map;
        }
    }

    const double inv_nk = 1.0 / static_cast<double>(nk);
    const RowMatXcd c2_mean = c2_sum * inv_nk;
    const RowMatXcd delta0_mean = grid.kT * (g_sum * inv_nk + c2_mean * inv_om2_sum);
    return 0.5 * (delta0_mean + delta0_mean.adjoint()) +
           0.5 * RowMatXcd::Identity(m, m) -
           (0.25 * grid.beta) * (0.5 * (c2_mean + c2_mean.adjoint()));
}

// Static (Hartree-Fock) self-energy `Sigma^HF_{Q2 Q1} = sum_P (scale * U^c_{QP}(q=0)) dmat_diff[P2, P1]`.
inline RowMatXcd compute_static_self_energy_(
    const FlexModelInputCpp& model,
    const RowMatXcd& dmat_diff,
    double interaction_scale
) {
    const int m = model.num_orb;
    const int p_dim = model.num_pairs;
    const cd* uc_q0_ptr = model.u_is_q_dependent ? model.u_charge_q.data() : model.u_charge_local.data();
    Eigen::Map<const RowMatXcd> uc_q0(uc_q0_ptr, p_dim, p_dim);
    Eigen::VectorXcd n_p(p_dim);
    for (int p = 0; p < p_dim; ++p) {
        const int f_p = model.pair_first[static_cast<std::size_t>(p)];
        const int s_p = model.pair_second[static_cast<std::size_t>(p)];
        n_p(p) = dmat_diff(s_p, f_p);
    }
    const Eigen::VectorXcd h_q = (interaction_scale * uc_q0) * n_p;
    RowMatXcd out = RowMatXcd::Zero(m, m);
    for (int q = 0; q < p_dim; ++q) {
        const int f_q = model.pair_first[static_cast<std::size_t>(q)];
        const int s_q = model.pair_second[static_cast<std::size_t>(q)];
        out(s_q, f_q) += h_q(q);
    }
    return 0.5 * (out + out.adjoint());
}

inline double compute_density_slope_(
    const FlexModelInputCpp& model,
    const FlexTimeGridCpp& grid,
    const cd* g_w
) {
    const int nt = grid.n_tau;
    const int nk = model.nk_total();
    const int m = model.num_orb;
    const std::size_t mm = static_cast<std::size_t>(m * m);
    const double m_d = static_cast<double>(m);
    double total_k = 0.0;

    const int64_t work = static_cast<int64_t>(nt) * static_cast<int64_t>(nk) * static_cast<int64_t>(mm);
    if (work >= 8192 && nk >= 16) {
        std::vector<double> slope_k(static_cast<std::size_t>(nk), 0.0);
        parallel_for_chunks_flex(
            static_cast<std::size_t>(nk),
            4,
            work,
            8192,
            [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                for (std::size_t ik = lo; ik < hi; ++ik) {
                    double sum_l = 0.0;
                    for (int l = 0; l < nt; ++l) {
                        const double om = grid.omegas[static_cast<std::size_t>(l)];
                        const cd* g_mat = g_w + (static_cast<std::size_t>(l) * static_cast<std::size_t>(nk) + ik) * mm;
                        double tr2_re = 0.0;
                        for (int a = 0; a < m; ++a) {
                            for (int b = 0; b < m; ++b) {
                                const cd gab = g_mat[a * m + b];
                                const cd gba = g_mat[b * m + a];
                                tr2_re += std::real(gab) * std::real(gba) - std::imag(gab) * std::imag(gba);
                            }
                        }
                        sum_l += -tr2_re - m_d / (om * om);
                    }
                    slope_k[ik] = grid.kT * sum_l + m_d * grid.beta * 0.25;
                }
            }
        );
        for (int ik = 0; ik < nk; ++ik) total_k += slope_k[static_cast<std::size_t>(ik)];
    } else {
        for (int ik = 0; ik < nk; ++ik) {
            double sum_l = 0.0;
            for (int l = 0; l < nt; ++l) {
                const double om = grid.omegas[static_cast<std::size_t>(l)];
                const cd* g_mat = g_w + (static_cast<std::size_t>(l * nk + ik)) * mm;
                double tr2_re = 0.0;
                for (int a = 0; a < m; ++a) {
                    for (int b = 0; b < m; ++b) {
                        const cd gab = g_mat[a * m + b];
                        const cd gba = g_mat[b * m + a];
                        tr2_re += std::real(gab) * std::real(gba) - std::imag(gab) * std::imag(gba);
                    }
                }
                // Re[-tr(G^2) + m / (i w)^2] = -Re[tr(G^2)] - m / w^2
                sum_l += -tr2_re - m_d / (om * om);
            }
            total_k += grid.kT * sum_l + m_d * grid.beta * 0.25;
        }
    }
    return 2.0 * (total_k / static_cast<double>(nk));
}

inline double solve_mu_(
    const FlexModelInputCpp& model,
    const FlexTimeGridCpp& grid,
    const cd* sigma_ptr,
    double mu_start,
    cd* g_out,
    double tol = 1.0e-10,
    const cd* hk_override = nullptr
) {
    double mu = mu_start;
    for (int step = 0; step < 12; ++step) {
        compute_green_(model, grid, mu, sigma_ptr, g_out, hk_override);
        const double f = compute_density_(model, grid, g_out, mu, hk_override).first - model.density;
        if (std::abs(f) <= tol) return mu;
        const double slope = compute_density_slope_(model, grid, g_out);
        if (!(slope > 0.0) || std::abs(f / slope) > 50.0 * std::max(grid.kT, 1.0e-3) + 1.0) {
            break;
        }
        mu -= f / slope;
    }

    auto dens_err = [&](double mu_val) -> double {
        compute_green_(model, grid, mu_val, sigma_ptr, g_out, hk_override);
        return compute_density_(model, grid, g_out, mu_val, hk_override).first - model.density;
    };

    double step_w = 0.25 * std::max(grid.kT, 1.0e-3) * 8.0;
    double lo = mu_start;
    double hi = mu_start;
    const double f0 = dens_err(mu_start);
    if (std::abs(f0) <= tol) return mu_start;
    double flo = f0;
    double fhi = f0;
    if (f0 > 0.0) {
        while (flo > 0.0) {
            hi = lo;
            fhi = flo;
            lo -= step_w;
            flo = dens_err(lo);
            step_w *= 2.0;
        }
    } else {
        while (fhi < 0.0) {
            lo = hi;
            flo = fhi;
            hi += step_w;
            fhi = dens_err(hi);
            step_w *= 2.0;
        }
    }
    double mid = 0.5 * (lo + hi);
    for (int it = 0; it < 80; ++it) {
        mid = (it % 3 != 2 && fhi != flo) ? (hi - fhi * (hi - lo) / (fhi - flo)) : (0.5 * (lo + hi));
        if (!(lo < mid && mid < hi)) mid = 0.5 * (lo + hi);
        const double fm = dens_err(mid);
        if (std::abs(fm) <= tol || (hi - lo) <= 1.0e-14 * std::max(1.0, std::abs(mid))) {
            compute_green_(model, grid, mid, sigma_ptr, g_out, hk_override);
            return mid;
        }
        if (fm > 0.0) {
            hi = mid;
            fhi = fm;
        } else {
            lo = mid;
            flo = fm;
        }
    }
    compute_green_(model, grid, mid, sigma_ptr, g_out, hk_override);
    return mid;
}

// Computes real-space imaginary-time Green's function `g_r[(nt + 1) * Nk * M * M]`
// (spatial ifft3 of G(k, tau)) without allocating a separate full `g_tau` buffer.
inline void compute_g_r_tau_(
    const FlexModelInputCpp& model,
    const FlexTimeGridCpp& grid,
    const FlexFft3DPlan& fft3,
    const cd* g_w,
    double mu,
    cd* g_r_out,
    const cd* hk_override = nullptr
) {
    const int nt = grid.n_tau;
    const int nk = model.nk_total();
    const int m = model.num_orb;
    const std::size_t mm = static_cast<std::size_t>(m * m);
    const std::size_t stride_w = static_cast<std::size_t>(nk) * mm;
    const std::size_t stride_tau = static_cast<std::size_t>(nk) * mm;
    const cd* hk_base = hk_override ? hk_override : model.h_k.data();

    // 1. Fermionic i w_n -> tau_j at each (ik, a, b)
    const std::size_t kab_tot = static_cast<std::size_t>(nk) * mm;
    parallel_for_workers(
        kab_tot,
        [&]() { return KameComplexBuf(grid.scratch_len()); },
        [&](std::size_t kab, KameComplexBuf& scratch) {
            const std::size_t ik = kab / mm;
            const std::size_t ab = kab % mm;
            const std::size_t a = ab / static_cast<std::size_t>(m);
            const std::size_t b = ab % static_cast<std::size_t>(m);
            const cd c1 = (a == b) ? cd(1.0, 0.0) : cd(0.0, 0.0);
            const cd c2 = hk_base[ik * mm + ab] - ((a == b) ? cd(mu, 0.0) : cd(0.0, 0.0));
            grid.fermion_to_tau_1d(g_w + kab, stride_w, c1, c2, g_r_out + kab, stride_tau, scratch.data());
        }
    );

    if (nk <= 1) return;

    // 2. Spatial 3D ifft (k -> r) for each (j, a, b)
    const std::size_t jab_tot = static_cast<std::size_t>(nt + 1) * mm;
    struct SpatialTls {
        KameComplexBuf grid_buf;
        KameComplexBuf fft_scratch;
        SpatialTls(std::size_t nk_sz, std::size_t sc_sz) : grid_buf(nk_sz), fft_scratch(sc_sz) {}
    };
    parallel_for_workers(
        jab_tot,
        [&]() { return SpatialTls(static_cast<std::size_t>(nk), fft3.scratch_len()); },
        [&](std::size_t jab, SpatialTls& tls) {
            const std::size_t j = jab / mm;
            const std::size_t ab = jab % mm;
            cd* base = g_r_out + j * stride_tau + ab;
            for (int ik = 0; ik < nk; ++ik) {
                tls.grid_buf[static_cast<std::size_t>(ik)] = base[static_cast<std::size_t>(ik) * mm];
            }
            fft3.exec(tls.grid_buf.data(), true, tls.fft_scratch.data());
            for (int ir = 0; ir < nk; ++ir) {
                base[static_cast<std::size_t>(ir) * mm] = tls.grid_buf[static_cast<std::size_t>(ir)];
            }
        }
    );
}

// Streams `dressed_bubble` pair-by-pair `(p, q)` using per-worker `(nt + 1) * Nk` buffers:
// fills `x0_pos[(N + 1) * Nk * P * P]` (indices m = 0..N, where N is Nyquist -N) and `x0_jump[Nk * P * P]`.
// Peak pair-space temporary RAM is O(num_threads * nt * Nk) instead of O(nt * Nk * P^2).
inline void compute_dressed_bubble_pos_(
    const FlexModelInputCpp& model,
    const FlexTimeGridCpp& grid,
    const FlexFft3DPlan& fft3,
    const cd* g_r,
    cd* x0_pos_out,
    cd* x0_jump_out,
    cd* x0_full_out = nullptr
) {
    const int nt = grid.n_tau;
    const int n_pos = grid.n_freq + 1;
    const int nk = model.nk_total();
    const int m = model.num_orb;
    const int p_dim = model.num_pairs;
    const std::size_t mm = static_cast<std::size_t>(m * m);
    const std::size_t pp = static_cast<std::size_t>(p_dim * p_dim);
    const std::size_t g_tau_stride = static_cast<std::size_t>(nk) * mm;

    struct BubbleTls {
        KameComplexBuf chi_slice;  // [(nt + 1) * Nk]
        KameComplexBuf fft3_sc;
        KameComplexBuf tau_sc;
        BubbleTls(std::size_t slice_sz, std::size_t f3_sz, std::size_t t_sz)
            : chi_slice(slice_sz), fft3_sc(f3_sz), tau_sc(t_sz) {}
    };

    const std::size_t pq_tot = pp;
    parallel_for_workers(
        pq_tot,
        [&]() {
            return BubbleTls(
                static_cast<std::size_t>(nt + 1) * static_cast<std::size_t>(nk),
                fft3.scratch_len(),
                grid.scratch_len()
            );
        },
        [&](std::size_t pq_idx, BubbleTls& tls) {
            const int p = static_cast<int>(pq_idx / static_cast<std::size_t>(p_dim));
            const int q = static_cast<int>(pq_idx % static_cast<std::size_t>(p_dim));
            const int f_q = model.pair_first[static_cast<std::size_t>(q)];
            const int f_p = model.pair_first[static_cast<std::size_t>(p)];
            const int s_p = model.pair_second[static_cast<std::size_t>(p)];
            const int s_q = model.pair_second[static_cast<std::size_t>(q)];
            const std::size_t off_rev = static_cast<std::size_t>(f_q * m + f_p);
            const std::size_t off_cur = static_cast<std::size_t>(s_p * m + s_q);

            for (int j = 0; j <= nt; ++j) {
                const cd* g_cur_j = g_r + static_cast<std::size_t>(j) * g_tau_stride;
                const cd* g_rev_j = g_r + static_cast<std::size_t>(nt - j) * g_tau_stride;
                cd* dst_j = tls.chi_slice.data() + static_cast<std::size_t>(j * nk);
                for (int ir = 0; ir < nk; ++ir) {
                    const int mr = fft3.minus_index(ir);
                    const cd a_val = g_rev_j[static_cast<std::size_t>(mr) * mm + off_rev];
                    const cd b_val = g_cur_j[static_cast<std::size_t>(ir) * mm + off_cur];
                    dst_j[ir] = a_val * b_val;
                }
                if (nk > 1) {
                    fft3.exec(dst_j, false, tls.fft3_sc.data());
                }
            }

            const cd* chi_0 = tls.chi_slice.data();
            const cd* chi_beta = tls.chi_slice.data() + static_cast<std::size_t>(nt * nk);
            for (int iq = 0; iq < nk; ++iq) {
                x0_jump_out[static_cast<std::size_t>(iq) * pp + pq_idx] = chi_beta[iq] - chi_0[iq];
                if (x0_full_out) {
                    grid.tau_to_boson_full_1d(
                        tls.chi_slice.data() + iq,
                        static_cast<std::size_t>(nk),
                        x0_full_out + static_cast<std::size_t>(iq) * pp + pq_idx,
                        static_cast<std::size_t>(nk) * pp,
                        tls.tau_sc.data()
                    );
                    for (int m_idx = 0; m_idx < n_pos; ++m_idx) {
                        x0_pos_out[(static_cast<std::size_t>(m_idx * nk + iq)) * pp + pq_idx] =
                            x0_full_out[(static_cast<std::size_t>(m_idx * nk + iq)) * pp + pq_idx];
                    }
                } else {
                    grid.tau_to_boson_pos_1d(
                        tls.chi_slice.data() + iq,
                        static_cast<std::size_t>(nk),
                        x0_pos_out + static_cast<std::size_t>(iq) * pp + pq_idx,
                        static_cast<std::size_t>(nk) * pp,
                        tls.tau_sc.data()
                    );
                }
            }
        }
    );
}

inline std::pair<double, double> compute_stoner_factors_(
    const FlexModelInputCpp& model,
    const cd* x0_static,
    double interaction_scale
) {
    const int nk = model.nk_total();
    const int p = model.num_pairs;
    const std::size_t pp = static_cast<std::size_t>(p * p);

    std::array<double, 32> loc_as;
    std::array<double, 32> loc_ac;
    loc_as.fill(-std::numeric_limits<double>::infinity());
    loc_ac.fill(-std::numeric_limits<double>::infinity());

    const int64_t work = static_cast<int64_t>(nk) * static_cast<int64_t>(p) * static_cast<int64_t>(p) * static_cast<int64_t>(p);
    const std::size_t nw = parallel_for_chunks_flex(
        static_cast<std::size_t>(nk),
        4,
        work,
        1024,
        [&](std::size_t lo, std::size_t hi, std::size_t w_idx, std::size_t) {
            Eigen::SelfAdjointEigenSolver<RowMatXcd> es(p);
            Eigen::SelfAdjointEigenSolver<RowMatXcd> es_h(p);
            RowMatXcd x_herm(p, p), root(p, p), tmp(p, p), h_mat(p, p);
            double best_as = -std::numeric_limits<double>::infinity();
            double best_ac = -std::numeric_limits<double>::infinity();
            for (std::size_t iq = lo; iq < hi; ++iq) {
                Eigen::Map<const RowMatXcd> x0_q(x0_static + iq * pp, p, p);
                const cd* us_ptr = model.u_is_q_dependent
                                       ? (model.u_spin_q.data() + iq * pp)
                                       : model.u_spin_local.data();
                const cd* uc_ptr = model.u_is_q_dependent
                                       ? (model.u_charge_q.data() + iq * pp)
                                       : model.u_charge_local.data();
                Eigen::Map<const RowMatXcd> us_q(us_ptr, p, p);
                Eigen::Map<const RowMatXcd> uc_q(uc_ptr, p, p);

                x_herm = 0.5 * (x0_q + x0_q.adjoint());
                es.compute(x_herm);
                Eigen::VectorXd s_eigs = es.eigenvalues().cwiseMax(0.0).cwiseSqrt();
                root.noalias() = es.eigenvectors() * s_eigs.asDiagonal() * es.eigenvectors().adjoint();

                tmp.noalias() = (interaction_scale * root) * us_q * root;
                h_mat = 0.5 * (tmp + tmp.adjoint());
                es_h.compute(h_mat, Eigen::EigenvaluesOnly);
                best_as = std::max(best_as, es_h.eigenvalues().maxCoeff());

                tmp.noalias() = (-interaction_scale * root) * uc_q * root;
                h_mat = 0.5 * (tmp + tmp.adjoint());
                es_h.compute(h_mat, Eigen::EigenvaluesOnly);
                best_ac = std::max(best_ac, es_h.eigenvalues().maxCoeff());
            }
            loc_as[w_idx] = best_as;
            loc_ac[w_idx] = best_ac;
        }
    );
    double max_as = -std::numeric_limits<double>::infinity();
    double max_ac = -std::numeric_limits<double>::infinity();
    for (std::size_t w = 0; w < nw; ++w) {
        max_as = std::max(max_as, loc_as[w]);
        max_ac = std::max(max_ac, loc_ac[w]);
    }
    return {max_as, max_ac};
}

// Evaluates Sigma(k, i w_n) from `g_r`, `x0_pos[0..N]`, and `x0_jump`:
//   1. Solves RPA normal vertex `V^n(q, i W_m)` ONLY at m = 0..N (`N + 1` frequencies instead of `2N`),
//   2. Streams `_boson_to_tau` + spatial `ifft3` per pair `(p, q)` grouped by output orbital `(a, b)`
//      so ZERO `(nt + 1) * Nk * P * P` buffer is ever allocated!
inline void compute_flex_self_energy_(
    const FlexModelInputCpp& model,
    const FlexTimeGridCpp& grid,
    const FlexFft3DPlan& fft3,
    const cd* g_r,
    const cd* x0_pos,
    const cd* x0_jump,
    double interaction_scale,
    cd* sigma_out
) {
    const int nt = grid.n_tau;
    const int n_pos = grid.n_freq + 1;
    const int nk = model.nk_total();
    const int m = model.num_orb;
    const int p_dim = model.num_pairs;
    const std::size_t mm = static_cast<std::size_t>(m * m);
    const std::size_t pp = static_cast<std::size_t>(p_dim * p_dim);

    // 1. Compute V^n(q, i W_m) at m = 0..N into vn_pos[(N + 1) * Nk * P * P] and vn_jump[Nk * P * P]
    KameComplexBuf vn_pos(static_cast<std::size_t>(n_pos) * static_cast<std::size_t>(nk) * pp);
    KameComplexBuf vn_jump(static_cast<std::size_t>(nk) * pp);
    const double s2 = interaction_scale * interaction_scale;

    struct RpaTls {
        Eigen::PartialPivLU<RowMatXcd> lu;
        RowMatXcd lhs, chi_s, chi_c, us_mat, uc_mat, vn_mat;
        RowMatXcd eye;
        explicit RpaTls(int p)
            : lu(p),
              lhs(p, p),
              chi_s(p, p),
              chi_c(p, p),
              us_mat(p, p),
              uc_mat(p, p),
              vn_mat(p, p),
              eye(RowMatXcd::Identity(p, p)) {}
    };

    parallel_for_workers(
        static_cast<std::size_t>(nk),
        [p_dim]() { return RpaTls(p_dim); },
        [&](std::size_t iq, RpaTls& tls) {
            const cd* us_ptr = model.u_is_q_dependent
                                   ? (model.u_spin_q.data() + iq * pp)
                                   : model.u_spin_local.data();
            const cd* uc_ptr = model.u_is_q_dependent
                                   ? (model.u_charge_q.data() + iq * pp)
                                   : model.u_charge_local.data();
            Eigen::Map<const RowMatXcd> us_base(us_ptr, p_dim, p_dim);
            Eigen::Map<const RowMatXcd> uc_base(uc_ptr, p_dim, p_dim);
            Eigen::Map<const RowMatXcd> jmp_q(x0_jump + iq * pp, p_dim, p_dim);
            Eigen::Map<RowMatXcd> vnj_q(vn_jump.data() + iq * pp, p_dim, p_dim);
            vnj_q.noalias() = (0.75 * s2) * (us_base * jmp_q * us_base) + (0.25 * s2) * (uc_base * jmp_q * uc_base);
        }
    );

    const std::size_t mq_tot = static_cast<std::size_t>(n_pos) * static_cast<std::size_t>(nk);
    parallel_for_workers(
        mq_tot,
        [p_dim]() { return RpaTls(p_dim); },
        [&](std::size_t mq_idx, RpaTls& tls) {
            const std::size_t iq = mq_idx % static_cast<std::size_t>(nk);
            const cd* us_ptr = model.u_is_q_dependent
                                   ? (model.u_spin_q.data() + iq * pp)
                                   : model.u_spin_local.data();
            const cd* uc_ptr = model.u_is_q_dependent
                                   ? (model.u_charge_q.data() + iq * pp)
                                   : model.u_charge_local.data();
            const cd* x0_ptr = x0_pos + mq_idx * pp;
            cd* vn_dst = vn_pos.data() + mq_idx * pp;

            if (p_dim == 1) {
                const cd x = x0_ptr[0];
                const cd us = interaction_scale * us_ptr[0];
                const cd uc = interaction_scale * uc_ptr[0];
                const cd cs = x / (cd(1.0, 0.0) - x * us);
                const cd cc = x / (cd(1.0, 0.0) + x * uc);
                vn_dst[0] = 1.5 * us * (cs - 0.5 * x) * us + 0.5 * uc * (cc - 0.5 * x) * uc;
                return;
            }

            Eigen::Map<const RowMatXcd> x0_q(x0_ptr, p_dim, p_dim);
            tls.us_mat = interaction_scale * Eigen::Map<const RowMatXcd>(us_ptr, p_dim, p_dim);
            tls.uc_mat = interaction_scale * Eigen::Map<const RowMatXcd>(uc_ptr, p_dim, p_dim);

            tls.lhs = tls.eye;
            tls.lhs.noalias() -= x0_q * tls.us_mat;
            tls.lu.compute(tls.lhs);
            tls.chi_s.noalias() = tls.lu.solve(x0_q);

            tls.lhs = tls.eye;
            tls.lhs.noalias() += x0_q * tls.uc_mat;
            tls.lu.compute(tls.lhs);
            tls.chi_c.noalias() = tls.lu.solve(x0_q);

            tls.chi_s.noalias() -= 0.5 * x0_q;
            tls.chi_c.noalias() -= 0.5 * x0_q;
            Eigen::Map<RowMatXcd> vn_map(vn_dst, p_dim, p_dim);
            vn_map.noalias() = 1.5 * (tls.us_mat * tls.chi_s * tls.us_mat) +
                               0.5 * (tls.uc_mat * tls.chi_c * tls.uc_mat);
        }
    );

    // 2. Group pairs by `second[p] == a`: for each output orbital entry (a, b), only pairs
    //    `p in pairs_ending_at[a]` and `q in pairs_ending_at[b]` contribute to `sig_r[..., a, b]`.
    std::vector<std::vector<int>> pairs_by_second(static_cast<std::size_t>(m));
    for (int p = 0; p < p_dim; ++p) {
        pairs_by_second[static_cast<std::size_t>(model.pair_second[static_cast<std::size_t>(p)])].push_back(p);
    }

    KameComplexBuf sig_tau(static_cast<std::size_t>(nt + 1) * static_cast<std::size_t>(nk) * mm, true);
    const std::size_t g_tau_stride = static_cast<std::size_t>(nk) * mm;

    struct SelfEnergyTls {
        KameComplexBuf v_tau_pq;  // [(nt + 1) * Nk]
        KameComplexBuf delta_m;   // [nt]
        KameComplexBuf fft_tau_sub;
        KameComplexBuf fft3_sc;
        SelfEnergyTls(std::size_t slice_sz, int nt_in, std::size_t f_sub, std::size_t f3_sz)
            : v_tau_pq(slice_sz),
              delta_m(static_cast<std::size_t>(nt_in)),
              fft_tau_sub(f_sub),
              fft3_sc(f3_sz) {}
    };

    // Dispatch strictly by problem geometry (`M*M == 1` vs `M*M > 1`) so 1-thread and multi-thread runs execute the same path.
    const std::size_t ab_tot = mm;
    if (ab_tot == 1) {
        KameComplexBuf v_tau_pq(static_cast<std::size_t>(nt + 1) * static_cast<std::size_t>(nk));
        for (std::size_t ab_idx = 0; ab_idx < ab_tot; ++ab_idx) {
            const int a = static_cast<int>(ab_idx / static_cast<std::size_t>(m));
            const int b = static_cast<int>(ab_idx % static_cast<std::size_t>(m));
            const auto& plist = pairs_by_second[static_cast<std::size_t>(a)];
            const auto& qlist = pairs_by_second[static_cast<std::size_t>(b)];
            for (int p : plist) {
                const int c = model.pair_first[static_cast<std::size_t>(p)];
                for (int q : qlist) {
                    const int d = model.pair_first[static_cast<std::size_t>(q)];
                    const std::size_t pq = static_cast<std::size_t>(p * p_dim + q);
                    const std::size_t qp = static_cast<std::size_t>(q * p_dim + p);
                    const std::size_t cd_off = static_cast<std::size_t>(c * m + d);

                    parallel_for_chunks_flex(
                        static_cast<std::size_t>(nk),
                        4,
                        static_cast<int64_t>(nk) * static_cast<int64_t>(nt),
                        4096,
                        [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                            KameComplexBuf delta_m(static_cast<std::size_t>(nt));
                            KameComplexBuf fft_tau_sub(grid.fft_tau.scratch_len());
                            for (std::size_t iq = lo; iq < hi; ++iq) {
                                const cd c1 = vn_jump[iq * pp + pq];
                                delta_m[0] = vn_pos[iq * pp + pq];
                                for (int m_idx = 1; m_idx < grid.n_freq; ++m_idx) {
                                    const cd vm = vn_pos[(static_cast<std::size_t>(m_idx) * static_cast<std::size_t>(nk) + iq) * pp + pq];
                                    const cd vm_qp = vn_pos[(static_cast<std::size_t>(m_idx) * static_cast<std::size_t>(nk) + iq) * pp + qp];
                                    delta_m[static_cast<std::size_t>(m_idx)] =
                                        vm - c1 * grid.inv_iw_bos[static_cast<std::size_t>(m_idx)];
                                    delta_m[static_cast<std::size_t>(nt - m_idx)] =
                                        std::conj(vm_qp) - c1 * grid.inv_iw_bos[static_cast<std::size_t>(nt - m_idx)];
                                }
                                const cd v_nyq_pq =
                                    vn_pos[(static_cast<std::size_t>(grid.n_freq) * static_cast<std::size_t>(nk) + iq) * pp + pq] -
                                    c1 * grid.inv_iw_bos[static_cast<std::size_t>(grid.n_freq)];
                                const cd c1_qp = vn_jump[iq * pp + qp];
                                const cd v_nyq_qp =
                                    vn_pos[(static_cast<std::size_t>(grid.n_freq) * static_cast<std::size_t>(nk) + iq) * pp + qp] -
                                    c1_qp * grid.inv_iw_bos[static_cast<std::size_t>(grid.n_freq)];
                                delta_m[static_cast<std::size_t>(grid.n_freq)] = 0.5 * (v_nyq_pq + std::conj(v_nyq_qp));
                                grid.boson_delta_to_tau_1d(
                                    delta_m.data(),
                                    c1,
                                    v_tau_pq.data() + iq,
                                    static_cast<std::size_t>(nk),
                                    fft_tau_sub.data()
                                );
                            }
                        }
                    );

                    parallel_for_chunks_flex(
                        static_cast<std::size_t>(nt + 1),
                        4,
                        static_cast<int64_t>(nt + 1) * static_cast<int64_t>(nk),
                        4096,
                        [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                            KameComplexBuf fft3_sc(fft3.scratch_len());
                            for (std::size_t j = lo; j < hi; ++j) {
                                cd* vr_j = v_tau_pq.data() + j * static_cast<std::size_t>(nk);
                                if (nk > 1) {
                                    fft3.exec(vr_j, true, fft3_sc.data());
                                }
                                const cd* gr_j = g_r + j * g_tau_stride;
                                cd* sig_j = sig_tau.data() + j * g_tau_stride;
                                for (int ir = 0; ir < nk; ++ir) {
                                    sig_j[static_cast<std::size_t>(ir) * mm + ab_idx] +=
                                        vr_j[ir] * gr_j[static_cast<std::size_t>(ir) * mm + cd_off];
                                }
                            }
                        }
                    );
                }
            }
        }
        if (nk > 1) {
            const std::size_t jab_tot = static_cast<std::size_t>(nt + 1) * ab_tot;
            parallel_for_chunks_flex(
                jab_tot,
                4,
                static_cast<int64_t>(jab_tot) * static_cast<int64_t>(nk),
                4096,
                [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                    KameComplexBuf k_line(static_cast<std::size_t>(nk));
                    KameComplexBuf fft3_sc(fft3.scratch_len());
                    for (std::size_t jab = lo; jab < hi; ++jab) {
                        const std::size_t j = jab / ab_tot;
                        const std::size_t ab_idx = jab % ab_tot;
                        cd* sig_j = sig_tau.data() + j * g_tau_stride + ab_idx;
                        for (int ir = 0; ir < nk; ++ir) {
                            k_line[static_cast<std::size_t>(ir)] = sig_j[static_cast<std::size_t>(ir) * mm];
                        }
                        fft3.exec(k_line.data(), false, fft3_sc.data());
                        for (int ik = 0; ik < nk; ++ik) {
                            sig_j[static_cast<std::size_t>(ik) * mm] = k_line[static_cast<std::size_t>(ik)];
                        }
                    }
                }
            );
        }
    } else {
        parallel_for_workers(
            ab_tot,
            [&]() {
                return SelfEnergyTls(
                    static_cast<std::size_t>(nt + 1) * static_cast<std::size_t>(nk),
                    nt,
                    grid.fft_tau.scratch_len(),
                    fft3.scratch_len()
                );
            },
            [&](std::size_t ab_idx, SelfEnergyTls& tls) {
                const int a = static_cast<int>(ab_idx / static_cast<std::size_t>(m));
                const int b = static_cast<int>(ab_idx % static_cast<std::size_t>(m));
                const auto& plist = pairs_by_second[static_cast<std::size_t>(a)];
                const auto& qlist = pairs_by_second[static_cast<std::size_t>(b)];

                for (int p : plist) {
                    const int c = model.pair_first[static_cast<std::size_t>(p)];
                    for (int q : qlist) {
                        const int d = model.pair_first[static_cast<std::size_t>(q)];
                        const std::size_t pq = static_cast<std::size_t>(p * p_dim + q);
                        const std::size_t qp = static_cast<std::size_t>(q * p_dim + p);
                        const std::size_t cd_off = static_cast<std::size_t>(c * m + d);

                        // _boson_to_tau for element (p, q) at every iq
                        for (int iq = 0; iq < nk; ++iq) {
                            const cd c1 = vn_jump[static_cast<std::size_t>(iq) * pp + pq];
                            tls.delta_m[0] = vn_pos[static_cast<std::size_t>(iq) * pp + pq];
                            for (int m_idx = 1; m_idx < grid.n_freq; ++m_idx) {
                                const cd vm = vn_pos[(static_cast<std::size_t>(m_idx * nk + iq)) * pp + pq];
                                const cd vm_qp = vn_pos[(static_cast<std::size_t>(m_idx * nk + iq)) * pp + qp];
                                tls.delta_m[static_cast<std::size_t>(m_idx)] =
                                    vm - c1 * grid.inv_iw_bos[static_cast<std::size_t>(m_idx)];
                                tls.delta_m[static_cast<std::size_t>(nt - m_idx)] =
                                    std::conj(vm_qp) - c1 * grid.inv_iw_bos[static_cast<std::size_t>(nt - m_idx)];
                            }
                            // Nyquist mode m_idx = N (m = -N): subtract jump tail & Hermitian-symmetrize (p <-> q, conj)
                            const cd v_nyq_pq =
                                vn_pos[(static_cast<std::size_t>(grid.n_freq * nk + iq)) * pp + pq] -
                                c1 * grid.inv_iw_bos[static_cast<std::size_t>(grid.n_freq)];
                            const cd c1_qp = vn_jump[static_cast<std::size_t>(iq) * pp + qp];
                            const cd v_nyq_qp =
                                vn_pos[(static_cast<std::size_t>(grid.n_freq * nk + iq)) * pp + qp] -
                                c1_qp * grid.inv_iw_bos[static_cast<std::size_t>(grid.n_freq)];
                            tls.delta_m[static_cast<std::size_t>(grid.n_freq)] = 0.5 * (v_nyq_pq + std::conj(v_nyq_qp));

                            grid.boson_delta_to_tau_1d(
                                tls.delta_m.data(),
                                c1,
                                tls.v_tau_pq.data() + iq,
                                static_cast<std::size_t>(nk),
                                tls.fft_tau_sub.data()
                            );
                        }

                        // Spatial ifft3 (q -> r) and accumulate into sig_tau[j, ir, a, b]
                        for (int j = 0; j <= nt; ++j) {
                            cd* vr_j = tls.v_tau_pq.data() + static_cast<std::size_t>(j * nk);
                            if (nk > 1) {
                                fft3.exec(vr_j, true, tls.fft3_sc.data());
                            }
                            const cd* gr_j = g_r + static_cast<std::size_t>(j) * g_tau_stride;
                            cd* sig_j = sig_tau.data() + static_cast<std::size_t>(j) * g_tau_stride;
                            for (int ir = 0; ir < nk; ++ir) {
                                sig_j[static_cast<std::size_t>(ir) * mm + ab_idx] +=
                                    vr_j[ir] * gr_j[static_cast<std::size_t>(ir) * mm + cd_off];
                            }
                        }
                    }
                }

                // Spatial fft3 (r -> k) on sig_tau[j, :, a, b]
                if (nk > 1) {
                    KameComplexBuf k_line(static_cast<std::size_t>(nk));
                    for (int j = 0; j <= nt; ++j) {
                        cd* sig_j = sig_tau.data() + static_cast<std::size_t>(j) * g_tau_stride + ab_idx;
                        for (int ir = 0; ir < nk; ++ir) {
                            k_line[static_cast<std::size_t>(ir)] = sig_j[static_cast<std::size_t>(ir) * mm];
                        }
                        fft3.exec(k_line.data(), false, tls.fft3_sc.data());
                        for (int ik = 0; ik < nk; ++ik) {
                            sig_j[static_cast<std::size_t>(ik) * mm] = k_line[static_cast<std::size_t>(ik)];
                        }
                    }
                }
            }
        );
    }

    // 3. Transform sig_tau(k, tau_j) -> Sigma(k, i w_l) across all (ik, a, b)
    const std::size_t kab_tot = static_cast<std::size_t>(nk) * mm;
    parallel_for_workers(
        kab_tot,
        [&]() { return KameComplexBuf(grid.scratch_len()); },
        [&](std::size_t kab, KameComplexBuf& sc) {
            grid.tau_to_fermion_1d(sig_tau.data() + kab, g_tau_stride, sigma_out + kab, g_tau_stride, sc.data());
        }
    );
}

// Pulay / Anderson DIIS extrapolator with Tikhonov regularization and bounded-weight safeguard.
class FlexDiisAccelerator {
public:
    FlexDiisAccelerator(int max_hist, std::size_t dim) : max_hist_(std::max(0, max_hist)), dim_(dim) {}

    void clear() noexcept {
        sigs_.clear();
        resids_.clear();
    }

    bool step(const cd* sig_cur, const cd* sig_new, double mix, cd* sig_next_out) {
        return step_split(sig_cur, sig_new, dim_, mix, mix, sig_next_out);
    }

    bool step_split(
        const cd* sig_cur,
        const cd* sig_new,
        std::size_t split_idx,
        double mix_first,
        double mix_second,
        cd* sig_next_out
    ) {
        const std::size_t split = std::min(split_idx, dim_);
        auto linear_fallback = [&]() {
            parallel_for_chunks_flex(
                dim_,
                4096,
                static_cast<int64_t>(dim_),
                16384,
                [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                    const std::size_t hi1 = std::min(hi, split);
                    for (std::size_t i = lo; i < hi1; ++i) {
                        sig_next_out[i] = (1.0 - mix_first) * sig_cur[i] + mix_first * sig_new[i];
                    }
                    const std::size_t lo2 = std::max(lo, split);
                    for (std::size_t i = lo2; i < hi; ++i) {
                        sig_next_out[i] = (1.0 - mix_second) * sig_cur[i] + mix_second * sig_new[i];
                    }
                }
            );
        };
        if (max_hist_ < 2) {
            linear_fallback();
            return false;
        }
        if (static_cast<int>(sigs_.size()) >= max_hist_) {
            sigs_.erase(sigs_.begin());
            resids_.erase(resids_.begin());
        }
        KameComplexBuf s_buf(dim_), r_buf(dim_);
        parallel_for_chunks_flex(
            dim_,
            4096,
            static_cast<int64_t>(dim_),
            16384,
            [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                std::memcpy(s_buf.data() + lo, sig_cur + lo, (hi - lo) * sizeof(cd));
                for (std::size_t i = lo; i < hi; ++i) {
                    r_buf[i] = sig_new[i] - sig_cur[i];
                }
            }
        );
        sigs_.push_back(std::move(s_buf));
        resids_.push_back(std::move(r_buf));

        const int m = static_cast<int>(sigs_.size());
        if (m < 2) {
            linear_fallback();
            return false;
        }

        Eigen::MatrixXd kkt = Eigen::MatrixXd::Zero(m + 1, m + 1);
        double max_diag = 0.0;
        const int n_pairs_kkt = (m * (m + 1)) / 2;
        if (dim_ >= 32768) {
            std::vector<double> partials(static_cast<std::size_t>(32 * n_pairs_kkt), 0.0);
            const std::size_t nw = parallel_for_chunks_flex(
                dim_,
                4096,
                static_cast<int64_t>(dim_) * static_cast<int64_t>(n_pairs_kkt),
                32768,
                [&](std::size_t lo, std::size_t hi, std::size_t w_idx, std::size_t) {
                    int p_idx = 0;
                    for (int i = 0; i < m; ++i) {
                        const cd* ri = resids_[static_cast<std::size_t>(i)].data();
                        for (int j = i; j < m; ++j, ++p_idx) {
                            const cd* rj = resids_[static_cast<std::size_t>(j)].data();
                            double dot_re = 0.0;
                            for (std::size_t k = lo; k < hi; ++k) {
                                dot_re += std::real(ri[k]) * std::real(rj[k]) + std::imag(ri[k]) * std::imag(rj[k]);
                            }
                            partials[w_idx * static_cast<std::size_t>(n_pairs_kkt) + static_cast<std::size_t>(p_idx)] = dot_re;
                        }
                    }
                }
            );
            int p_idx = 0;
            for (int i = 0; i < m; ++i) {
                for (int j = i; j < m; ++j, ++p_idx) {
                    double dot_re = 0.0;
                    for (std::size_t w = 0; w < nw; ++w) {
                        dot_re += partials[w * static_cast<std::size_t>(n_pairs_kkt) + static_cast<std::size_t>(p_idx)];
                    }
                    kkt(i, j) = kkt(j, i) = dot_re;
                    if (i == j) max_diag = std::max(max_diag, dot_re);
                }
                kkt(i, m) = 1.0;
                kkt(m, i) = 1.0;
            }
        } else {
            for (int i = 0; i < m; ++i) {
                for (int j = i; j < m; ++j) {
                    double dot_re = 0.0;
                    const cd* ri = resids_[static_cast<std::size_t>(i)].data();
                    const cd* rj = resids_[static_cast<std::size_t>(j)].data();
                    for (std::size_t k = 0; k < dim_; ++k) {
                        dot_re += std::real(ri[k]) * std::real(rj[k]) + std::imag(ri[k]) * std::imag(rj[k]);
                    }
                    kkt(i, j) = kkt(j, i) = dot_re;
                    if (i == j) max_diag = std::max(max_diag, dot_re);
                }
                kkt(i, m) = 1.0;
                kkt(m, i) = 1.0;
            }
        }
        if (!(max_diag > 0.0)) {
            linear_fallback();
            return false;
        }
        const double reg = 1.0e-13 * max_diag;
        for (int i = 0; i < m; ++i) kkt(i, i) += reg;

        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(m + 1);
        rhs(m) = 1.0;
        Eigen::VectorXd sol = kkt.colPivHouseholderQr().solve(rhs);
        if (!sol.allFinite() || sol.head(m).cwiseAbs().maxCoeff() > 8.0) {
            linear_fallback();
            return false;
        }

        parallel_for_chunks_flex(
            dim_,
            4096,
            static_cast<int64_t>(dim_) * static_cast<int64_t>(m),
            16384,
            [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                std::fill_n(sig_next_out + lo, hi - lo, cd(0.0, 0.0));
                const std::size_t hi1 = std::min(hi, split);
                const std::size_t lo2 = std::max(lo, split);
                for (int j = 0; j < m; ++j) {
                    const double cj = sol(j);
                    const cd* sj = sigs_[static_cast<std::size_t>(j)].data();
                    const cd* rj = resids_[static_cast<std::size_t>(j)].data();
                    for (std::size_t i = lo; i < hi1; ++i) {
                        sig_next_out[i] += cj * (sj[i] + mix_first * rj[i]);
                    }
                    for (std::size_t i = lo2; i < hi; ++i) {
                        sig_next_out[i] += cj * (sj[i] + mix_second * rj[i]);
                    }
                }
            }
        );
        return true;
    }

private:
    int max_hist_ = 0;
    std::size_t dim_ = 0;
    std::vector<KameComplexBuf> sigs_;
    std::vector<KameComplexBuf> resids_;
};

}  // namespace flex_detail

// Runs self-consistent FLEX normal state (with optional integrated static Hartree-Fock self-energy)
// in C++20 + Eigen + kamepoolalloc.
inline FlexRunResultCpp run_flex_cpp(const FlexModelInputCpp& model, const FlexRunOptionsCpp& opts) {
    using namespace flex_detail;
    const auto t_start = std::chrono::steady_clock::now();

    if (!std::isfinite(opts.mixing) || !(opts.mixing > 0.0 && opts.mixing <= 1.0)) {
        throw std::invalid_argument("FlexRunOptionsCpp: mixing must be finite and in (0, 1]");
    }
    if (!std::isfinite(opts.tol) || !(opts.tol > 0.0)) {
        throw std::invalid_argument("FlexRunOptionsCpp: tol must be positive finite");
    }
    if (opts.max_iter < 1) {
        throw std::invalid_argument("FlexRunOptionsCpp: max_iter must be >= 1");
    }
    if (opts.hf_mode != "none" && opts.hf_mode != "relative" && opts.hf_mode != "full") {
        throw std::invalid_argument("FlexRunOptionsCpp: hf_mode must be 'none', 'relative', or 'full'");
    }
    if (!opts.dynamic && opts.hf_mode == "none") {
        throw std::invalid_argument("FlexRunOptionsCpp: dynamic=false requires hf_mode='relative' or 'full'");
    }
    if (opts.hf_mode != "none") {
        if (!std::isfinite(opts.hf_mixing) || !(opts.hf_mixing > 0.0 && opts.hf_mixing <= 1.0)) {
            throw std::invalid_argument("FlexRunOptionsCpp: hf_mixing must be finite and in (0, 1]");
        }
        if (!std::isfinite(opts.hf_tol) || !(opts.hf_tol > 0.0)) {
            throw std::invalid_argument("FlexRunOptionsCpp: hf_tol must be positive finite");
        }
        if (opts.hf_max_iter < 1) {
            throw std::invalid_argument("FlexRunOptionsCpp: hf_max_iter must be >= 1");
        }
    }

    FlexTimeGridCpp grid(model.kT, model.n_freq);
    FlexFft3DPlan fft3(model.n1, model.n2, model.n3);

    const int nt = grid.n_tau;
    const int n_pos = grid.n_freq + 1;
    const int nk = model.nk_total();
    const int m = model.num_orb;
    const int p_dim = model.num_pairs;
    const std::size_t mm = static_cast<std::size_t>(m * m);
    const std::size_t pp = static_cast<std::size_t>(p_dim * p_dim);
    const std::size_t hk_elems = static_cast<std::size_t>(nk) * mm;
    const std::size_t sig_elems = static_cast<std::size_t>(nt) * static_cast<std::size_t>(nk) * mm;
    const std::size_t gr_elems = static_cast<std::size_t>(nt + 1) * static_cast<std::size_t>(nk) * mm;
    const std::size_t x0_pos_elems = static_cast<std::size_t>(n_pos) * static_cast<std::size_t>(nk) * pp;
    const std::size_t x0_full_elems = static_cast<std::size_t>(nt) * static_cast<std::size_t>(nk) * pp;

    // Initial mu guess: mean band energy of H_0(k) = (1 / (Nk * M)) sum_k Re Tr H_0(k)
    double tr_sum = 0.0;
    for (int ik = 0; ik < nk; ++ik) {
        const cd* hk = model.h_k.data() + static_cast<std::size_t>(ik) * mm;
        for (int a = 0; a < m; ++a) tr_sum += std::real(hk[a * m + a]);
    }
    const double mu_guess = tr_sum / static_cast<double>(std::max(1, nk * m));

    FlexRunResultCpp res;
    res.hf_mode = opts.hf_mode;
    res.dynamic = opts.dynamic;
    res.sigma.resize(sig_elems, true);
    res.green.resize(sig_elems, false);
    res.x0_jump.resize(static_cast<std::size_t>(nk) * pp, true);

    KameComplexBuf g_r(gr_elems);
    KameComplexBuf x0_pos(x0_pos_elems);

    auto run_h = current_thread_run_handle();
    if (run_h && !run_h->in_worker_pool()) {
        run_h->check_or_throw_stopped();
    }

    // -------------------------------------------------------------------------
    // Integrated Static Hartree-Fock (`hf_mode == "relative" | "full"`)
    // -------------------------------------------------------------------------
    if (opts.hf_mode != "none") {
        const double mu_free = solve_mu_(model, grid, nullptr, mu_guess, res.green.data());
        const RowMatXcd d_free = compute_density_matrix_(model, grid, res.green.data(), mu_free);
        const RowMatXcd d_ref = (opts.hf_mode == "relative") ? d_free : RowMatXcd::Zero(m, m);

        KameComplexBuf hk_eff(hk_elems);
        auto fill_hk_eff = [&](const RowMatXcd& hf_mat) {
            for (int ik = 0; ik < nk; ++ik) {
                const cd* src = model.h_k.data() + static_cast<std::size_t>(ik) * mm;
                cd* dst = hk_eff.data() + static_cast<std::size_t>(ik) * mm;
                for (std::size_t ab = 0; ab < mm; ++ab) {
                    dst[ab] = src[ab] + hf_mat.data()[ab];
                }
            }
        };

        auto store_hf_outputs = [&](const RowMatXcd& hf_mat, const RowMatXcd& dm_mat) {
            res.sigma_static.resize(mm);
            res.density_matrix.resize(mm);
            res.reference_density_matrix.resize(mm);
            res.noninteracting_density_matrix.resize(mm);
            res.h_k_effective.resize(hk_elems);
            std::memcpy(res.sigma_static.data(), hf_mat.data(), mm * sizeof(cd));
            std::memcpy(res.density_matrix.data(), dm_mat.data(), mm * sizeof(cd));
            std::memcpy(res.reference_density_matrix.data(), d_ref.data(), mm * sizeof(cd));
            std::memcpy(res.noninteracting_density_matrix.data(), d_free.data(), mm * sizeof(cd));
            std::memcpy(res.h_k_effective.data(), hk_eff.data(), hk_elems * sizeof(cd));
        };

        // Case A: Pure static Hartree-Fock (`dynamic == false`, zero intermediate bubble FFTs!)
        if (!opts.dynamic) {
            RowMatXcd hf = RowMatXcd::Zero(m, m);
            double mu = mu_free;
            bool have_green_for_hf = true;
            if (opts.has_initial_sigma_static && opts.initial_sigma_static_ptr != nullptr) {
                hf = Eigen::Map<const RowMatXcd>(opts.initial_sigma_static_ptr, m, m);
                hf = (0.5 * (hf + hf.adjoint())).eval();
                mu = opts.initial_mu;
                have_green_for_hf = false;
                res.warm_started = true;
            }
            fill_hk_eff(hf);
            RowMatXcd dm_cur = d_free;
            FlexDiisAccelerator hf_diis(opts.diis_history, mm);
            bool hf_converged = false;
            int it_done = 0;

            for (int it = 1; it <= opts.hf_max_iter; ++it) {
                if (tls_stop_requested()) {
                    if (run_h && !run_h->in_worker_pool()) run_h->check_or_throw_stopped();
                    break;
                }
                it_done = it;
                if (!have_green_for_hf) {
                    mu = solve_mu_(model, grid, nullptr, mu, res.green.data(), 1.0e-10, hk_eff.data());
                    dm_cur = compute_density_matrix_(model, grid, res.green.data(), mu, hk_eff.data());
                    have_green_for_hf = true;
                }
                const RowMatXcd hf_new = compute_static_self_energy_(model, dm_cur - d_ref, 1.0);
                const double hf_diff = hf_new.allFinite() ? (hf_new - hf).cwiseAbs().maxCoeff() : std::numeric_limits<double>::quiet_NaN();
                res.history.push_back({1.0, static_cast<double>(it), 0.0, 0.0, 0.0, mu, hf_diff});
                if (run_h && !run_h->in_worker_pool()) {
                    run_h->publish_krylov_iter("flex_hf_scf", static_cast<int64_t>(mm), it, opts.hf_max_iter, 0.0, 1.0, hf_diff);
                }
                if (!std::isfinite(hf_diff) || !std::isfinite(mu)) {
                    hf_converged = false;
                    break;
                }
                if (hf_diff <= opts.hf_tol) {
                    hf_converged = true;
                    break;
                }
                hf_diis.step(hf.data(), hf_new.data(), opts.hf_mixing, hf.data());
                hf = (0.5 * (hf + hf.adjoint())).eval();
                fill_hk_eff(hf);
                have_green_for_hf = false;
            }

            if (!have_green_for_hf) {
                mu = solve_mu_(model, grid, nullptr, mu, res.green.data(), 1.0e-10, hk_eff.data());
                dm_cur = compute_density_matrix_(model, grid, res.green.data(), mu, hk_eff.data());
            }

            // Build dressed (= bare of H_eff) bubble and Stoner factors once at the final HF state.
            compute_g_r_tau_(model, grid, fft3, res.green.data(), mu, g_r.data(), hk_eff.data());
            if (opts.return_full_x0) {
                res.x0.resize(x0_full_elems, false);
                compute_dressed_bubble_pos_(model, grid, fft3, g_r.data(), x0_pos.data(), res.x0_jump.data(), res.x0.data());
            } else {
                compute_dressed_bubble_pos_(model, grid, fft3, g_r.data(), x0_pos.data(), res.x0_jump.data(), nullptr);
            }
            const auto [a_s, a_c] = compute_stoner_factors_(model, x0_pos.data(), 1.0);
            if (!res.history.empty()) {
                res.history.back().alpha_spin = a_s;
                res.history.back().alpha_charge = a_c;
            }

            res.mu = mu;
            res.mu_noninteracting = mu;
            res.alpha_spin = a_s;
            res.alpha_charge = a_c;
            res.alpha_spin_bare = a_s;
            res.orbital_occupations_per_spin = dm_cur.diagonal().real();
            res.converged = hf_converged;
            res.iterations = it_done;
            store_hf_outputs(hf, dm_cur);
            res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            return res;
        }

        // Case B: Joint Self-Consistent Static HF + Dynamical FLEX (`dynamic == true`)
        RowMatXcd hf_committed = RowMatXcd::Zero(m, m);
        double mu = mu_free;
        std::vector<double> targets;
        const bool has_sig_seed = (opts.has_initial_sigma && opts.initial_sigma_ptr != nullptr);
        const bool has_hf_seed = (opts.has_initial_sigma_static && opts.initial_sigma_static_ptr != nullptr);
        if (has_sig_seed || has_hf_seed) {
            if (has_sig_seed) {
                std::memcpy(res.sigma.data(), opts.initial_sigma_ptr, sig_elems * sizeof(cd));
            }
            if (has_hf_seed) {
                hf_committed = Eigen::Map<const RowMatXcd>(opts.initial_sigma_static_ptr, m, m);
                hf_committed = (0.5 * (hf_committed + hf_committed.adjoint())).eval();
            }
            fill_hk_eff(hf_committed);
            mu = solve_mu_(model, grid, res.sigma.data(), opts.initial_mu, res.green.data(), 1.0e-10, hk_eff.data());
            targets = {1.0};
            res.warm_started = true;
        } else {
            fill_hk_eff(hf_committed);
            for (double f : opts.ramp) {
                if (f > 0.0 && f <= 1.0) targets.push_back(f);
            }
            targets.push_back(1.0);
            std::sort(targets.begin(), targets.end());
            targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
            std::reverse(targets.begin(), targets.end());
        }

        KameComplexBuf sig_try(sig_elems);
        KameComplexBuf sig_new(sig_elems);
        KameComplexBuf g_try(sig_elems);

        const double w_hf = std::sqrt(static_cast<double>(nt) * static_cast<double>(nk));
        const double inv_w_hf = 1.0 / w_hf;
        const std::size_t joint_dim = sig_elems + mm;
        KameComplexBuf joint_cur(joint_dim);
        KameComplexBuf joint_new(joint_dim);

        double done_frac = 0.0;
        double mix_dyn = opts.mixing;
        double mix_hf = opts.hf_mixing;
        int n_split = 0;
        int total_it = 0;
        bool converged = true;
        double a_s = 0.0;
        double a_c = 0.0;
        // One joint iteration updates Sigma(k, i w) and Sigma^HF together, so `max_iter` is the limit per ramp
        // stage, as in the pure FLEX path; `hf_max_iter` limits the static-only loop (`dynamic == false`).
        const int step_max_iter = opts.max_iter;
        double final_frac = 1.0;  // interaction fraction of the state that is returned

        while (!targets.empty()) {
            if (tls_stop_requested()) {
                if (run_h && !run_h->in_worker_pool()) run_h->check_or_throw_stopped();
                converged = false;  // stopped inside a worker pool with ramp stages left
                if (done_frac > 0.0) final_frac = done_frac;
                break;
            }
            const double frac = targets.back();
            std::memcpy(sig_try.data(), res.sigma.data(), sig_elems * sizeof(cd));
            RowMatXcd hf_try = hf_committed;
            fill_hk_eff(hf_try);
            std::memcpy(g_try.data(), res.green.data(), sig_elems * sizeof(cd));
            double mu_try = mu;
            FlexDiisAccelerator diis(opts.diis_history, joint_dim);
            std::string status = "max_iter";

            for (int it = 0; it < step_max_iter; ++it) {
                if (tls_stop_requested()) {
                    if (run_h && !run_h->in_worker_pool()) run_h->check_or_throw_stopped();
                    break;
                }
                compute_g_r_tau_(model, grid, fft3, g_try.data(), mu_try, g_r.data(), hk_eff.data());
                compute_dressed_bubble_pos_(model, grid, fft3, g_r.data(), x0_pos.data(), res.x0_jump.data(), nullptr);
                std::tie(a_s, a_c) = compute_stoner_factors_(model, x0_pos.data(), frac);
                if (!std::isfinite(a_s) || !std::isfinite(a_c)) {
                    status = "diverged";
                    break;
                }
                if (a_s >= 1.0 || a_c >= 1.0) {
                    status = "unstable";
                    break;
                }
                compute_flex_self_energy_(model, grid, fft3, g_r.data(), x0_pos.data(), res.x0_jump.data(), frac, sig_new.data());

                auto [max_diff, max_new] = max_diff_norm_parallel_(sig_new.data(), sig_try.data(), sig_elems);
                const double dyn_diff = (std::isfinite(max_diff) && std::isfinite(max_new))
                    ? (max_diff / std::max(max_new, 1.0e-300))
                    : std::numeric_limits<double>::quiet_NaN();

                const RowMatXcd dm_try = compute_density_matrix_(model, grid, g_try.data(), mu_try, hk_eff.data());
                const RowMatXcd hf_new = compute_static_self_energy_(model, dm_try - d_ref, frac);
                const double hf_diff = hf_new.allFinite() ? (hf_new - hf_try).cwiseAbs().maxCoeff() : std::numeric_limits<double>::quiet_NaN();

                ++total_it;
                res.history.push_back({frac, static_cast<double>(it), dyn_diff, a_s, a_c, mu_try, hf_diff});
                if (run_h && !run_h->in_worker_pool()) {
                    run_h->publish_krylov_iter(
                        "flex_hf_scf",
                        static_cast<int64_t>(joint_dim),
                        total_it,
                        step_max_iter,
                        a_s,
                        1.0,
                        (std::isfinite(dyn_diff) && std::isfinite(hf_diff)) ? std::max(dyn_diff, hf_diff) : std::numeric_limits<double>::quiet_NaN()
                    );
                }
                if (!std::isfinite(dyn_diff) || !std::isfinite(hf_diff) || !std::isfinite(mu_try)) {
                    status = "diverged";
                    break;
                }
                if (dyn_diff <= opts.tol && hf_diff <= opts.hf_tol) {
                    status = "ok";
                    break;
                }

                std::memcpy(joint_cur.data(), sig_try.data(), sig_elems * sizeof(cd));
                std::memcpy(joint_new.data(), sig_new.data(), sig_elems * sizeof(cd));
                for (std::size_t ab = 0; ab < mm; ++ab) {
                    joint_cur[sig_elems + ab] = w_hf * hf_try.data()[ab];
                    joint_new[sig_elems + ab] = w_hf * hf_new.data()[ab];
                }
                diis.step_split(joint_cur.data(), joint_new.data(), sig_elems, mix_dyn, mix_hf, joint_cur.data());
                std::memcpy(sig_try.data(), joint_cur.data(), sig_elems * sizeof(cd));
                for (std::size_t ab = 0; ab < mm; ++ab) {
                    hf_try.data()[ab] = inv_w_hf * joint_cur[sig_elems + ab];
                }
                hf_try = (0.5 * (hf_try + hf_try.adjoint())).eval();
                fill_hk_eff(hf_try);
                mu_try = solve_mu_(model, grid, sig_try.data(), mu_try, g_try.data(), 1.0e-10, hk_eff.data());
            }

            if (status == "ok") {
                std::memcpy(res.sigma.data(), sig_try.data(), sig_elems * sizeof(cd));
                std::memcpy(res.green.data(), g_try.data(), sig_elems * sizeof(cd));
                hf_committed = hf_try;
                mu = mu_try;
                done_frac = frac;
                targets.pop_back();
                continue;
            }
            if (status == "unstable") {
                if (res.warm_started && done_frac == 0.0 && n_split == 0) {
                    res.warm_started = false;
                    res.sigma.set_zero();
                    hf_committed.setZero();
                    fill_hk_eff(hf_committed);
                    mu = solve_mu_(model, grid, nullptr, mu_free, res.green.data());
                    targets.clear();
                    for (double f : opts.ramp) {
                        if (f > 0.0 && f <= 1.0) targets.push_back(f);
                    }
                    targets.push_back(1.0);
                    std::sort(targets.begin(), targets.end());
                    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
                    std::reverse(targets.begin(), targets.end());
                    continue;
                }
                ++n_split;
                if (n_split > opts.max_ramp_splits || (frac - done_frac) < 1.0e-4) {
                    res.refusal_reason = "flex_stoner_unstable";
                    res.failed_fraction = frac;
                    res.last_converged_fraction = done_frac;
                    res.n_splits = n_split - 1;
                    res.alpha_spin = a_s;
                    res.alpha_charge = a_c;
                    res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                    return res;
                }
                targets.push_back(0.5 * (done_frac + frac));
                if ((frac - done_frac) < 0.02) {
                    mix_dyn = std::max(0.5 * mix_dyn, 0.05);
                    mix_hf = std::max(0.5 * mix_hf, 0.05);
                }
                continue;
            }
            if (status == "diverged") {
                converged = false;
                final_frac = (done_frac > 0.0) ? done_frac : frac;
                res.failed_fraction = frac;
                res.last_converged_fraction = done_frac;
                break;
            }
            std::memcpy(res.sigma.data(), sig_try.data(), sig_elems * sizeof(cd));
            std::memcpy(res.green.data(), g_try.data(), sig_elems * sizeof(cd));
            hf_committed = hf_try;
            mu = mu_try;
            converged = false;
            final_frac = frac;
            res.failed_fraction = frac;
            res.last_converged_fraction = done_frac;
            break;
        }

        fill_hk_eff(hf_committed);

        // Non-interacting reference of the converged effective Hamiltonian `H_0 + Sigma^HF` (using `g_try` as scratch)
        const double mu_eff0 = solve_mu_(model, grid, nullptr, mu, g_try.data(), 1.0e-10, hk_eff.data());
        compute_g_r_tau_(model, grid, fft3, g_try.data(), mu_eff0, g_r.data(), hk_eff.data());
        compute_dressed_bubble_pos_(model, grid, fft3, g_r.data(), x0_pos.data(), res.x0_jump.data(), nullptr);
        const auto [a_bare_eff, _ac_bare_eff] = compute_stoner_factors_(model, x0_pos.data(), 1.0);
        res.mu_noninteracting = mu_eff0;
        res.alpha_spin_bare = a_bare_eff;

        // Final consistent dressed bubble, Stoner factors, and density matrix of `res.green`
        compute_g_r_tau_(model, grid, fft3, res.green.data(), mu, g_r.data(), hk_eff.data());
        if (opts.return_full_x0) {
            res.x0.resize(x0_full_elems, false);
            compute_dressed_bubble_pos_(model, grid, fft3, g_r.data(), x0_pos.data(), res.x0_jump.data(), res.x0.data());
        } else {
            compute_dressed_bubble_pos_(model, grid, fft3, g_r.data(), x0_pos.data(), res.x0_jump.data(), nullptr);
        }
        // Stoner factors for the interaction strength the returned state was computed with (1 unless not converged)
        std::tie(a_s, a_c) = compute_stoner_factors_(model, x0_pos.data(), final_frac);
        const RowMatXcd dm_final = compute_density_matrix_(model, grid, res.green.data(), mu, hk_eff.data());

        res.mu = mu;
        res.alpha_spin = a_s;
        res.alpha_charge = a_c;
        res.interaction_fraction = final_frac;
        res.orbital_occupations_per_spin = dm_final.diagonal().real();
        res.converged = converged;
        res.iterations = total_it;
        store_hf_outputs(hf_committed, dm_final);
        res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return res;
    }

    // -------------------------------------------------------------------------
    // Standard Pure Dynamical FLEX (`hf_mode == "none"`)
    // -------------------------------------------------------------------------
    // Non-interacting reference mu0 and bare Stoner factor
    const double mu0 = solve_mu_(model, grid, nullptr, mu_guess, res.green.data());
    compute_g_r_tau_(model, grid, fft3, res.green.data(), mu0, g_r.data());
    compute_dressed_bubble_pos_(model, grid, fft3, g_r.data(), x0_pos.data(), res.x0_jump.data(), nullptr);
    const auto [a_bare, _ac_bare] = compute_stoner_factors_(model, x0_pos.data(), 1.0);

    res.mu_noninteracting = mu0;
    res.alpha_spin_bare = a_bare;

    double mu = mu0;
    std::vector<double> targets;
    if (opts.has_initial_sigma && opts.initial_sigma_ptr != nullptr) {
        std::memcpy(res.sigma.data(), opts.initial_sigma_ptr, sig_elems * sizeof(cd));
        mu = solve_mu_(model, grid, res.sigma.data(), opts.initial_mu, res.green.data());
        targets = {1.0};
        res.warm_started = true;
    } else {
        for (double f : opts.ramp) {
            if (f > 0.0 && f <= 1.0) targets.push_back(f);
        }
        targets.push_back(1.0);
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
        std::reverse(targets.begin(), targets.end());  // stack, smallest on top
    }

    KameComplexBuf sig_try(sig_elems);
    KameComplexBuf sig_new(sig_elems);
    KameComplexBuf g_try(sig_elems);

    double done_frac = 0.0;
    double mix = opts.mixing;
    int n_split = 0;
    int total_it = 0;
    bool converged = true;
    double a_s = 0.0;
    double a_c = 0.0;
    double final_frac = 1.0;  // interaction fraction of the state that is returned

    while (!targets.empty()) {
        if (tls_stop_requested()) {
            if (run_h && !run_h->in_worker_pool()) run_h->check_or_throw_stopped();
            converged = false;  // stopped inside a worker pool with ramp stages left
            if (done_frac > 0.0) final_frac = done_frac;
            break;
        }
        const double frac = targets.back();
        std::memcpy(sig_try.data(), res.sigma.data(), sig_elems * sizeof(cd));
        std::memcpy(g_try.data(), res.green.data(), sig_elems * sizeof(cd));
        double mu_try = mu;
        FlexDiisAccelerator diis(opts.diis_history, sig_elems);
        std::string status = "max_iter";

        for (int it = 0; it < opts.max_iter; ++it) {
            if (tls_stop_requested()) {
                if (run_h && !run_h->in_worker_pool()) run_h->check_or_throw_stopped();
                break;
            }
            compute_g_r_tau_(model, grid, fft3, g_try.data(), mu_try, g_r.data());
            compute_dressed_bubble_pos_(model, grid, fft3, g_r.data(), x0_pos.data(), res.x0_jump.data(), nullptr);
            std::tie(a_s, a_c) = compute_stoner_factors_(model, x0_pos.data(), frac);
            if (!std::isfinite(a_s) || !std::isfinite(a_c)) {
                status = "diverged";
                break;
            }
            if (a_s >= 1.0 || a_c >= 1.0) {
                status = "unstable";
                break;
            }
            compute_flex_self_energy_(model, grid, fft3, g_r.data(), x0_pos.data(), res.x0_jump.data(), frac, sig_new.data());

            auto [max_diff, max_new] = max_diff_norm_parallel_(sig_new.data(), sig_try.data(), sig_elems);
            const double diff = (std::isfinite(max_diff) && std::isfinite(max_new))
                ? (max_diff / std::max(max_new, 1.0e-300))
                : std::numeric_limits<double>::quiet_NaN();

            if (!std::isfinite(diff)) {
                ++total_it;
                res.history.push_back({frac, static_cast<double>(it), diff, a_s, a_c, mu_try});
                status = "diverged";
                break;
            }

            diis.step(sig_try.data(), sig_new.data(), mix, sig_try.data());
            mu_try = solve_mu_(model, grid, sig_try.data(), mu_try, g_try.data());
            ++total_it;
            res.history.push_back({frac, static_cast<double>(it), diff, a_s, a_c, mu_try});

            if (run_h && !run_h->in_worker_pool()) {
                run_h->publish_krylov_iter("flex_scf", static_cast<int64_t>(sig_elems), total_it, opts.max_iter, a_s, 1.0, diff);
            }
            if (!std::isfinite(mu_try)) {
                status = "diverged";
                break;
            }
            if (diff <= opts.tol) {
                status = "ok";
                break;
            }
        }

        if (status == "ok") {
            std::memcpy(res.sigma.data(), sig_try.data(), sig_elems * sizeof(cd));
            std::memcpy(res.green.data(), g_try.data(), sig_elems * sizeof(cd));
            mu = mu_try;
            done_frac = frac;
            targets.pop_back();
            continue;
        }
        if (status == "unstable") {
            // If a warm-started point was unstable at fraction = 1, fall back once to cold ramp!
            if (res.warm_started && done_frac == 0.0 && n_split == 0) {
                res.warm_started = false;
                res.sigma.set_zero();
                mu = solve_mu_(model, grid, nullptr, mu0, res.green.data());
                targets.clear();
                for (double f : opts.ramp) {
                    if (f > 0.0 && f <= 1.0) targets.push_back(f);
                }
                targets.push_back(1.0);
                std::sort(targets.begin(), targets.end());
                targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
                std::reverse(targets.begin(), targets.end());
                continue;
            }
            ++n_split;
            if (n_split > opts.max_ramp_splits || (frac - done_frac) < 1.0e-4) {
                res.refusal_reason = "flex_stoner_unstable";
                res.failed_fraction = frac;
                res.last_converged_fraction = done_frac;
                res.n_splits = n_split - 1;
                res.alpha_spin = a_s;
                res.alpha_charge = a_c;
                res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                return res;
            }
            targets.push_back(0.5 * (done_frac + frac));
            if ((frac - done_frac) < 0.02) {
                mix = std::max(0.5 * mix, 0.05);
            }
            continue;
        }
        if (status == "diverged") {
            converged = false;
            final_frac = (done_frac > 0.0) ? done_frac : frac;
            res.failed_fraction = frac;
            res.last_converged_fraction = done_frac;
            break;
        }
        std::memcpy(res.sigma.data(), sig_try.data(), sig_elems * sizeof(cd));
        std::memcpy(res.green.data(), g_try.data(), sig_elems * sizeof(cd));
        mu = mu_try;
        converged = false;
        final_frac = frac;
        res.failed_fraction = frac;
        res.last_converged_fraction = done_frac;
        break;
    }

    // Final consistent bubble, Stoner factors, and orbital occupations
    compute_g_r_tau_(model, grid, fft3, res.green.data(), mu, g_r.data());
    if (opts.return_full_x0) {
        res.x0.resize(x0_full_elems, false);
        compute_dressed_bubble_pos_(model, grid, fft3, g_r.data(), x0_pos.data(), res.x0_jump.data(), res.x0.data());
    } else {
        compute_dressed_bubble_pos_(model, grid, fft3, g_r.data(), x0_pos.data(), res.x0_jump.data(), nullptr);
    }
    // Stoner factors for the interaction strength the returned state was computed with (1 unless not converged)
    std::tie(a_s, a_c) = compute_stoner_factors_(model, x0_pos.data(), final_frac);
    res.mu = mu;
    res.alpha_spin = a_s;
    res.alpha_charge = a_c;
    res.interaction_fraction = final_frac;
    res.orbital_occupations_per_spin = compute_density_(model, grid, res.green.data(), mu).second;
    res.converged = converged;
    res.iterations = total_it;
    res.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return res;
}

// Precomputed C++20 linear gap operator `Delta -> -(kT/N) sum M F[Delta]` + Pauli projection.
class FlexGapOperatorCpp {
public:
    using cd = std::complex<double>;

    struct PairTerm {
        int a = 0;
        int b = 0;
        int i = 0;
        int j = 0;
        int c = 0;
        int d = 0;
    };

    FlexGapOperatorCpp(
        const FlexModelInputCpp& model,
        const cd* green_ptr,
        const cd* x0_full_or_pos_ptr,
        bool x0_is_pos_only,
        const cd* x0_jump_ptr,
        const std::string& channel,
        const std::string& vertex
    )
        : model_(model),
          grid_(model.kT, model.n_freq),
          fft3_(model.n1, model.n2, model.n3),
          channel_(channel),
          vertex_(vertex),
          sign_((channel == "singlet") ? 1.0 : -1.0),
          dynamic_(vertex == "dynamic") {
        using namespace flex_detail;
        if (channel_ != "singlet" && channel_ != "triplet") {
            throw std::invalid_argument("FlexGapOperatorCpp: channel must be 'singlet' or 'triplet'");
        }
        if (vertex_ != "dynamic" && vertex_ != "static" && vertex_ != "bare") {
            throw std::invalid_argument("FlexGapOperatorCpp: vertex must be 'dynamic', 'static', or 'bare'");
        }
        const int nt = grid_.n_tau;
        const int n_pos = grid_.n_freq + 1;
        const int nk = model_.nk_total();
        const int m = model_.num_orb;
        const int p_dim = model_.num_pairs;
        const std::size_t mm = static_cast<std::size_t>(m * m);
        const std::size_t pp = static_cast<std::size_t>(p_dim * p_dim);
        const std::size_t g_elems = static_cast<std::size_t>(nt) * static_cast<std::size_t>(nk) * mm;

        green_.resize(g_elems);
        std::memcpy(green_.data(), green_ptr, g_elems * sizeof(cd));
        g_rev_t_.resize(g_elems);
        parallel_for_chunks_flex(
            static_cast<std::size_t>(nt),
            2,
            static_cast<int64_t>(g_elems),
            8192,
            [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                for (std::size_t l = lo; l < hi; ++l) {
                    const int l_rev = nt - 1 - static_cast<int>(l);
                    for (int ik = 0; ik < nk; ++ik) {
                        const int mk = fft3_.minus_index(ik);
                        const cd* src = green_.data() + (static_cast<std::size_t>(l_rev * nk + mk)) * mm;
                        cd* dst = g_rev_t_.data() + (l * static_cast<std::size_t>(nk) + static_cast<std::size_t>(ik)) * mm;
                        for (int a = 0; a < m; ++a) {
                            for (int b = 0; b < m; ++b) {
                                dst[a * m + b] = src[b * m + a];
                            }
                        }
                    }
                }
            }
        );

        const double c_spin = (channel_ == "singlet") ? 1.5 : -0.5;
        const double c_charge = -0.5;

        // m_inf(q) = u_bare + c_spin * (u_s(q) - u_spin_local) + 0.5 * (u_c(q) - u_charge_local)
        inf_r_.resize(static_cast<std::size_t>(nk) * pp);
        Eigen::Map<const RowMatXcd> ub_loc(model_.u_bare_local.data(), p_dim, p_dim);
        Eigen::Map<const RowMatXcd> us_loc(model_.u_spin_local.data(), p_dim, p_dim);
        Eigen::Map<const RowMatXcd> uc_loc(model_.u_charge_local.data(), p_dim, p_dim);
        for (int iq = 0; iq < nk; ++iq) {
            const cd* us_ptr = model_.u_is_q_dependent
                                   ? (model_.u_spin_q.data() + static_cast<std::size_t>(iq) * pp)
                                   : model_.u_spin_local.data();
            const cd* uc_ptr = model_.u_is_q_dependent
                                   ? (model_.u_charge_q.data() + static_cast<std::size_t>(iq) * pp)
                                   : model_.u_charge_local.data();
            Eigen::Map<const RowMatXcd> us_q(us_ptr, p_dim, p_dim);
            Eigen::Map<const RowMatXcd> uc_q(uc_ptr, p_dim, p_dim);
            Eigen::Map<RowMatXcd> minf_q(inf_r_.data() + static_cast<std::size_t>(iq) * pp, p_dim, p_dim);
            minf_q = ub_loc + c_spin * (us_q - us_loc) + 0.5 * (uc_q - uc_loc);
        }

        if (vertex_ == "static") {
            parallel_for_chunks_flex(
                static_cast<std::size_t>(nk),
                4,
                static_cast<int64_t>(nk) * static_cast<int64_t>(p_dim * p_dim * p_dim),
                1024,
                [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                    Eigen::PartialPivLU<RowMatXcd> lu(p_dim);
                    RowMatXcd eye = RowMatXcd::Identity(p_dim, p_dim);
                    RowMatXcd lhs(p_dim, p_dim), cs(p_dim, p_dim), cc(p_dim, p_dim);
                    for (std::size_t iq = lo; iq < hi; ++iq) {
                        const cd* us_ptr = model_.u_is_q_dependent
                                               ? (model_.u_spin_q.data() + iq * pp)
                                               : model_.u_spin_local.data();
                        const cd* uc_ptr = model_.u_is_q_dependent
                                               ? (model_.u_charge_q.data() + iq * pp)
                                               : model_.u_charge_local.data();
                        Eigen::Map<const RowMatXcd> us_q(us_ptr, p_dim, p_dim);
                        Eigen::Map<const RowMatXcd> uc_q(uc_ptr, p_dim, p_dim);
                        Eigen::Map<const RowMatXcd> x0_q(x0_full_or_pos_ptr + iq * pp, p_dim, p_dim);
                        lhs = eye - x0_q * us_q;
                        lu.compute(lhs);
                        cs.noalias() = lu.solve(x0_q);
                        lhs = eye + x0_q * uc_q;
                        lu.compute(lhs);
                        cc.noalias() = lu.solve(x0_q);
                        Eigen::Map<RowMatXcd> minf_q(inf_r_.data() + iq * pp, p_dim, p_dim);
                        minf_q.noalias() += c_spin * (us_q * cs * us_q) + c_charge * (uc_q * cc * uc_q);
                    }
                }
            );
        } else if (vertex_ == "dynamic") {
            // Solve dynamic pairing vertex at m = 0..N (positive + Nyquist)
            KameComplexBuf dyn_pos(static_cast<std::size_t>(n_pos) * static_cast<std::size_t>(nk) * pp);
            KameComplexBuf dyn_jump(static_cast<std::size_t>(nk) * pp);
            parallel_for_chunks_flex(
                static_cast<std::size_t>(nk),
                4,
                static_cast<int64_t>(nk) * static_cast<int64_t>(p_dim * p_dim * p_dim),
                1024,
                [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                    for (std::size_t iq = lo; iq < hi; ++iq) {
                        const cd* us_ptr = model_.u_is_q_dependent
                                               ? (model_.u_spin_q.data() + iq * pp)
                                               : model_.u_spin_local.data();
                        const cd* uc_ptr = model_.u_is_q_dependent
                                               ? (model_.u_charge_q.data() + iq * pp)
                                               : model_.u_charge_local.data();
                        Eigen::Map<const RowMatXcd> us_q(us_ptr, p_dim, p_dim);
                        Eigen::Map<const RowMatXcd> uc_q(uc_ptr, p_dim, p_dim);
                        Eigen::Map<const RowMatXcd> jmp_q(x0_jump_ptr + iq * pp, p_dim, p_dim);
                        Eigen::Map<RowMatXcd> dj_q(dyn_jump.data() + iq * pp, p_dim, p_dim);
                        dj_q.noalias() = c_spin * (us_q * jmp_q * us_q) + c_charge * (uc_q * jmp_q * uc_q);
                    }
                }
            );

            struct DynTls {
                Eigen::PartialPivLU<RowMatXcd> lu;
                RowMatXcd eye, lhs, cs, cc;
                explicit DynTls(int p) : lu(p), eye(RowMatXcd::Identity(p, p)), lhs(p, p), cs(p, p), cc(p, p) {}
            };
            const std::size_t mq_tot = static_cast<std::size_t>(n_pos) * static_cast<std::size_t>(nk);
            parallel_for_workers(
                mq_tot,
                [p_dim]() { return DynTls(p_dim); },
                [&](std::size_t mq_idx, DynTls& tls) {
                    const std::size_t iq = mq_idx % static_cast<std::size_t>(nk);
                    const cd* us_ptr = model_.u_is_q_dependent
                                           ? (model_.u_spin_q.data() + iq * pp)
                                           : model_.u_spin_local.data();
                    const cd* uc_ptr = model_.u_is_q_dependent
                                           ? (model_.u_charge_q.data() + iq * pp)
                                           : model_.u_charge_local.data();
                    Eigen::Map<const RowMatXcd> us_q(us_ptr, p_dim, p_dim);
                    Eigen::Map<const RowMatXcd> uc_q(uc_ptr, p_dim, p_dim);
                    // Both full x0 (`2N * Nk * P * P`) and `x0_pos` (`(N+1) * Nk * P * P`) share indices 0..N identically!
                    (void)x0_is_pos_only;
                    Eigen::Map<const RowMatXcd> x0_q(x0_full_or_pos_ptr + mq_idx * pp, p_dim, p_dim);
                    tls.lhs = tls.eye - x0_q * us_q;
                    tls.lu.compute(tls.lhs);
                    tls.cs.noalias() = tls.lu.solve(x0_q);
                    tls.lhs = tls.eye + x0_q * uc_q;
                    tls.lu.compute(tls.lhs);
                    tls.cc.noalias() = tls.lu.solve(x0_q);
                    Eigen::Map<RowMatXcd> dst_q(dyn_pos.data() + mq_idx * pp, p_dim, p_dim);
                    dst_q.noalias() = c_spin * (us_q * tls.cs * us_q) + c_charge * (uc_q * tls.cc * uc_q);
                }
            );

            dyn_r_.resize(static_cast<std::size_t>(nt + 1) * static_cast<std::size_t>(nk) * pp);
            struct BosTls {
                KameComplexBuf delta_m;
                KameComplexBuf sub_sc;
                KameComplexBuf k_line;
                KameComplexBuf fft3_sc;
                BosTls(int nt_in, std::size_t sub_sz, int nk_in, std::size_t f3_sz)
                    : delta_m(static_cast<std::size_t>(nt_in)),
                      sub_sc(sub_sz),
                      k_line(static_cast<std::size_t>(nk_in)),
                      fft3_sc(f3_sz) {}
            };
            if (pp == 1) {
                for (std::size_t pq_idx = 0; pq_idx < pp; ++pq_idx) {
                    const int i_p = static_cast<int>(pq_idx / static_cast<std::size_t>(p_dim));
                    const int j_p = static_cast<int>(pq_idx % static_cast<std::size_t>(p_dim));
                    const std::size_t qp_idx = static_cast<std::size_t>(j_p * p_dim + i_p);
                    parallel_for_chunks_flex(
                        static_cast<std::size_t>(nk),
                        4,
                        static_cast<int64_t>(nk) * static_cast<int64_t>(nt),
                        4096,
                        [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                            KameComplexBuf delta_m(static_cast<std::size_t>(nt));
                            KameComplexBuf sub_sc(grid_.fft_tau.scratch_len());
                            for (std::size_t iq = lo; iq < hi; ++iq) {
                                const cd c1 = dyn_jump[iq * pp + pq_idx];
                                delta_m[0] = dyn_pos[iq * pp + pq_idx];
                                for (int m_idx = 1; m_idx < grid_.n_freq; ++m_idx) {
                                    const cd dm = dyn_pos[(static_cast<std::size_t>(m_idx) * static_cast<std::size_t>(nk) + iq) * pp + pq_idx];
                                    const cd dm_qp = dyn_pos[(static_cast<std::size_t>(m_idx) * static_cast<std::size_t>(nk) + iq) * pp + qp_idx];
                                    delta_m[static_cast<std::size_t>(m_idx)] =
                                        dm - c1 * grid_.inv_iw_bos[static_cast<std::size_t>(m_idx)];
                                    delta_m[static_cast<std::size_t>(nt - m_idx)] =
                                        std::conj(dm_qp) - c1 * grid_.inv_iw_bos[static_cast<std::size_t>(nt - m_idx)];
                                }
                                const cd c1_qp = dyn_jump[iq * pp + qp_idx];
                                const cd nyq_pq =
                                    dyn_pos[(static_cast<std::size_t>(grid_.n_freq) * static_cast<std::size_t>(nk) + iq) * pp + pq_idx] -
                                    c1 * grid_.inv_iw_bos[static_cast<std::size_t>(grid_.n_freq)];
                                const cd nyq_qp =
                                    dyn_pos[(static_cast<std::size_t>(grid_.n_freq) * static_cast<std::size_t>(nk) + iq) * pp + qp_idx] -
                                    c1_qp * grid_.inv_iw_bos[static_cast<std::size_t>(grid_.n_freq)];
                                delta_m[static_cast<std::size_t>(grid_.n_freq)] = 0.5 * (nyq_pq + std::conj(nyq_qp));
                                grid_.boson_delta_to_tau_1d(
                                    delta_m.data(),
                                    c1,
                                    dyn_r_.data() + iq * pp + pq_idx,
                                    static_cast<std::size_t>(nk) * pp,
                                    sub_sc.data()
                                );
                            }
                        }
                    );
                    if (nk > 1) {
                        parallel_for_chunks_flex(
                            static_cast<std::size_t>(nt + 1),
                            4,
                            static_cast<int64_t>(nt + 1) * static_cast<int64_t>(nk),
                            4096,
                            [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                                KameComplexBuf k_line(static_cast<std::size_t>(nk));
                                KameComplexBuf fft3_sc(fft3_.scratch_len());
                                for (std::size_t j_t = lo; j_t < hi; ++j_t) {
                                    cd* base = dyn_r_.data() + j_t * static_cast<std::size_t>(nk) * pp + pq_idx;
                                    for (int iq = 0; iq < nk; ++iq) {
                                        k_line[static_cast<std::size_t>(iq)] = base[static_cast<std::size_t>(iq) * pp];
                                    }
                                    fft3_.exec(k_line.data(), true, fft3_sc.data());
                                    for (int ir = 0; ir < nk; ++ir) {
                                        base[static_cast<std::size_t>(ir) * pp] = k_line[static_cast<std::size_t>(ir)];
                                    }
                                }
                            }
                        );
                    }
                }
            } else {
                parallel_for_workers(
                    pp,
                    [&]() { return BosTls(nt, grid_.fft_tau.scratch_len(), nk, fft3_.scratch_len()); },
                    [&](std::size_t pq_idx, BosTls& tls) {
                        const int i_p = static_cast<int>(pq_idx / static_cast<std::size_t>(p_dim));
                        const int j_p = static_cast<int>(pq_idx % static_cast<std::size_t>(p_dim));
                        const std::size_t qp_idx = static_cast<std::size_t>(j_p * p_dim + i_p);
                        for (int iq = 0; iq < nk; ++iq) {
                            const cd c1 = dyn_jump[static_cast<std::size_t>(iq) * pp + pq_idx];
                            tls.delta_m[0] = dyn_pos[static_cast<std::size_t>(iq) * pp + pq_idx];
                            for (int m_idx = 1; m_idx < grid_.n_freq; ++m_idx) {
                                const cd dm = dyn_pos[(static_cast<std::size_t>(m_idx * nk + iq)) * pp + pq_idx];
                                const cd dm_qp = dyn_pos[(static_cast<std::size_t>(m_idx * nk + iq)) * pp + qp_idx];
                                tls.delta_m[static_cast<std::size_t>(m_idx)] =
                                    dm - c1 * grid_.inv_iw_bos[static_cast<std::size_t>(m_idx)];
                                tls.delta_m[static_cast<std::size_t>(nt - m_idx)] =
                                    std::conj(dm_qp) - c1 * grid_.inv_iw_bos[static_cast<std::size_t>(nt - m_idx)];
                            }
                            const cd c1_qp = dyn_jump[static_cast<std::size_t>(iq) * pp + qp_idx];
                            const cd nyq_pq =
                                dyn_pos[(static_cast<std::size_t>(grid_.n_freq * nk + iq)) * pp + pq_idx] -
                                c1 * grid_.inv_iw_bos[static_cast<std::size_t>(grid_.n_freq)];
                            const cd nyq_qp =
                                dyn_pos[(static_cast<std::size_t>(grid_.n_freq * nk + iq)) * pp + qp_idx] -
                                c1_qp * grid_.inv_iw_bos[static_cast<std::size_t>(grid_.n_freq)];
                            tls.delta_m[static_cast<std::size_t>(grid_.n_freq)] = 0.5 * (nyq_pq + std::conj(nyq_qp));

                            grid_.boson_delta_to_tau_1d(
                                tls.delta_m.data(),
                                c1,
                                dyn_r_.data() + static_cast<std::size_t>(iq) * pp + pq_idx,
                                static_cast<std::size_t>(nk) * pp,
                                tls.sub_sc.data()
                            );
                        }
                        if (nk > 1) {
                            for (int j_t = 0; j_t <= nt; ++j_t) {
                                cd* base = dyn_r_.data() + static_cast<std::size_t>(j_t * nk) * pp + pq_idx;
                                for (int iq = 0; iq < nk; ++iq) {
                                    tls.k_line[static_cast<std::size_t>(iq)] = base[static_cast<std::size_t>(iq) * pp];
                                }
                                fft3_.exec(tls.k_line.data(), true, tls.fft3_sc.data());
                                for (int ir = 0; ir < nk; ++ir) {
                                    base[static_cast<std::size_t>(ir) * pp] = tls.k_line[static_cast<std::size_t>(ir)];
                                }
                            }
                        }
                    }
                );
            }
        }

        // Spatial ifft3 on inf_r_ (q -> r)
        if (nk > 1) {
            parallel_for_chunks_flex(
                pp,
                1,
                static_cast<int64_t>(pp) * static_cast<int64_t>(nk),
                4096,
                [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                    KameComplexBuf k_line(static_cast<std::size_t>(nk));
                    KameComplexBuf fft3_sc(fft3_.scratch_len());
                    for (std::size_t pq_idx = lo; pq_idx < hi; ++pq_idx) {
                        for (int iq = 0; iq < nk; ++iq) {
                            k_line[static_cast<std::size_t>(iq)] = inf_r_[static_cast<std::size_t>(iq) * pp + pq_idx];
                        }
                        fft3_.exec(k_line.data(), true, fft3_sc.data());
                        for (int ir = 0; ir < nk; ++ir) {
                            inf_r_[static_cast<std::size_t>(ir) * pp + pq_idx] = k_line[static_cast<std::size_t>(ir)];
                        }
                    }
                }
            );
        }

        // Active non-zero pair terms: (a = second[i], b = first[j], i, j, c = first[i], d = second[j])
        for (int i = 0; i < p_dim; ++i) {
            for (int j = 0; j < p_dim; ++j) {
                const std::size_t ij = static_cast<std::size_t>(i * p_dim + j);
                double max_inf = 0.0;
                for (int ir = 0; ir < nk; ++ir) {
                    max_inf = std::max(max_inf, std::abs(inf_r_[static_cast<std::size_t>(ir) * pp + ij]));
                }
                double max_dyn = 0.0;
                if (dynamic_) {
                    for (int jt = 0; jt <= nt && max_dyn == 0.0; ++jt) {
                        for (int ir = 0; ir < nk; ++ir) {
                            max_dyn = std::max(
                                max_dyn,
                                std::abs(dyn_r_[(static_cast<std::size_t>(jt * nk + ir)) * pp + ij])
                            );
                        }
                    }
                }
                if (max_inf > 0.0 || max_dyn > 0.0) {
                    pair_terms_.push_back({
                        model_.pair_second[static_cast<std::size_t>(i)],
                        model_.pair_first[static_cast<std::size_t>(j)],
                        i,
                        j,
                        model_.pair_first[static_cast<std::size_t>(i)],
                        model_.pair_second[static_cast<std::size_t>(j)],
                    });
                }
            }
        }
    }

    bool is_dynamic() const noexcept { return dynamic_; }
    std::size_t size_inf() const noexcept {
        return static_cast<std::size_t>(model_.nk_total() * model_.num_orb * model_.num_orb);
    }
    std::size_t size_dyn() const noexcept {
        return dynamic_ ? (static_cast<std::size_t>(grid_.n_tau) * size_inf()) : 0;
    }
    std::size_t packed_dim() const noexcept { return size_inf() + size_dyn(); }
    int n_freq() const noexcept { return grid_.n_freq; }

    void pauli_project_inplace(cd* d_inf, cd* d_dyn) const {
        using namespace flex_detail;
        const int nt = grid_.n_tau;
        const int nk = model_.nk_total();
        const int m = model_.num_orb;
        const std::size_t mm = static_cast<std::size_t>(m * m);

        KameComplexBuf tmp_inf(size_inf());
        for (int ik = 0; ik < nk; ++ik) {
            const int mk = fft3_.minus_index(ik);
            const cd* p_k = d_inf + static_cast<std::size_t>(ik) * mm;
            const cd* p_mk = d_inf + static_cast<std::size_t>(mk) * mm;
            cd* dst = tmp_inf.data() + static_cast<std::size_t>(ik) * mm;
            for (int a = 0; a < m; ++a) {
                for (int b = 0; b < m; ++b) {
                    dst[a * m + b] = 0.5 * (p_k[a * m + b] + sign_ * p_mk[b * m + a]);
                }
            }
        }
        std::memcpy(d_inf, tmp_inf.data(), size_inf() * sizeof(cd));

        if (dynamic_ && d_dyn != nullptr) {
            KameComplexBuf tmp_dyn(size_dyn());
            parallel_for_chunks_flex(
                static_cast<std::size_t>(nt),
                2,
                static_cast<int64_t>(size_dyn()),
                8192,
                [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                    for (std::size_t l = lo; l < hi; ++l) {
                        const int l_rev = nt - 1 - static_cast<int>(l);
                        for (int ik = 0; ik < nk; ++ik) {
                            const int mk = fft3_.minus_index(ik);
                            const cd* p_lw = d_dyn + (l * static_cast<std::size_t>(nk) + static_cast<std::size_t>(ik)) * mm;
                            const cd* p_rev = d_dyn + (static_cast<std::size_t>(l_rev * nk + mk)) * mm;
                            cd* dst = tmp_dyn.data() + (l * static_cast<std::size_t>(nk) + static_cast<std::size_t>(ik)) * mm;
                            for (int a = 0; a < m; ++a) {
                                for (int b = 0; b < m; ++b) {
                                    dst[a * m + b] = 0.5 * (p_lw[a * m + b] + sign_ * p_rev[b * m + a]);
                                }
                            }
                        }
                    }
                }
            );
            std::memcpy(d_dyn, tmp_dyn.data(), size_dyn() * sizeof(cd));
        }
    }

    void apply(const cd* d_inf, const cd* d_dyn, cd* out_inf, cd* out_dyn) const {
        using namespace flex_detail;
        const int nt = grid_.n_tau;
        const int nk = model_.nk_total();
        const int m = model_.num_orb;
        const int p_dim = model_.num_pairs;
        const std::size_t mm = static_cast<std::size_t>(m * m);
        const std::size_t pp = static_cast<std::size_t>(p_dim * p_dim);
        const std::size_t stride_k = static_cast<std::size_t>(nk) * mm;

        // 1. Anomalous Green's function F(k, i w_l) = G(k, i w_l) Delta(k, i w_l) G(-k, -i w_l)^T
        KameComplexBuf f_w(static_cast<std::size_t>(nt) * stride_k);
        parallel_for_workers(
            static_cast<std::size_t>(nt * nk),
            [m]() { return std::pair<RowMatXcd, RowMatXcd>(RowMatXcd(m, m), RowMatXcd(m, m)); },
            [&](std::size_t lk_idx, std::pair<RowMatXcd, RowMatXcd>& tls) {
                const std::size_t ik = lk_idx % static_cast<std::size_t>(nk);
                Eigen::Map<const RowMatXcd> g_mat(green_.data() + lk_idx * mm, m, m);
                Eigen::Map<const RowMatXcd> grt_mat(g_rev_t_.data() + lk_idx * mm, m, m);
                Eigen::Map<const RowMatXcd> dinf_mat(d_inf + ik * mm, m, m);
                if (dynamic_ && d_dyn != nullptr) {
                    tls.first = dinf_mat + Eigen::Map<const RowMatXcd>(d_dyn + lk_idx * mm, m, m);
                } else {
                    tls.first = dinf_mat;
                }
                tls.second.noalias() = g_mat * tls.first;
                Eigen::Map<RowMatXcd> fw_mat(f_w.data() + lk_idx * mm, m, m);
                fw_mat.noalias() = tls.second * grt_mat;
            }
        );

        // 2. Fermion -> tau (tail c1 = 0, c2 = -d_inf) + spatial ifft3 -> f_r[(nt + 1) * Nk * M * M]
        KameComplexBuf f_r(static_cast<std::size_t>(nt + 1) * stride_k);
        parallel_for_workers(
            stride_k,
            [&]() { return KameComplexBuf(grid_.scratch_len()); },
            [&](std::size_t kab, KameComplexBuf& sc) {
                grid_.fermion_to_tau_1d(f_w.data() + kab, stride_k, cd(0.0, 0.0), -d_inf[kab], f_r.data() + kab, stride_k, sc.data());
            }
        );
        if (nk > 1) {
            struct SpTls {
                KameComplexBuf k_line;
                KameComplexBuf sc;
                SpTls(int n, std::size_t s) : k_line(static_cast<std::size_t>(n)), sc(s) {}
            };
            parallel_for_workers(
                static_cast<std::size_t>(nt + 1) * mm,
                [&]() { return SpTls(nk, fft3_.scratch_len()); },
                [&](std::size_t jab, SpTls& tls) {
                    const std::size_t j = jab / mm;
                    const std::size_t ab = jab % mm;
                    cd* base = f_r.data() + j * stride_k + ab;
                    for (int ik = 0; ik < nk; ++ik) tls.k_line[static_cast<std::size_t>(ik)] = base[static_cast<std::size_t>(ik) * mm];
                    fft3_.exec(tls.k_line.data(), true, tls.sc.data());
                    for (int ir = 0; ir < nk; ++ir) base[static_cast<std::size_t>(ir) * mm] = tls.k_line[static_cast<std::size_t>(ir)];
                }
            );
        }

        // 3. Real-space contraction over active pair_terms_ (parallel across ir = 0..Nk-1)
        std::fill_n(out_inf, stride_k, cd(0.0, 0.0));
        KameComplexBuf new_dyn;
        if (dynamic_ && out_dyn != nullptr) {
            new_dyn.resize(static_cast<std::size_t>(nt + 1) * stride_k, true);
        }

        parallel_for_workers(
            static_cast<std::size_t>(nk),
            []() { return 0; },
            [&](std::size_t ir, int&) {
                cd* dst_inf = out_inf + ir * mm;
                const cd* fr0 = f_r.data() + ir * mm;
                const cd* minf_ir = inf_r_.data() + ir * pp;
                for (const auto& t : pair_terms_) {
                    const std::size_t ij = static_cast<std::size_t>(t.i * p_dim + t.j);
                    dst_inf[t.a * m + t.b] -= minf_ir[ij] * fr0[t.c * m + t.d];
                }
                if (dynamic_ && out_dyn != nullptr) {
                    for (int jt = 0; jt <= nt; ++jt) {
                        cd* dst_d = new_dyn.data() + (static_cast<std::size_t>(jt) * static_cast<std::size_t>(nk) + ir) * mm;
                        const cd* fr_t = f_r.data() + (static_cast<std::size_t>(jt) * static_cast<std::size_t>(nk) + ir) * mm;
                        const cd* mdyn_t = dyn_r_.data() + (static_cast<std::size_t>(jt) * static_cast<std::size_t>(nk) + ir) * pp;
                        for (const auto& t : pair_terms_) {
                            const std::size_t ij = static_cast<std::size_t>(t.i * p_dim + t.j);
                            dst_d[t.a * m + t.b] -= mdyn_t[ij] * fr_t[t.c * m + t.d];
                        }
                    }
                }
            }
        );

        // 4. Spatial fft3 (r -> k) on out_inf and new_dyn, then tau_to_fermion on new_dyn
        if (nk > 1) {
            KameComplexBuf k_line(static_cast<std::size_t>(nk));
            KameComplexBuf sc(fft3_.scratch_len());
            for (std::size_t ab = 0; ab < mm; ++ab) {
                for (int ir = 0; ir < nk; ++ir) k_line[static_cast<std::size_t>(ir)] = out_inf[static_cast<std::size_t>(ir) * mm + ab];
                fft3_.exec(k_line.data(), false, sc.data());
                for (int ik = 0; ik < nk; ++ik) out_inf[static_cast<std::size_t>(ik) * mm + ab] = k_line[static_cast<std::size_t>(ik)];
            }
            if (dynamic_ && out_dyn != nullptr) {
                struct SpTls {
                    KameComplexBuf k_line;
                    KameComplexBuf sc;
                    SpTls(int n, std::size_t s) : k_line(static_cast<std::size_t>(n)), sc(s) {}
                };
                parallel_for_workers(
                    static_cast<std::size_t>(nt + 1) * mm,
                    [&]() { return SpTls(nk, fft3_.scratch_len()); },
                    [&](std::size_t jab, SpTls& tls) {
                        const std::size_t j = jab / mm;
                        const std::size_t ab = jab % mm;
                        cd* base = new_dyn.data() + j * stride_k + ab;
                        for (int ir = 0; ir < nk; ++ir) tls.k_line[static_cast<std::size_t>(ir)] = base[static_cast<std::size_t>(ir) * mm];
                        fft3_.exec(tls.k_line.data(), false, tls.sc.data());
                        for (int ik = 0; ik < nk; ++ik) base[static_cast<std::size_t>(ik) * mm] = tls.k_line[static_cast<std::size_t>(ik)];
                    }
                );
            }
        }
        if (dynamic_ && out_dyn != nullptr) {
            parallel_for_workers(
                stride_k,
                [&]() { return KameComplexBuf(grid_.scratch_len()); },
                [&](std::size_t kab, KameComplexBuf& sc) {
                    grid_.tau_to_fermion_1d(new_dyn.data() + kab, stride_k, out_dyn + kab, stride_k, sc.data());
                }
            );
        }
    }

private:
    const FlexModelInputCpp& model_;
    flex_detail::FlexTimeGridCpp grid_;
    flex_detail::FlexFft3DPlan fft3_;
    std::string channel_;
    std::string vertex_;
    double sign_ = 1.0;
    bool dynamic_ = true;
    flex_detail::KameComplexBuf green_;
    flex_detail::KameComplexBuf g_rev_t_;
    flex_detail::KameComplexBuf inf_r_;
    flex_detail::KameComplexBuf dyn_r_;
    std::vector<PairTerm> pair_terms_;
};

// Full-orthogonalization complex Arnoldi solver for the linearized FLEX gap equation.
inline FlexGapResultCpp solve_flex_gap_cpp(
    const FlexModelInputCpp& model,
    const std::complex<double>* green_ptr,
    const std::complex<double>* x0_ptr,
    bool x0_is_pos_only,
    const std::complex<double>* x0_jump_ptr,
    const std::string& channel,
    const std::string& vertex,
    int n_eig,
    int max_iter,
    double tol,
    const std::complex<double>* x0_packed_in
) {
    using namespace flex_detail;
    const auto t_start = std::chrono::steady_clock::now();

    FlexGapOperatorCpp op(model, green_ptr, x0_ptr, x0_is_pos_only, x0_jump_ptr, channel, vertex);
    const std::size_t n_inf = op.size_inf();
    const std::size_t n_dyn = op.size_dyn();
    const std::size_t dim = n_inf + n_dyn;
    const int k_max = std::max(1, max_iter);

    KameComplexBuf start_vec(dim);
    std::memcpy(start_vec.data(), x0_packed_in, dim * sizeof(cd));
    op.pauli_project_inplace(start_vec.data(), op.is_dynamic() ? (start_vec.data() + n_inf) : nullptr);

    Eigen::Map<Eigen::VectorXcd> s_map(start_vec.data(), static_cast<Eigen::Index>(dim));
    const double s_norm = s_map.norm();
    if (!(s_norm > 0.0)) {
        throw std::invalid_argument("The starting vector vanishes after the Pauli projection.");
    }

    // Krylov basis allocated in a single 64-byte-aligned kamepoolalloc slab
    KameComplexBuf basis(static_cast<std::size_t>(k_max + 1) * dim);
    Eigen::Map<Eigen::VectorXcd>(basis.data(), static_cast<Eigen::Index>(dim)) = s_map / s_norm;

    Eigen::MatrixXcd h_mat = Eigen::MatrixXcd::Zero(k_max + 1, k_max);
    KameComplexBuf w_buf(dim);
    auto run_h = current_thread_run_handle();

    int final_it = 0;
    std::vector<int> order;
    Eigen::VectorXcd ritz_vals;
    Eigen::MatrixXcd ritz_vecs;
    Eigen::VectorXd rel_res;

    for (int it = 1; it <= k_max; ++it) {
        if (tls_stop_requested()) {
            if (run_h && !run_h->in_worker_pool()) run_h->check_or_throw_stopped();
            break;
        }
        const cd* prev_q = basis.data() + static_cast<std::size_t>(it - 1) * dim;
        op.apply(
            prev_q,
            op.is_dynamic() ? (prev_q + n_inf) : nullptr,
            w_buf.data(),
            op.is_dynamic() ? (w_buf.data() + n_inf) : nullptr
        );
        op.pauli_project_inplace(w_buf.data(), op.is_dynamic() ? (w_buf.data() + n_inf) : nullptr);

        Eigen::Map<Eigen::VectorXcd> w_vec(w_buf.data(), static_cast<Eigen::Index>(dim));
        double beta = 0.0;
        if (dim >= 32768) {
            std::array<cd, 32> loc_dot{};
            std::array<double, 32> loc_n2{};
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = 0; j < it; ++j) {
                    const cd* q_j = basis.data() + static_cast<std::size_t>(j) * dim;
                    const std::size_t nw = parallel_for_chunks_flex(
                        dim,
                        4096,
                        static_cast<int64_t>(dim),
                        32768,
                        [&](std::size_t lo, std::size_t hi, std::size_t w_idx, std::size_t) {
                            cd acc(0.0, 0.0);
                            for (std::size_t k = lo; k < hi; ++k) {
                                acc += std::conj(q_j[k]) * w_buf[k];
                            }
                            loc_dot[w_idx] = acc;
                        }
                    );
                    cd c(0.0, 0.0);
                    for (std::size_t w = 0; w < nw; ++w) c += loc_dot[w];
                    h_mat(j, it - 1) += c;
                    parallel_for_chunks_flex(
                        dim,
                        4096,
                        static_cast<int64_t>(dim),
                        32768,
                        [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                            for (std::size_t k = lo; k < hi; ++k) {
                                w_buf[k] -= c * q_j[k];
                            }
                        }
                    );
                }
            }
            const std::size_t nw = parallel_for_chunks_flex(
                dim,
                4096,
                static_cast<int64_t>(dim),
                32768,
                [&](std::size_t lo, std::size_t hi, std::size_t w_idx, std::size_t) {
                    double n2 = 0.0;
                    for (std::size_t k = lo; k < hi; ++k) n2 += std::norm(w_buf[k]);
                    loc_n2[w_idx] = n2;
                }
            );
            double n2_tot = 0.0;
            for (std::size_t w = 0; w < nw; ++w) n2_tot += loc_n2[w];
            beta = std::sqrt(n2_tot);
        } else {
            for (int pass = 0; pass < 2; ++pass) {
                for (int j = 0; j < it; ++j) {
                    Eigen::Map<const Eigen::VectorXcd> q_j(
                        basis.data() + static_cast<std::size_t>(j) * dim,
                        static_cast<Eigen::Index>(dim)
                    );
                    const cd c = q_j.dot(w_vec);  // conj(q_j) . w_vec
                    h_mat(j, it - 1) += c;
                    w_vec.noalias() -= c * q_j;
                }
            }
            beta = w_vec.norm();
        }
        h_mat(it, it - 1) = cd(beta, 0.0);

        Eigen::ComplexEigenSolver<Eigen::MatrixXcd> ces(h_mat.topLeftCorner(it, it));
        ritz_vals = ces.eigenvalues();
        ritz_vecs = ces.eigenvectors();
        final_it = it;

        const int keep = std::min(std::max(1, n_eig), it);
        std::vector<int> idx_all(static_cast<std::size_t>(it));
        std::iota(idx_all.begin(), idx_all.end(), 0);
        std::sort(idx_all.begin(), idx_all.end(), [&](int a, int b) {
            return std::real(ritz_vals(a)) > std::real(ritz_vals(b));
        });
        order.assign(idx_all.begin(), idx_all.begin() + keep);

        double scale = 1.0e-300;
        for (int j = 0; j < it; ++j) scale = std::max(scale, std::abs(ritz_vals(j)));

        rel_res.resize(keep);
        double max_abs_res = 0.0;
        for (int a = 0; a < keep; ++a) {
            const double ar = std::abs(beta * ritz_vecs(it - 1, order[static_cast<std::size_t>(a)]));
            max_abs_res = std::max(max_abs_res, ar);
            rel_res(a) = ar / scale;
        }

        if (run_h && !run_h->in_worker_pool()) {
            run_h->publish_krylov_iter(
                "flex_gap_arnoldi",
                static_cast<int64_t>(dim),
                it,
                k_max,
                std::real(ritz_vals(order[0])),
                1.0,
                rel_res.maxCoeff()
            );
        }

        if ((it >= n_eig && max_abs_res <= tol * scale) || beta <= 1.0e-13 * scale || it == k_max) {
            final_it = it;
            break;
        }
        cd* next_q = basis.data() + static_cast<std::size_t>(it) * dim;
        const double inv_beta = 1.0 / beta;
        parallel_for_chunks_flex(
            dim,
            4096,
            static_cast<int64_t>(dim),
            32768,
            [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                for (std::size_t k = lo; k < hi; ++k) next_q[k] = w_buf[k] * inv_beta;
            }
        );
    }

    const int n_found = static_cast<int>(order.size());
    FlexGapResultCpp out;
    out.channel = channel;
    out.vertex = vertex;
    out.n_found = n_found;
    out.iterations = final_it;
    out.eigenvalues.resize(n_found);
    out.eigenvalue_imaginary_parts.resize(n_found);
    out.residuals = rel_res;
    out.frequency_parity.resize(n_found);
    out.d_inf.resize(static_cast<std::size_t>(n_found) * n_inf);
    if (op.is_dynamic()) {
        out.d_dyn.resize(static_cast<std::size_t>(n_found) * n_dyn);
    }

    KameComplexBuf vec_a(dim);
    const int nf = op.n_freq();
    for (int a = 0; a < n_found; ++a) {
        const int col = order[static_cast<std::size_t>(a)];
        out.eigenvalues(a) = std::real(ritz_vals(col));
        out.eigenvalue_imaginary_parts(a) = std::imag(ritz_vals(col));

        parallel_for_chunks_flex(
            dim,
            4096,
            static_cast<int64_t>(dim) * static_cast<int64_t>(final_it),
            32768,
            [&](std::size_t lo, std::size_t hi, std::size_t, std::size_t) {
                std::fill_n(vec_a.data() + lo, hi - lo, cd(0.0, 0.0));
                for (int j = 0; j < final_it; ++j) {
                    const cd rv = ritz_vecs(j, col);
                    const cd* q_j = basis.data() + static_cast<std::size_t>(j) * dim;
                    for (std::size_t k = lo; k < hi; ++k) {
                        vec_a[k] += rv * q_j[k];
                    }
                }
            }
        );
        std::memcpy(out.d_inf.data() + static_cast<std::size_t>(a) * n_inf, vec_a.data(), n_inf * sizeof(cd));
        if (op.is_dynamic()) {
            const cd* ad_ptr = vec_a.data() + n_inf;
            std::memcpy(out.d_dyn.data() + static_cast<std::size_t>(a) * n_dyn, ad_ptr, n_dyn * sizeof(cd));
            double norm_plus2 = 0.0;
            double norm_minus2 = 0.0;
            double dot_re = 0.0;
            const cd* ai_ptr = vec_a.data();
            const cd* ad_plus = ad_ptr + static_cast<std::size_t>(nf) * n_inf;
            const cd* ad_minus = ad_ptr + static_cast<std::size_t>(nf - 1) * n_inf;
            for (std::size_t i = 0; i < n_inf; ++i) {
                const cd p_val = ai_ptr[i] + ad_plus[i];
                const cd m_val = ai_ptr[i] + ad_minus[i];
                norm_plus2 += std::norm(p_val);
                norm_minus2 += std::norm(m_val);
                dot_re += std::real(std::conj(p_val) * m_val);
            }
            const double den = std::sqrt(norm_plus2 * norm_minus2);
            out.frequency_parity(a) = (den > 0.0) ? (dot_re / den) : 0.0;
        } else {
            out.frequency_parity(a) = 1.0;
        }
    }
    out.converged = (n_found > 0 && out.residuals.maxCoeff() <= tol);
    out.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return out;
}

// Intrusive kamestm incumbent storing a converged FLEX self-energy slab & metadata per scan point.
struct FlexStmIncumbentState : public CampsStmIncumbentBase {
    local_shared_ptr<flex_detail::PooledFlexSigmaSlab> sigma_slab;
    local_shared_ptr<flex_detail::PooledFlexSigmaSlab> gap_start_slab;
    std::vector<std::complex<double>> sigma_static_vec;
    FlexScanPointResultCpp summary;
};

// Cooperative multi-point FLEX (+ optional dynamic gap) parameter continuation powered by
// lock-free `kamestm` (`CampsFieldStmNode`) and `kamepoolalloc` (`PooledFlexSigmaSlab`).
inline FlexScanStmResultCpp scan_flex_parameter_stm_cpp(
    const std::string& param_name,
    const std::vector<double>& param_values,
    const std::vector<FlexModelInputCpp>& point_models,
    const FlexRunOptionsCpp& base_opts,
    int coop_rounds,
    bool solve_gap,
    const std::string& gap_channel,
    const std::string& gap_vertex,
    int gap_n_eig,
    int gap_max_iter,
    double gap_tol,
    const std::vector<std::vector<std::complex<double>>>& gap_starts,
    int max_concurrent_points = 24
) {
    using namespace flex_detail;
    using NodeT = CampsFieldStmNode;
    using Shot = Transactional::Snapshot<NodeT>;
    using Tr = Transactional::Transaction<NodeT>;

    const auto t_start = std::chrono::steady_clock::now();
    const int n_pts = static_cast<int>(point_models.size());
    if (static_cast<int>(param_values.size()) != n_pts) {
        throw std::invalid_argument("param_values and point_models must have identical length");
    }
    if (n_pts == 0) {
        return {param_name, 0, 0, 0, 0.0, {}};
    }
    for (int i = 0; i < n_pts; ++i) {
        point_models[static_cast<std::size_t>(i)].validate();
    }

    std::vector<std::shared_ptr<NodeT>> stm_nodes(static_cast<std::size_t>(n_pts));
    Eigen::VectorXd vals_vec(n_pts);
    for (int i = 0; i < n_pts; ++i) {
        stm_nodes[static_cast<size_t>(i)].reset(NodeT::create<NodeT>());
        vals_vec(i) = param_values[static_cast<std::size_t>(i)];
    }

    auto eval_point = [&](int idx, const FlexStmIncumbentState* warm_nb) -> local_shared_ptr<FlexStmIncumbentState> {
        const auto& mod = point_models[static_cast<std::size_t>(idx)];
        const std::size_t mm_orb = static_cast<std::size_t>(mod.num_orb * mod.num_orb);
        const std::size_t hk_sz = static_cast<std::size_t>(mod.nk_total()) * mm_orb;
        const std::size_t sig_sz = static_cast<std::size_t>(2 * mod.n_freq) * hk_sz;

        FlexRunOptionsCpp opts = base_opts;
        opts.return_full_x0 = false;
        opts.has_initial_sigma = false;
        opts.initial_sigma_ptr = nullptr;
        opts.has_initial_sigma_static = false;
        opts.initial_sigma_static_ptr = nullptr;
        if (warm_nb && warm_nb->summary.converged) {
            if (opts.dynamic && warm_nb->sigma_slab && warm_nb->sigma_slab->size == sig_sz) {
                opts.has_initial_sigma = true;
                opts.initial_mu = warm_nb->summary.mu;
                opts.initial_sigma_ptr = warm_nb->sigma_slab->data_ptr;
            }
            if (opts.hf_mode != "none" && warm_nb->sigma_static_vec.size() == mm_orb) {
                opts.has_initial_sigma_static = true;
                opts.initial_mu = warm_nb->summary.mu;
                opts.initial_sigma_static_ptr = warm_nb->sigma_static_vec.data();
            }
        }

        FlexRunResultCpp r = run_flex_cpp(mod, opts);
        local_shared_ptr<FlexStmIncumbentState> inc(new FlexStmIncumbentState());
        inc->summary.param_value = param_values[static_cast<std::size_t>(idx)];

        if (!r.refusal_reason.empty()) {
            inc->summary.stable = false;
            inc->summary.refusal_reason = r.refusal_reason;
            inc->summary.converged = false;
            inc->summary.alpha_spin = r.alpha_spin;
            inc->summary.alpha_charge = r.alpha_charge;
            inc->summary.alpha_spin_bare = r.alpha_spin_bare;
            inc->summary.residual = 1.0e9;
            inc->energy = 1.0e9;
            inc->physical_energy = r.alpha_spin;
            return inc;
        }

        const double last_dyn_res = r.history.empty() ? 0.0 : r.history.back().residual;
        const double last_hf_chg = r.history.empty() ? 0.0 : r.history.back().hf_change;
        const double last_res = opts.dynamic ? ((opts.hf_mode != "none") ? std::max(last_dyn_res, last_hf_chg) : last_dyn_res) : last_hf_chg;
        if (opts.dynamic) {
            inc->sigma_slab = local_shared_ptr<PooledFlexSigmaSlab>(new PooledFlexSigmaSlab(sig_sz, r.sigma.data()));
        }
        if (opts.hf_mode != "none" && r.sigma_static.size() == mm_orb) {
            inc->sigma_static_vec.assign(r.sigma_static.data(), r.sigma_static.data() + mm_orb);
            inc->summary.sigma_static = Eigen::Map<const RowMatXcd>(r.sigma_static.data(), mod.num_orb, mod.num_orb);
            inc->summary.density_matrix = Eigen::Map<const RowMatXcd>(r.density_matrix.data(), mod.num_orb, mod.num_orb);
        }
        inc->summary.stable = true;
        inc->summary.converged = r.converged;
        inc->summary.warm_started = r.warm_started;
        inc->summary.iterations = r.iterations;
        inc->summary.mu = r.mu;
        inc->summary.mu_noninteracting = r.mu_noninteracting;
        inc->summary.alpha_spin = r.alpha_spin;
        inc->summary.alpha_charge = r.alpha_charge;
        inc->summary.alpha_spin_bare = r.alpha_spin_bare;
        inc->summary.residual = last_res;
        inc->summary.hf_change = last_hf_chg;
        inc->summary.orbital_occupations_per_spin = r.orbital_occupations_per_spin;

        // Lower `energy` in CampsStmIncumbentBase represents a better converged fixed-point residual.
        inc->energy = r.converged ? last_res : (1.0e3 + last_res);
        inc->physical_energy = r.alpha_spin;
        inc->max_bond_dim_used = r.iterations;

        if (solve_gap && r.converged && r.alpha_spin < 1.0 && r.alpha_charge < 1.0 &&
            idx < static_cast<int>(gap_starts.size()) && !gap_starts[static_cast<std::size_t>(idx)].empty()) {
            FlexTimeGridCpp grid(mod.kT, mod.n_freq);
            FlexFft3DPlan fft3(mod.n1, mod.n2, mod.n3);
            const std::size_t gr_elems = static_cast<std::size_t>(grid.n_tau + 1) * hk_sz;
            const std::size_t x0_pos_elems =
                static_cast<std::size_t>(mod.n_freq + 1) * static_cast<std::size_t>(mod.nk_total() * mod.num_pairs * mod.num_pairs);
            KameComplexBuf g_r(gr_elems);
            KameComplexBuf x0_pos(x0_pos_elems);
            const cd* hk_gap = (r.h_k_effective.size() == hk_sz) ? r.h_k_effective.data() : nullptr;
            compute_g_r_tau_(mod, grid, fft3, r.green.data(), r.mu, g_r.data(), hk_gap);
            compute_dressed_bubble_pos_(mod, grid, fft3, g_r.data(), x0_pos.data(), r.x0_jump.data(), nullptr);

            const auto& base_gstart = gap_starts[static_cast<std::size_t>(idx)];
            const cd* gstart_ptr = base_gstart.data();
            std::vector<cd> blended_gstart;
            bool used_gap_warm = false;
            if (warm_nb && warm_nb->summary.gap_converged && warm_nb->gap_start_slab &&
                warm_nb->gap_start_slab->size == base_gstart.size()) {
                double base_sq = 0.0;
                for (const cd& v : base_gstart) base_sq += std::norm(v);
                const double base_inv = (base_sq > 1.0e-300) ? (1.0 / std::sqrt(base_sq)) : 0.0;
                blended_gstart.resize(base_gstart.size());
                const cd* warm_p = warm_nb->gap_start_slab->data_ptr;
                for (std::size_t k = 0; k < base_gstart.size(); ++k) {
                    blended_gstart[k] = warm_p[k] + (0.03 * base_inv) * base_gstart[k];
                }
                gstart_ptr = blended_gstart.data();
                used_gap_warm = true;
            }

            FlexGapResultCpp gsol = solve_flex_gap_cpp(
                mod,
                r.green.data(),
                x0_pos.data(),
                true,
                r.x0_jump.data(),
                gap_channel,
                gap_vertex,
                gap_n_eig,
                gap_max_iter,
                gap_tol,
                gstart_ptr
            );
            inc->summary.gap_eigenvalues = gsol.eigenvalues;
            inc->summary.gap_residuals = gsol.residuals;
            inc->summary.gap_frequency_parity = gsol.frequency_parity;
            inc->summary.gap_converged = gsol.converged;
            inc->summary.gap_iterations = gsol.iterations;
            inc->summary.gap_warm_started = used_gap_warm;

            if (gsol.converged && gsol.n_found > 0) {
                const bool is_dyn_gap = (gap_vertex == "dynamic") && (base_gstart.size() == hk_sz + sig_sz);
                std::vector<cd> packed_warm(base_gstart.size(), cd(0.0, 0.0));
                for (int a = 0; a < gsol.n_found; ++a) {
                    const double wt = std::pow(0.45, static_cast<double>(a));
                    const cd* inf_a = gsol.d_inf.data() + static_cast<std::size_t>(a) * hk_sz;
                    for (std::size_t k = 0; k < hk_sz; ++k) {
                        packed_warm[k] += wt * inf_a[k];
                    }
                    if (is_dyn_gap && gsol.d_dyn.size() >= static_cast<std::size_t>(a + 1) * sig_sz) {
                        const cd* dyn_a = gsol.d_dyn.data() + static_cast<std::size_t>(a) * sig_sz;
                        for (std::size_t k = 0; k < sig_sz; ++k) {
                            packed_warm[hk_sz + k] += wt * dyn_a[k];
                        }
                    }
                }
                double w_sq = 0.0;
                for (const cd& v : packed_warm) w_sq += std::norm(v);
                if (w_sq > 1.0e-300) {
                    const double w_inv = 1.0 / std::sqrt(w_sq);
                    for (cd& v : packed_warm) v *= w_inv;
                    inc->gap_start_slab = local_shared_ptr<PooledFlexSigmaSlab>(
                        new PooledFlexSigmaSlab(packed_warm.size(), packed_warm.data())
                    );
                }
            }
        }
        return inc;
    };

    const unsigned hw = effective_worker_threads();
    const unsigned cap_w = static_cast<unsigned>(std::clamp(max_concurrent_points, 1, 24));
    const unsigned max_w = std::min(hw, cap_w);
    auto run_h = current_thread_run_handle();
    const int total_coop_tasks = (n_pts >= 2 && coop_rounds > 0) ? (coop_rounds * 2 * (n_pts - 1)) : 0;
    const int grand_total = n_pts + total_coop_tasks;
    auto done_p1 = std::make_shared<std::atomic<int>>(0);

    if (run_h) {
        run_h->attach_camps_scan(param_name, vals_vec, 1.0, stm_nodes, grand_total);
        run_h->set_scan_phase("phase1_flex_stm_wavefront", 0, done_p1, grand_total);
    }

    // Phase 1: Lock-free work-stealing queue with opportunistic O(1) wait-free neighbor Snapshot warm-start!
    auto task_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 2048>>();
    for (int i = 0; i < n_pts; ++i) {
        task_q->push(static_cast<uint64_t>(i + 1));
    }

    std::mutex exc_mtx;
    std::exception_ptr worker_exc = nullptr;
    std::atomic<bool> has_exc{false};

    const int nw1 = std::min(n_pts, static_cast<int>(max_w));
    auto phase1_worker = [&]() {
        StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
        ScopedParallelNestingGuard nest_guard(nw1 > 1);
        FlexParallelDepthGuard depth_guard(nw1 > 1);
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

                // Wait-free STM snapshot of adjacent neighbors (i - 1, i + 1) to steal a converged self-energy seed!
                local_shared_ptr<CampsStmIncumbentBase> best_nb;
                for (int nb : {i - 1, i + 1}) {
                    if (nb < 0 || nb >= n_pts) continue;
                    Shot shot(*stm_nodes[static_cast<std::size_t>(nb)]);
                    auto cand_nb = shot[*stm_nodes[static_cast<std::size_t>(nb)]].incumbent;
                    if (cand_nb) {
                        const auto* fst = static_cast<const FlexStmIncumbentState*>(cand_nb.get());
                        if (fst->summary.converged && (!best_nb || fst->energy < best_nb->energy)) {
                            best_nb = cand_nb;
                        }
                    }
                }

                auto cand = eval_point(i, static_cast<const FlexStmIncumbentState*>(best_nb.get()));
                if (has_exc.load(std::memory_order_acquire) || (run_h && run_h->stop_requested())) break;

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
        pool.reserve(static_cast<std::size_t>(std::max(0, nw1 - 1)));
        for (int w = 1; w < nw1; ++w) pool.emplace_back(phase1_worker);
        phase1_worker();
        for (auto& th : pool) th.join();
    }
    if (worker_exc) std::rethrow_exception(worker_exc);
    if (run_h) run_h->check_or_throw_stopped();

    // Phase 2: Bidirectional cooperative STM continuation rescuing unconverged / ramp-refused points
    // or tightening residuals using newly converged neighbors.
    if (n_pts >= 2 && coop_rounds > 0) {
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
                run_h->set_scan_phase("phase2_cooperative_flex_stm", n_pts + rd * ccnt, done_c, grand_total);
            }
            const int nwc = std::min(ccnt, static_cast<int>(max_w));
            auto coop_worker = [&]() {
                StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
                ScopedParallelNestingGuard nest_guard(nwc > 1);
                FlexParallelDepthGuard depth_guard(nwc > 1);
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

                        local_shared_ptr<CampsStmIncumbentBase> cur_base, nb_base;
                        {
                            Shot s_i(*stm_nodes[static_cast<std::size_t>(i)]);
                            cur_base = s_i[*stm_nodes[static_cast<std::size_t>(i)]].incumbent;
                        }
                        {
                            Shot s_nb(*stm_nodes[static_cast<std::size_t>(nb)]);
                            nb_base = s_nb[*stm_nodes[static_cast<std::size_t>(nb)]].incumbent;
                        }
                        if (nb_base) {
                            const auto* nb_st = static_cast<const FlexStmIncumbentState*>(nb_base.get());
                            const auto* cur_st = cur_base ? static_cast<const FlexStmIncumbentState*>(cur_base.get()) : nullptr;
                            const bool need_coop = nb_st->summary.converged &&
                                                   (!cur_st || !cur_st->summary.converged ||
                                                    (!cur_st->summary.warm_started && cur_st->summary.residual > 5.0 * nb_st->summary.residual));
                            if (need_coop) {
                                auto cand = eval_point(i, nb_st);
                                if (has_exc.load(std::memory_order_acquire) || (run_h && run_h->stop_requested())) break;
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
            pool.reserve(static_cast<std::size_t>(std::max(0, nwc - 1)));
            for (int w = 1; w < nwc; ++w) pool.emplace_back(coop_worker);
            coop_worker();
            for (auto& th : pool) th.join();
            if (worker_exc) std::rethrow_exception(worker_exc);
            if (run_h) run_h->check_or_throw_stopped();
        }
    }

    FlexScanStmResultCpp out;
    out.param_name = param_name;
    out.n_points = n_pts;
    out.points.resize(static_cast<std::size_t>(n_pts));
    for (int i = 0; i < n_pts; ++i) {
        out.stm_commits += static_cast<int64_t>(stm_nodes[static_cast<std::size_t>(i)]->numTransactionsCommitted());
        Shot shot(*stm_nodes[static_cast<std::size_t>(i)]);
        const auto& pl = shot[*stm_nodes[static_cast<std::size_t>(i)]];
        out.coop_improvements += static_cast<int64_t>(pl.coop_improvements);
        if (pl.incumbent) {
            out.points[static_cast<std::size_t>(i)] =
                static_cast<const FlexStmIncumbentState*>(pl.incumbent.get())->summary;
        }
    }
    if (run_h) {
        run_h->set_status("done", "completed");
    }
    out.elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return out;
}

}  // namespace equipoise
