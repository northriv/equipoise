// Copyright (c) 2026 Kentaro KITAGAWA
// SPDX-License-Identifier: MIT AND (Apache-2.0 OR GPL-2.0-or-later)
//
// kame_concurrency.hpp — Integration layer bridging Equipoise's parallel C++20 quantum
// kernels with KAME's lock-free 4-tier pool allocator (`kamepoolalloc`) and formally
// verified lock-free Software Transactional Memory (`kamestm`).
#pragma once

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <complex>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <unistd.h>
#endif

#include "allocator.h"
#include "atomic_queue.h"
#include "atomic_smart_ptr.h"
#include "contrib/aligned_allocator.hpp"
#include "kame_pool.h"
#include "transaction.h"

namespace equipoise {

// One compiled copy of a parallel loop body.  The loop helpers below run the same body inline on the
// calling thread (one thread, nested call, too little work) and on their worker threads.  If the body
// were inlined at each of those call sites, GCC, whose default -ffp-contract=fast fuses a * b + c into
// an FMA after inlining, could contract the copies differently, so that the result depended on the
// thread count in the last bit (seen with GCC 15 and -march=x86-64-v3 in matsubara_bare_susceptibility:
// 2, 3 and 4 threads agreed, 1 thread did not).  Every path therefore calls the body through one
// non-inlined, non-cloned function per body type.
#if defined(_MSC_VER)
#define EQUIPOISE_SINGLE_COPY __declspec(noinline)
#elif defined(__clang__)
#define EQUIPOISE_SINGLE_COPY __attribute__((noinline))
#else
#define EQUIPOISE_SINGLE_COPY __attribute__((noinline, noclone))
#endif

template <typename Fn>
EQUIPOISE_SINGLE_COPY void invoke_index_body(Fn& fn, std::size_t idx) {
    fn(idx);
}

template <typename Fn, typename State>
EQUIPOISE_SINGLE_COPY void invoke_worker_body(Fn& fn, std::size_t idx, State& state) {
    fn(idx, state);
}

template <typename Fn>
EQUIPOISE_SINGLE_COPY void invoke_chunk_body(Fn& fn, std::size_t lo, std::size_t hi, std::size_t w_idx, std::size_t n_w) {
    fn(lo, hi, w_idx, n_w);
}

// Mixin routing class allocations directly to kamepoolalloc's lock-free buckets/slabs
// while keeping host CPython / libc++ global ::operator new untouched across MH_BUNDLE.
struct KamePooledObject {
    static void* operator new(std::size_t sz) {
        if (void* p = kame_pool_malloc(sz ? sz : 1)) return p;
        throw std::bad_alloc();
    }
    static void operator delete(void* p) noexcept {
        kame_pool_free(p);
    }
    static void* operator new(std::size_t sz, std::align_val_t al) {
        const std::size_t a = static_cast<std::size_t>(al);
        void* p = (a <= alignof(std::max_align_t))
                      ? kame_pool_malloc(sz ? sz : 1)
                      : kame_pool_aligned_alloc(a, sz ? sz : 1);
        if (p) return p;
        throw std::bad_alloc();
    }
    static void operator delete(void* p, std::align_val_t) noexcept {
        kame_pool_free(p);
    }
    static void* operator new(std::size_t, void* place) noexcept {
        return place;
    }
    static void operator delete(void*, void*) noexcept {}
};

template <typename T, std::size_t Align = 64>
using KameAlignedVector = std::vector<T, kame::pool_aligned_allocator<T, Align>>;

template <typename T, typename... Args>
std::shared_ptr<T> kame_make_shared(Args&&... args) {
    constexpr std::size_t kAlign = (alignof(T) > 64) ? alignof(T) : 64;
    return std::allocate_shared<T>(kame::pool_aligned_allocator<T, kAlign>{}, std::forward<Args>(args)...);
}

// Contiguous 64-byte-aligned batch of `count` (rows x cols) complex128 matrices backed by
// a single kamepoolalloc slab and intrusive atomic_countable refcounting (`local_shared_ptr`),
// replacing O(M) separate malloc/free calls per MPS bond update with 1 lock-free pool pop.
struct PooledComplexMatrixSlab : public atomic_countable, public KamePooledObject {
    using cd = std::complex<double>;

    int count = 0;
    int rows = 0;
    int cols = 0;
    std::size_t stride = 0;  // padded to multiple of 4 complex128 (= 64 bytes) for cache-line alignment
    cd* data_ptr = nullptr;

    PooledComplexMatrixSlab(int cnt, int r, int c, bool fill_ones = false)
        : count(cnt), rows(r), cols(c) {
        const std::size_t raw_elems = static_cast<std::size_t>(r) * static_cast<std::size_t>(c);
        stride = (raw_elems >= 4) ? ((raw_elems + 3ULL) & ~std::size_t{3}) : std::max<std::size_t>(1, raw_elems);
        const std::size_t bytes = static_cast<std::size_t>(std::max(1, cnt)) * stride * sizeof(cd);
        void* mem = kame_pool_aligned_alloc(64, bytes);
        if (!mem) throw std::bad_alloc();
        data_ptr = static_cast<cd*>(mem);
        if (fill_ones) {
            std::fill_n(data_ptr, static_cast<std::size_t>(cnt) * stride, cd(1.0, 0.0));
        } else {
            std::fill_n(data_ptr, static_cast<std::size_t>(cnt) * stride, cd(0.0, 0.0));
        }
    }

    ~PooledComplexMatrixSlab() {
        if (data_ptr) {
            kame_pool_free(data_ptr);
            data_ptr = nullptr;
        }
    }

    PooledComplexMatrixSlab(const PooledComplexMatrixSlab&) = delete;
    PooledComplexMatrixSlab& operator=(const PooledComplexMatrixSlab&) = delete;

    Eigen::Map<Eigen::MatrixXcd> mat(int idx) noexcept {
        return Eigen::Map<Eigen::MatrixXcd>(data_ptr + static_cast<std::size_t>(idx) * stride, rows, cols);
    }

    Eigen::Map<const Eigen::MatrixXcd> mat(int idx) const noexcept {
        return Eigen::Map<const Eigen::MatrixXcd>(data_ptr + static_cast<std::size_t>(idx) * stride, rows, cols);
    }
};

// Stateless deterministic SplitMix64 draw in (1e-300, 1.0) keyed on (seed, epoch, bond),
// making causal-wavefront asynchronous STM parallel tempering 100% schedule-invariant (TV = 0).
inline double deterministic_swap_uniform(uint64_t master_seed, int epoch, int bond) noexcept {
    uint64_t z = master_seed ^ (static_cast<uint64_t>(epoch) * 0x9E3779B97F4A7C15ULL) ^
                 (static_cast<uint64_t>(bond + 1) * 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    const double u = static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
    return (u <= 1e-300) ? 1e-300 : u;
}

// Type-erased intrusive base for QMC replica states stored inside kamestm nodes.
struct QmcStmStateBase : public atomic_countable, public KamePooledObject {
    virtual ~QmcStmStateBase() = default;
    virtual const Eigen::VectorXd& spectrum() const noexcept = 0;
    virtual int gs_hamming_distance() const noexcept = 0;
};

// kamestm transactional node for barrier-free 1D causal-wavefront Parallel Tempering QMC.
// Topology: `bond_nodes[b]` hard-links only `(rep_nodes[b], rep_nodes[b+1])`, eliminating any
// 56-replica global synchronization barrier while preserving exact detailed balance (TV = 0).
class QmcLadderStmNode : public Transactional::Node<QmcLadderStmNode>, public KamePooledObject {
public:
    QmcLadderStmNode() : Transactional::Node<QmcLadderStmNode>() {}
    ~QmcLadderStmNode() override = default;

    struct Payload : public Transactional::Node<QmcLadderStmNode>::Payload, public KamePooledObject {
        int swept_epoch = 0;
        int swapped_epoch = 0;
        local_shared_ptr<QmcStmStateBase> state_handle;
        // Temperature-dependent scalars stored directly inside CoW STM Payload so optimistic
        // transaction retries never mutate shared heap state!
        double log_zf = 0.0;
        int64_t rem_wait = 0;
        bool accel_mode = false;
        bool just_swapped = false;
        int64_t swap_attempts = 0;
        int64_t swap_accepts = 0;
        int gs_hamming = 0;
        double last_energy_per_spin = std::numeric_limits<double>::quiet_NaN();
    };
};

// Type-erased intrusive base for CAMPS variational incumbents shared across magnetic-field nodes.
struct CampsStmIncumbentBase : public atomic_countable, public KamePooledObject {
    double energy = 0.0;
    double physical_energy = std::numeric_limits<double>::quiet_NaN();
    double half_cut_entropy = std::numeric_limits<double>::quiet_NaN();
    double max_entropy = std::numeric_limits<double>::quiet_NaN();
    int max_bond_dim_used = 0;
    int disentangle_moves = 0;
    virtual ~CampsStmIncumbentBase() = default;
};

// kamestm transactional node for cooperative cross-field [111] CAMPS phase scanning.
class CampsFieldStmNode : public Transactional::Node<CampsFieldStmNode>, public KamePooledObject {
public:
    CampsFieldStmNode() : Transactional::Node<CampsFieldStmNode>() {}
    ~CampsFieldStmNode() override = default;

    struct Payload : public Transactional::Node<CampsFieldStmNode>::Payload, public KamePooledObject {
        local_shared_ptr<CampsStmIncumbentBase> incumbent;
        int generation = 0;
        int coop_improvements = 0;
    };
};

// kamestm transactional node exposing live Copy-on-Write intermediate run state to Python/Jupyter
// Snapshot() observers (`Transactional::Snapshot<RunTelemetryStmNode>`) with zero worker locks.
class RunTelemetryStmNode : public Transactional::Node<RunTelemetryStmNode>, public KamePooledObject {
public:
    RunTelemetryStmNode() : Transactional::Node<RunTelemetryStmNode>() {}
    ~RunTelemetryStmNode() override = default;

    struct Payload : public Transactional::Node<RunTelemetryStmNode>::Payload, public KamePooledObject {
        std::string kind = "idle";
        std::string status = "running";
        std::string phase = "initializing";
        int completed_units = 0;
        int total_units = 0;
        double energy_norm_divisor = 1.0;

        // Attached parameter-scan STM node array (shared ownership guarantees observer safety)
        std::string scan_param_name;
        std::shared_ptr<const std::vector<double>> scan_values;
        std::shared_ptr<const std::vector<std::shared_ptr<CampsFieldStmNode>>> scan_nodes;
        std::shared_ptr<std::atomic<int>> live_done_counter;
        int phase_done_offset = 0;

        // Attached Parallel-Tempering Majorana QMC STM ladder
        int qmc_num_spins = 0;
        int qmc_total_sweeps = 0;
        int qmc_chunk_sweeps = 1;
        int qmc_n_therm = 0;
        std::shared_ptr<const std::vector<double>> qmc_temperatures;
        std::shared_ptr<const std::vector<std::shared_ptr<QmcLadderStmNode>>> qmc_rep_nodes;

        // Single-point variational (CAMPS / DMRG) & Krylov Lanczos ED telemetry
        int trial = 0;
        int n_trials = 0;
        int sweep = 0;
        int n_sweeps = 0;
        double best_energy = std::numeric_limits<double>::quiet_NaN();
        double current_energy = std::numeric_limits<double>::quiet_NaN();
        double half_cut_entropy = std::numeric_limits<double>::quiet_NaN();
        double max_entropy = std::numeric_limits<double>::quiet_NaN();
        double residual_norm = std::numeric_limits<double>::quiet_NaN();
        int max_bond_dim_used = 0;
        int disentangle_moves = 0;
        int64_t sector_dim = 0;
        int lanczos_iter = 0;
        int max_lanczos_iter = 0;
        std::vector<double> sweep_energies;
        std::vector<double> bond_entropies;
        std::vector<double> ritz_energies;

        // Finite-temperature thermodynamics (Purification / METTS / FTLM) & Barthel real-time dynamics
        std::vector<double> ft_temperatures_K;
        std::vector<double> ft_u_meV;
        std::vector<double> ft_c_J_mol_K;
        std::vector<double> ft_s_J_mol_K;
        std::vector<double> ft_chi_iso_emu_mol;
        std::vector<double> ft_half_cut_entropies;
        std::vector<int> ft_max_bond_dims;
        std::vector<int> ft_completed_samples;
        int ft_total_samples = 0;
        std::vector<double> ft_times_meV_inv;
        std::vector<int> ft_completed_time_steps;
        int ft_total_time_steps = 0;
        std::vector<double> ft_local_autocorr_re;
        std::vector<double> ft_nmr_inv_t1_s_inv;
        std::vector<std::string> ft_states;
    };
};

class StmRunHandleCpp;
inline std::shared_ptr<StmRunHandleCpp>& tls_active_run_handle_slot() noexcept;
inline int& tls_parallel_nesting_depth() noexcept;

class StmRunHandleCpp : public std::enable_shared_from_this<StmRunHandleCpp> {
public:
    using Tr = Transactional::Transaction<RunTelemetryStmNode>;
    using Shot = Transactional::Snapshot<RunTelemetryStmNode>;

    struct WorkerPoolGuard {
        StmRunHandleCpp* handle = nullptr;
        std::shared_ptr<StmRunHandleCpp> prev_tls;
        explicit WorkerPoolGuard(StmRunHandleCpp* h) noexcept : handle(h) {
            ++tls_parallel_nesting_depth();
            if (handle) {
                handle->worker_pool_depth_.fetch_add(1, std::memory_order_acq_rel);
                prev_tls = tls_active_run_handle_slot();
                tls_active_run_handle_slot() = handle->shared_from_this();
            }
        }
        ~WorkerPoolGuard() {
            if (handle) {
                tls_active_run_handle_slot() = std::move(prev_tls);
                handle->worker_pool_depth_.fetch_sub(1, std::memory_order_acq_rel);
            }
            --tls_parallel_nesting_depth();
        }
        WorkerPoolGuard(const WorkerPoolGuard&) = delete;
        WorkerPoolGuard& operator=(const WorkerPoolGuard&) = delete;
    };

    StmRunHandleCpp(std::string run_id, std::string family, std::string solver)
        : run_id_(std::move(run_id)),
          family_(std::move(family)),
          solver_(std::move(solver)),
          node_(RunTelemetryStmNode::create<RunTelemetryStmNode>()) {}

    const std::string& run_id() const noexcept { return run_id_; }
    const std::string& family() const noexcept { return family_; }
    const std::string& solver() const noexcept { return solver_; }
    const std::shared_ptr<RunTelemetryStmNode>& telemetry_node() const noexcept { return node_; }

    void request_stop() noexcept {
        stop_flag_.store(true, std::memory_order_release);
    }
    void reset_stop() noexcept {
        stop_flag_.store(false, std::memory_order_release);
    }
    bool stop_requested() const noexcept {
        return stop_flag_.load(std::memory_order_acquire);
    }
    bool in_worker_pool() const noexcept {
        return worker_pool_depth_.load(std::memory_order_acquire) > 0;
    }

    void set_status(const std::string& status_str, const std::string& phase_str = "") {
        node_->iterate_commit([&](Tr& tr) {
            auto& pl = tr[*node_];
            pl.status = status_str;
            if (!phase_str.empty()) pl.phase = phase_str;
            if (status_str == "done") {
                pl.live_done_counter.reset();
                if (pl.total_units > 0) pl.completed_units = pl.total_units;
            }
        });
    }

    void check_or_throw_stopped() {
        if (stop_requested() && !in_worker_pool()) {
            set_status("stopped", "stopped_cooperatively");
            throw std::runtime_error("EQUIPOISE_JOB_STOPPED");
        }
    }

    void attach_camps_scan(
        const std::string& param_name,
        const Eigen::VectorXd& values_vec,
        double norm_divisor,
        const std::vector<std::shared_ptr<CampsFieldStmNode>>& stm_nodes_vec,
        int total_units
    ) {
        auto vals_sp = std::make_shared<std::vector<double>>(static_cast<size_t>(values_vec.size()));
        for (int i = 0; i < static_cast<int>(values_vec.size()); ++i) {
            (*vals_sp)[static_cast<size_t>(i)] = values_vec(i);
        }
        auto nodes_sp = std::make_shared<std::vector<std::shared_ptr<CampsFieldStmNode>>>(stm_nodes_vec);
        const double div = (norm_divisor > 0.0) ? norm_divisor : 1.0;
        node_->iterate_commit([&](Tr& tr) {
            auto& pl = tr[*node_];
            pl.kind = "parameter_scan";
            pl.status = "running";
            pl.phase = "phase1_independent_trials";
            pl.scan_param_name = param_name;
            pl.scan_values = vals_sp;
            pl.scan_nodes = nodes_sp;
            pl.energy_norm_divisor = div;
            pl.completed_units = 0;
            pl.total_units = std::max(0, total_units);
            pl.phase_done_offset = 0;
            pl.live_done_counter.reset();
        });
    }

    void set_scan_phase(
        const std::string& phase_name,
        int done_offset,
        std::shared_ptr<std::atomic<int>> live_counter,
        int total_units
    ) {
        node_->iterate_commit([&](Tr& tr) {
            auto& pl = tr[*node_];
            pl.phase = phase_name;
            pl.phase_done_offset = std::max(0, done_offset);
            pl.completed_units = std::max(0, done_offset);
            pl.live_done_counter = std::move(live_counter);
            if (total_units > 0) pl.total_units = total_units;
        });
    }

    void attach_qmc_ladder(
        int n_t,
        const double* betas_ptr,
        int num_spins,
        int total_sweeps,
        int chunk_sweeps,
        int n_therm,
        const std::vector<std::shared_ptr<QmcLadderStmNode>>& rep_nodes_vec
    ) {
        auto temps_sp = std::make_shared<std::vector<double>>(static_cast<size_t>(std::max(0, n_t)), 0.0);
        for (int k = 0; k < n_t; ++k) {
            const double b = betas_ptr ? betas_ptr[k] : 1.0;
            (*temps_sp)[static_cast<size_t>(k)] = (b > 1e-30) ? (1.0 / b) : 0.0;
        }
        auto reps_sp = std::make_shared<std::vector<std::shared_ptr<QmcLadderStmNode>>>(rep_nodes_vec);
        node_->iterate_commit([&](Tr& tr) {
            auto& pl = tr[*node_];
            pl.kind = "qmc_parallel_tempering";
            pl.status = "running";
            pl.phase = "causal_wavefront_tempering";
            pl.qmc_num_spins = std::max(1, num_spins);
            pl.qmc_total_sweeps = std::max(0, total_sweeps);
            pl.qmc_chunk_sweeps = std::max(1, chunk_sweeps);
            pl.qmc_n_therm = std::max(0, n_therm);
            pl.qmc_temperatures = temps_sp;
            pl.qmc_rep_nodes = reps_sp;
            pl.energy_norm_divisor = static_cast<double>(std::max(1, num_spins));
            pl.completed_units = 0;
            pl.total_units = std::max(0, n_t * total_sweeps);
            pl.live_done_counter.reset();
        });
    }

    void publish_variational_sweep(
        int trial_idx,
        int n_trials_tot,
        int sweep_idx,
        int n_sweeps_tot,
        double energy_val,
        double norm_divisor,
        int max_chi_used,
        double half_entropy_val = std::numeric_limits<double>::quiet_NaN(),
        double max_entropy_val = std::numeric_limits<double>::quiet_NaN(),
        int disentangle_cnt = 0
    ) {
        if (in_worker_pool()) return;
        check_or_throw_stopped();
        const double div = (norm_divisor > 0.0) ? norm_divisor : 1.0;
        node_->iterate_commit([&](Tr& tr) {
            auto& pl = tr[*node_];
            if (pl.kind == "parameter_scan" || pl.kind == "qmc_parallel_tempering") return;
            pl.kind = "variational_sweeps";
            pl.status = "running";
            pl.phase = "variational_sweeping";
            pl.trial = trial_idx;
            pl.n_trials = std::max(1, n_trials_tot);
            pl.sweep = sweep_idx;
            pl.n_sweeps = std::max(1, n_sweeps_tot);
            pl.energy_norm_divisor = div;
            pl.current_energy = energy_val;
            if (std::isnan(pl.best_energy) || energy_val < pl.best_energy) {
                pl.best_energy = energy_val;
            }
            pl.max_bond_dim_used = std::max(pl.max_bond_dim_used, max_chi_used);
            if (!std::isnan(half_entropy_val)) pl.half_cut_entropy = half_entropy_val;
            if (!std::isnan(max_entropy_val)) pl.max_entropy = max_entropy_val;
            if (disentangle_cnt > 0) pl.disentangle_moves = disentangle_cnt;
            if (trial_idx == 0 && sweep_idx == 1) pl.sweep_energies.clear();
            pl.sweep_energies.push_back(energy_val / div);
            pl.total_units = std::max(1, n_trials_tot * n_sweeps_tot);
            pl.completed_units = std::min(pl.total_units, trial_idx * std::max(1, n_sweeps_tot) + sweep_idx);
        });
    }

    void publish_krylov_iter(
        const std::string& stage_name,
        int64_t sector_dim_val,
        int iter_idx,
        int max_iter_val,
        double ritz_energy_val,
        double norm_divisor,
        double res_norm_val = std::numeric_limits<double>::quiet_NaN()
    ) {
        if (in_worker_pool()) return;
        check_or_throw_stopped();
        const double div = (norm_divisor > 0.0) ? norm_divisor : 1.0;
        node_->iterate_commit([&](Tr& tr) {
            auto& pl = tr[*node_];
            if (pl.kind == "parameter_scan" || pl.kind == "qmc_parallel_tempering") return;
            pl.kind = "krylov_ed";
            pl.status = "running";
            pl.phase = stage_name;
            pl.sector_dim = sector_dim_val;
            pl.lanczos_iter = iter_idx;
            pl.max_lanczos_iter = std::max(1, max_iter_val);
            pl.energy_norm_divisor = div;
            pl.current_energy = ritz_energy_val;
            if (std::isnan(pl.best_energy) || stage_name == "ground_state_lanczos") {
                pl.best_energy = ritz_energy_val;
            }
            pl.residual_norm = res_norm_val;
            if (iter_idx <= 1) pl.ritz_energies.clear();
            if (!std::isnan(ritz_energy_val)) pl.ritz_energies.push_back(ritz_energy_val / div);
            pl.completed_units = std::max(0, iter_idx);
            pl.total_units = std::max(1, max_iter_val);
        });
    }

    void init_finite_temperature(
        const std::vector<double>& temps_K,
        const std::string& phase_name,
        int total_units_val,
        int total_samples_val = 0
    ) {
        const size_t n_t = temps_K.size();
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        node_->iterate_commit([&](Tr& tr) {
            auto& pl = tr[*node_];
            pl.kind = "finite_temperature";
            pl.status = "running";
            pl.phase = phase_name;
            pl.ft_temperatures_K = temps_K;
            pl.ft_u_meV.assign(n_t, nan_v);
            pl.ft_c_J_mol_K.assign(n_t, nan_v);
            pl.ft_s_J_mol_K.assign(n_t, nan_v);
            pl.ft_chi_iso_emu_mol.assign(n_t, nan_v);
            pl.ft_half_cut_entropies.assign(n_t, nan_v);
            pl.ft_max_bond_dims.assign(n_t, 0);
            pl.ft_completed_samples.assign(n_t, 0);
            pl.ft_total_samples = std::max(0, total_samples_val);
            pl.ft_states.assign(n_t, "pending");
            pl.completed_units = 0;
            pl.total_units = std::max(1, total_units_val);
            pl.live_done_counter.reset();
        });
    }

    void publish_finite_temperature_point(
        const std::string& phase_name,
        int completed_units_val,
        int total_units_val,
        int temp_idx,
        const std::string& state_label,
        double u_meV = std::numeric_limits<double>::quiet_NaN(),
        double c_val = std::numeric_limits<double>::quiet_NaN(),
        double s_val = std::numeric_limits<double>::quiet_NaN(),
        double chi_iso_val = std::numeric_limits<double>::quiet_NaN(),
        double half_s_val = std::numeric_limits<double>::quiet_NaN(),
        int max_chi_val = 0,
        int sample_cnt = -1
    ) {
        if (!in_worker_pool()) {
            check_or_throw_stopped();
        }
        node_->iterate_commit([&](Tr& tr) {
            auto& pl = tr[*node_];
            if (pl.kind != "finite_temperature") return;
            pl.status = "running";
            if (!phase_name.empty()) pl.phase = phase_name;
            if (completed_units_val >= 0) pl.completed_units = completed_units_val;
            if (total_units_val > 0) pl.total_units = total_units_val;
            const int n_t = static_cast<int>(pl.ft_temperatures_K.size());
            if (temp_idx >= 0 && temp_idx < n_t) {
                const size_t k = static_cast<size_t>(temp_idx);
                if (!std::isnan(u_meV)) pl.ft_u_meV[k] = u_meV;
                if (!std::isnan(c_val)) pl.ft_c_J_mol_K[k] = c_val;
                if (!std::isnan(s_val)) pl.ft_s_J_mol_K[k] = s_val;
                if (!std::isnan(chi_iso_val)) pl.ft_chi_iso_emu_mol[k] = chi_iso_val;
                if (!std::isnan(half_s_val)) pl.ft_half_cut_entropies[k] = half_s_val;
                if (max_chi_val > 0) pl.ft_max_bond_dims[k] = std::max(pl.ft_max_bond_dims[k], max_chi_val);
                if (sample_cnt >= 0) pl.ft_completed_samples[k] = sample_cnt;
                if (!state_label.empty()) pl.ft_states[k] = state_label;
            }
        });
    }

    void init_finite_temperature_dynamics(
        const std::vector<double>& temps_K,
        const std::vector<double>& times_meV_inv,
        const std::string& phase_name,
        int total_units_val
    ) {
        const size_t n_t = temps_K.size();
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        node_->iterate_commit([&](Tr& tr) {
            auto& pl = tr[*node_];
            pl.kind = "finite_temperature_dynamics";
            pl.status = "running";
            pl.phase = phase_name;
            pl.ft_temperatures_K = temps_K;
            pl.ft_times_meV_inv = times_meV_inv;
            pl.ft_completed_time_steps.assign(n_t, 0);
            pl.ft_total_time_steps = std::max(1, static_cast<int>(times_meV_inv.size()));
            pl.ft_local_autocorr_re.assign(n_t, nan_v);
            pl.ft_nmr_inv_t1_s_inv.assign(n_t, nan_v);
            pl.ft_half_cut_entropies.assign(n_t, nan_v);
            pl.ft_max_bond_dims.assign(n_t, 0);
            pl.ft_states.assign(n_t, "pending");
            pl.completed_units = 0;
            pl.total_units = std::max(1, total_units_val);
            pl.live_done_counter.reset();
        });
    }

    void publish_finite_temperature_dynamics_step(
        const std::string& phase_name,
        int completed_units_val,
        int total_units_val,
        int temp_idx,
        const std::string& state_label,
        int completed_steps_at_temp = -1,
        double local_ac_re = std::numeric_limits<double>::quiet_NaN(),
        double nmr_inv_t1 = std::numeric_limits<double>::quiet_NaN(),
        double half_s_val = std::numeric_limits<double>::quiet_NaN(),
        int max_chi_val = 0
    ) {
        if (!in_worker_pool()) {
            check_or_throw_stopped();
        }
        node_->iterate_commit([&](Tr& tr) {
            auto& pl = tr[*node_];
            if (pl.kind != "finite_temperature_dynamics") return;
            pl.status = "running";
            if (!phase_name.empty()) pl.phase = phase_name;
            if (completed_units_val >= 0) pl.completed_units = completed_units_val;
            if (total_units_val > 0) pl.total_units = total_units_val;
            const int n_t = static_cast<int>(pl.ft_temperatures_K.size());
            if (temp_idx >= 0 && temp_idx < n_t) {
                const size_t k = static_cast<size_t>(temp_idx);
                if (completed_steps_at_temp >= 0) pl.ft_completed_time_steps[k] = completed_steps_at_temp;
                if (!std::isnan(local_ac_re)) pl.ft_local_autocorr_re[k] = local_ac_re;
                if (!std::isnan(nmr_inv_t1)) pl.ft_nmr_inv_t1_s_inv[k] = nmr_inv_t1;
                if (!std::isnan(half_s_val)) pl.ft_half_cut_entropies[k] = half_s_val;
                if (max_chi_val > 0) pl.ft_max_bond_dims[k] = std::max(pl.ft_max_bond_dims[k], max_chi_val);
                if (!state_label.empty()) pl.ft_states[k] = state_label;
            }
        });
    }

private:
    std::string run_id_;
    std::string family_;
    std::string solver_;
    std::shared_ptr<RunTelemetryStmNode> node_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<int> worker_pool_depth_{0};
};

inline std::shared_ptr<StmRunHandleCpp>& tls_active_run_handle_slot() noexcept {
    thread_local std::shared_ptr<StmRunHandleCpp> slot;
    return slot;
}

inline std::shared_ptr<StmRunHandleCpp> current_thread_run_handle() noexcept {
    return tls_active_run_handle_slot();
}

inline void set_current_thread_run_handle(std::shared_ptr<StmRunHandleCpp> handle) noexcept {
    tls_active_run_handle_slot() = std::move(handle);
}

inline bool tls_stop_requested() noexcept {
    const auto& h = tls_active_run_handle_slot();
    return h && h->stop_requested();
}

inline std::atomic<int>& global_max_worker_threads_override() noexcept {
    static std::atomic<int> s_max{0};  // 0 = auto (env or hardware_concurrency)
    return s_max;
}

inline void set_max_worker_threads(int n) noexcept {
    global_max_worker_threads_override().store((n > 0) ? n : 0, std::memory_order_relaxed);
}

inline unsigned int effective_worker_threads() noexcept {
    const int ov = global_max_worker_threads_override().load(std::memory_order_relaxed);
    if (ov > 0) return static_cast<unsigned int>(ov);
    for (const char* env_name : {"EQUIPOISE_NUM_THREADS", "OMP_NUM_THREADS"}) {
        if (const char* val = std::getenv(env_name)) {
            char* endp = nullptr;
            const long parsed = std::strtol(val, &endp, 10);
            if (endp != val && parsed >= 1 && parsed <= 1024) {
                return static_cast<unsigned int>(parsed);
            }
        }
    }
    return std::max(1U, std::thread::hardware_concurrency());
}

inline int& tls_parallel_nesting_depth() noexcept {
    thread_local int s_depth = 0;
    return s_depth;
}

struct ScopedParallelNestingGuard {
    bool active = false;
    explicit ScopedParallelNestingGuard(bool enable = true) noexcept : active(enable) {
        if (active) ++tls_parallel_nesting_depth();
    }
    ~ScopedParallelNestingGuard() {
        if (active) --tls_parallel_nesting_depth();
    }
    ScopedParallelNestingGuard(const ScopedParallelNestingGuard&) = delete;
    ScopedParallelNestingGuard& operator=(const ScopedParallelNestingGuard&) = delete;
};

template <typename Fn>
inline void parallel_for_std_threads(size_t count, Fn&& fn) {
    if (count == 0) return;
    const size_t hw = static_cast<size_t>(effective_worker_threads());
    if (count == 1 || hw <= 1 || tls_parallel_nesting_depth() > 0) {
        for (size_t idx = 0; idx < count; ++idx) {
            invoke_index_body(fn, idx);
        }
        return;
    }
    auto parent_run = current_thread_run_handle();
    StmRunHandleCpp* parent_ptr = parent_run.get();
    const size_t n_workers = std::min<size_t>(count, hw);
    std::atomic<size_t> next_idx{0};
    std::mutex exc_mtx;
    std::exception_ptr worker_exc = nullptr;
    std::vector<std::thread> pool;
    pool.reserve(n_workers);
    for (size_t w = 0; w < n_workers; ++w) {
        pool.emplace_back([&, parent_ptr]() {
            StmRunHandleCpp::WorkerPoolGuard w_guard(parent_ptr);
            ScopedParallelNestingGuard nest_guard(true);
            try {
                while (true) {
                    const size_t idx = next_idx.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= count) break;
                    invoke_index_body(fn, idx);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lk(exc_mtx);
                if (!worker_exc) worker_exc = std::current_exception();
            }
        });
    }
    for (auto& th : pool) th.join();
    if (worker_exc) std::rethrow_exception(worker_exc);
}

// Persistent zero-spawn-overhead chunk worker pool for fine-grained intra-sweep CAMPS/DMRG
// contractions (Pauli-slab environment steps, <H^2> variance, Magic M_2 trajectories, 20-coset
// Cl_2 Gram eigensolves, and 2-site Lanczos H_eff matvec). Sleeps on a condition variable when
// idle (0% idle CPU) and automatically falls back to inline single-thread execution whenever:
//   - an outer parallel loop (`scan_*_stm`, `n_trials > 1`, `parallel_for_std_threads`) is active,
//   - `effective_worker_threads() <= 1`, or
//   - estimated work `total_work_units < min_work_to_parallelize`.
inline int current_process_pid_() noexcept {
#if !defined(_WIN32)
    return static_cast<int>(::getpid());
#else
    return 0;
#endif
}

inline int root_process_pid_() noexcept {
    static const int s_root = current_process_pid_();
    return s_root;
}

inline bool is_forked_child_process() noexcept {
    return current_process_pid_() != root_process_pid_();
}

// Lock-free unbounded static work-queue replacement for sweep task pools (never overflows at > 2,048 tasks).
struct UnlimitedTaskQueue {
    std::vector<uint64_t> items;
    std::atomic<std::size_t> head{0};

    void push(uint64_t v) {
        if (v == 0ULL) {
            throw std::invalid_argument("UnlimitedTaskQueue requires nonzero tokens");
        }
        items.push_back(v);
    }

    uint64_t atomicPopAny() noexcept {
        const std::size_t idx = head.fetch_add(1, std::memory_order_relaxed);
        return (idx < items.size()) ? items[idx] : 0ULL;
    }
};

class PersistentChunkWorkerPool {
public:
    using TaskCallback = void (*)(void* ctx, std::size_t lo, std::size_t hi, std::size_t w_idx, std::size_t n_w);

    static PersistentChunkWorkerPool& instance() {
        static std::atomic<PersistentChunkWorkerPool*> s_pool{nullptr};
        static std::mutex s_init_mtx;
        const int pid = current_process_pid_();
        PersistentChunkWorkerPool* cur = s_pool.load(std::memory_order_acquire);
        if (cur != nullptr && cur->owner_pid_ == pid) {
            return *cur;
        }
        // In a post-fork child (`cur != nullptr && cur->owner_pid_ != pid`), `s_init_mtx` is idle unless
        // another thread forked concurrently; allocate a fresh pool without touching dead parent threads!
        if (cur != nullptr && cur->owner_pid_ != pid) {
            auto* fresh = new PersistentChunkWorkerPool(pid);
            s_pool.compare_exchange_strong(cur, fresh, std::memory_order_acq_rel);
            return *s_pool.load(std::memory_order_acquire);
        }
        std::lock_guard<std::mutex> lk(s_init_mtx);
        cur = s_pool.load(std::memory_order_relaxed);
        if (cur == nullptr || cur->owner_pid_ != pid) {
            cur = new PersistentChunkWorkerPool(pid);
            s_pool.store(cur, std::memory_order_release);
        }
        return *cur;
    }

    ~PersistentChunkWorkerPool() {
        if (owner_pid_ == current_process_pid_()) {
            shutdown();
        }
    }

    void shutdown() noexcept {
        if (owner_pid_ != current_process_pid_()) return;
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(dispatch_mtx_);
            std::lock_guard<std::mutex> wlk(mtx_);
            if (stopped_) return;
            stopped_ = true;
            ++gen_;
            to_join.swap(workers_);
        }
        cv_start_.notify_all();
        for (auto& th : to_join) {
            if (th.joinable()) th.join();
        }
    }

    template <typename ChunkFn>
    std::size_t run_chunks(
        std::size_t count,
        std::size_t min_items_per_worker,
        int64_t total_work_units,
        int64_t min_work_to_parallelize,
        ChunkFn&& chunk_fn
    ) {
        if (count == 0) return 0;
        const std::size_t min_items = std::max<std::size_t>(1, min_items_per_worker);
        const auto run_h = current_thread_run_handle();
        if (tls_parallel_nesting_depth() > 0 || (run_h && run_h->in_worker_pool()) ||
            total_work_units < min_work_to_parallelize || count < 2 * min_items) {
            invoke_chunk_body(chunk_fn, 0, count, 0, 1);
            return 1;
        }
        const std::size_t hw = static_cast<std::size_t>(effective_worker_threads());
        const std::size_t max_by_items = count / min_items;
        const std::size_t target_w = std::min<std::size_t>({hw, max_by_items, std::size_t{32}});
        if (target_w <= 1) {
            invoke_chunk_body(chunk_fn, 0, count, 0, 1);
            return 1;
        }

        std::unique_lock<std::mutex> dlk(dispatch_mtx_, std::try_to_lock);
        if (!dlk.owns_lock()) {
            // Another top-level caller owns the persistent pool concurrently: run inline without blocking!
            invoke_chunk_body(chunk_fn, 0, count, 0, 1);
            return 1;
        }

        auto trampoline = [](void* raw_ctx, std::size_t lo, std::size_t hi, std::size_t w_idx, std::size_t n_w) {
            auto* fn_ptr = static_cast<std::remove_reference_t<ChunkFn>*>(raw_ctx);
            invoke_chunk_body(*fn_ptr, lo, hi, w_idx, n_w);
        };

        std::size_t n_w = target_w;
        std::exception_ptr exc = nullptr;
        {
            std::unique_lock<std::mutex> lk(mtx_);
            if (stopped_) {
                lk.unlock();
                invoke_chunk_body(chunk_fn, 0, count, 0, 1);
                return 1;
            }
            ensure_workers_locked_(n_w - 1);
            n_w = std::min<std::size_t>(n_w, workers_.size() + 1);
            if (n_w <= 1) {
                lk.unlock();
                invoke_chunk_body(chunk_fn, 0, count, 0, 1);
                return 1;
            }
            task_cb_ = trampoline;
            task_ctx_ = static_cast<void*>(std::addressof(chunk_fn));
            task_count_ = count;
            active_n_workers_ = n_w;
            parent_run_ptr_ = run_h.get();
            worker_exc_ = nullptr;
            pending_helpers_ = n_w - 1;
            ++gen_;
        }
        cv_start_.notify_all();

        // Calling thread executes chunk 0 while `n_w - 1` persistent helpers execute chunks `1 .. n_w - 1`
        {
            ScopedParallelNestingGuard nest_guard(true);
            const std::size_t lo0 = 0;
            const std::size_t hi0 = count / n_w + ((0 < (count % n_w)) ? 1 : 0);
            try {
                if (hi0 > lo0) invoke_chunk_body(chunk_fn, lo0, hi0, 0, n_w);
            } catch (...) {
                std::lock_guard<std::mutex> elk(exc_mtx_);
                if (!worker_exc_) worker_exc_ = std::current_exception();
            }
        }

        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_done_.wait(lk, [&]() { return pending_helpers_ == 0; });
            exc = worker_exc_;
            worker_exc_ = nullptr;
            task_cb_ = nullptr;
            task_ctx_ = nullptr;
            parent_run_ptr_ = nullptr;
        }
        if (exc) std::rethrow_exception(exc);
        return n_w;
    }

private:
    explicit PersistentChunkWorkerPool(int pid = current_process_pid_()) noexcept : owner_pid_(pid) {}

    static void chunk_bounds_(std::size_t count, std::size_t n_w, std::size_t w_idx, std::size_t& lo, std::size_t& hi) noexcept {
        const std::size_t base = count / n_w;
        const std::size_t rem = count % n_w;
        lo = w_idx * base + std::min<std::size_t>(w_idx, rem);
        hi = lo + base + ((w_idx < rem) ? 1 : 0);
    }

    void ensure_workers_locked_(std::size_t needed_helpers) {
        while (workers_.size() < needed_helpers) {
            const std::size_t helper_idx = workers_.size();  // executes w_idx = helper_idx + 1
            const uint64_t init_gen = gen_;
            workers_.emplace_back([this, helper_idx, init_gen]() {
                uint64_t seen_gen = init_gen;
                while (true) {
                    TaskCallback cb = nullptr;
                    void* ctx = nullptr;
                    std::size_t cnt = 0;
                    std::size_t nw = 1;
                    StmRunHandleCpp* run_ptr = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(mtx_);
                        cv_start_.wait(lk, [&]() { return stopped_ || gen_ != seen_gen; });
                        if (stopped_) return;
                        seen_gen = gen_;
                        if (helper_idx + 1 >= active_n_workers_) {
                            continue;
                        }
                        cb = task_cb_;
                        ctx = task_ctx_;
                        cnt = task_count_;
                        nw = active_n_workers_;
                        run_ptr = parent_run_ptr_;
                    }

                    const std::size_t w_idx = helper_idx + 1;
                    std::size_t lo = 0, hi = 0;
                    chunk_bounds_(cnt, nw, w_idx, lo, hi);
                    if (cb != nullptr && hi > lo) {
                        StmRunHandleCpp::WorkerPoolGuard w_guard(run_ptr);
                        ScopedParallelNestingGuard nest_guard(true);
                        try {
                            cb(ctx, lo, hi, w_idx, nw);
                        } catch (...) {
                            std::lock_guard<std::mutex> elk(exc_mtx_);
                            if (!worker_exc_) worker_exc_ = std::current_exception();
                        }
                    }

                    bool notify_caller = false;
                    {
                        std::lock_guard<std::mutex> lk(mtx_);
                        if (pending_helpers_ > 0) {
                            --pending_helpers_;
                            notify_caller = (pending_helpers_ == 0);
                        }
                    }
                    if (notify_caller) {
                        cv_done_.notify_one();
                    }
                }
            });
        }
    }

    std::mutex dispatch_mtx_;
    std::mutex mtx_;
    std::mutex exc_mtx_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    uint64_t gen_ = 0;
    bool stopped_ = false;
    TaskCallback task_cb_ = nullptr;
    void* task_ctx_ = nullptr;
    std::size_t task_count_ = 0;
    std::size_t active_n_workers_ = 1;
    std::size_t pending_helpers_ = 0;
    StmRunHandleCpp* parent_run_ptr_ = nullptr;
    std::exception_ptr worker_exc_ = nullptr;
    int owner_pid_ = 0;
};

template <typename ChunkFn>
inline std::size_t parallel_for_persistent_chunks(
    std::size_t count,
    std::size_t min_items_per_worker,
    int64_t total_work_units,
    int64_t min_work_to_parallelize,
    ChunkFn&& chunk_fn
) {
    return PersistentChunkWorkerPool::instance().run_chunks(
        count, min_items_per_worker, total_work_units, min_work_to_parallelize, std::forward<ChunkFn>(chunk_fn)
    );
}

inline void shutdown_persistent_worker_pool() noexcept {
    PersistentChunkWorkerPool::instance().shutdown();
}

// Generic 1D Causal-Wavefront Lock-Free STM Parallel-Tempering Runner (shared by 2D & 3D QMC).
// Executes `num_epochs` chunks across `n_t` temperature replicas with zero global barriers:
//   - Work tokens `((epoch + 1) << 16) | k_idx` flow through `atomic_nonzero_pod_queue<uint64_t, 4096>`.
//   - Adjacent swaps `(b, b+1)` commit atomically on 2-child `bond_nodes[b]` via `kamestm` as soon as
//     both neighbors reach `epoch + 1` (enforced livelock-free with Dekker `seq_cst` StoreLoad visibility).
// Returns total STM transaction commits executed across the ladder.
template <typename StateT, typename SweepChunkFn, typename EvalLogZfFn>
int64_t run_causal_wavefront_stm_qmc(
    int n_t,
    int total_sweeps,
    int chunk_sweeps,
    int n_therm,
    int solver_dim,
    uint64_t master_seed,
    bool use_hybrid_accel,
    const double* betas_ptr,
    const double* sum_p_vac_ptr,
    std::vector<local_shared_ptr<StateT>>& init_states,
    Eigen::VectorXd& swap_acc_out,
    Eigen::VectorXd& swap_att_out,
    SweepChunkFn&& run_replica_chunk,
    EvalLogZfFn&& eval_log_zf
) {
    using Shot = Transactional::Snapshot<QmcLadderStmNode>;
    using Tr = Transactional::Transaction<QmcLadderStmNode>;

    const int num_epochs = (total_sweeps + chunk_sweeps - 1) / chunk_sweeps;
    if (num_epochs <= 0) return 0;

    // Build 2-level hard-linked 1D pair-bond STM graph: bond_nodes[b] -> {rep_nodes[b], rep_nodes[b+1]}
    const int num_spins_est = std::max(1, 2 * solver_dim);
    auto eval_ep_per_spin = [&](const Eigen::VectorXd& eps, double beta_val) noexcept -> double {
        double ef = 0.0;
        for (int m = 0; m < static_cast<int>(eps.size()); ++m) {
            const double ep = eps(m);
            ef -= ep * std::tanh(beta_val * ep);
        }
        return ef / static_cast<double>(std::max(1, 2 * static_cast<int>(eps.size())));
    };

    std::vector<std::shared_ptr<QmcLadderStmNode>> rep_nodes(static_cast<size_t>(n_t));
    for (int k = 0; k < n_t; ++k) {
        rep_nodes[static_cast<size_t>(k)].reset(QmcLadderStmNode::create<QmcLadderStmNode>());
        auto& st = *init_states[static_cast<size_t>(k)];
        rep_nodes[static_cast<size_t>(k)]->iterate_commit([&](Tr& tr) {
            auto& pl = tr[*rep_nodes[static_cast<size_t>(k)]];
            pl.swept_epoch = 0;
            pl.swapped_epoch = 0;
            pl.state_handle = local_shared_ptr<QmcStmStateBase>(init_states[static_cast<size_t>(k)]);
            pl.log_zf = st.log_zf;
            pl.rem_wait = st.rem_wait;
            pl.accel_mode = st.accel_mode;
            pl.just_swapped = false;
            pl.swap_attempts = 0;
            pl.swap_accepts = 0;
            pl.gs_hamming = st.gs_hamming_distance();
            pl.last_energy_per_spin = eval_ep_per_spin(st.spectrum(), betas_ptr[k]);
        });
    }

    auto run_h = current_thread_run_handle();
    if (run_h) {
        run_h->attach_qmc_ladder(n_t, betas_ptr, num_spins_est, total_sweeps, chunk_sweeps, n_therm, rep_nodes);
    }

    std::vector<std::shared_ptr<QmcLadderStmNode>> bond_nodes(static_cast<size_t>(std::max(0, n_t - 1)));
    for (int b = 0; b + 1 < n_t; ++b) {
        bond_nodes[static_cast<size_t>(b)].reset(QmcLadderStmNode::create<QmcLadderStmNode>());
        bond_nodes[static_cast<size_t>(b)]->insert(rep_nodes[static_cast<size_t>(b)]);
        bond_nodes[static_cast<size_t>(b)]->insert(rep_nodes[static_cast<size_t>(b + 1)]);
    }

    // Lock-free MPMC work queue (at most n_t <= 256 tokens ever coexist in flight -> capacity 512 never overflows)
    auto work_q = std::make_unique<atomic_nonzero_pod_queue<uint64_t, 4096>>();
    auto encode_token = [](int epoch, int k_idx) noexcept -> uint64_t {
        return (static_cast<uint64_t>(epoch + 1) << 16) | static_cast<uint64_t>(k_idx);
    };
    for (int k = 0; k < n_t; ++k) {
        work_q->push(encode_token(0, k));
    }

    std::atomic<int> completed_replicas{0};
    const unsigned int hw = effective_worker_threads();
    const int n_workers = std::min(n_t, static_cast<int>(std::min(hw, 24U)));

    auto worker_loop = [&]() {
        StmRunHandleCpp::WorkerPoolGuard pool_guard(run_h.get());
        Transactional::setCurrentPriorityMode(Transactional::Priority::NORMAL);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> tls_solver(solver_dim);

        while (!(run_h && run_h->stop_requested()) &&
               completed_replicas.load(std::memory_order_acquire) < n_t) {
            const uint64_t tok = work_q->atomicPopAny();
            if (tok == 0ULL) {
                if (run_h && run_h->stop_requested()) break;
                pause4spin();
                std::this_thread::yield();
                continue;
            }
            const int epoch = static_cast<int>((tok >> 16) - 1ULL);
            const int k_idx = static_cast<int>(tok & 0xFFFFULL);
            const int sw_base = epoch * chunk_sweeps;
            const int sw_end = std::min(sw_base + chunk_sweeps, total_sweeps);

            // 1. O(1) wait-free STM Snapshot to retrieve replica slot k_idx's owned state for this epoch
            StateT* st_ptr = nullptr;
            {
                Shot shot(*rep_nodes[static_cast<size_t>(k_idx)]);
                const auto& pl = shot[*rep_nodes[static_cast<size_t>(k_idx)]];
                st_ptr = static_cast<StateT*>(pl.state_handle.get());
                if (pl.just_swapped) {
                    st_ptr->log_zf = pl.log_zf;
                    st_ptr->rem_wait = pl.rem_wait;
                    st_ptr->accel_mode = pl.accel_mode;
                    st_ptr->cached_beta_idx = -1;
                    st_ptr->saved_beta_idx = -1;
                    st_ptr->saved_return_ci = -1;
                    st_ptr->has_f32 = false;
                }
            }

            // 2. Execute [sw_base, sw_end) MC sweeps exclusively on st_ptr with pooled thread-local eigensolver
            run_replica_chunk(static_cast<size_t>(k_idx), *st_ptr, tls_solver, sw_base, sw_end);

            const int epoch_next = epoch + 1;
            const bool is_final_epoch = (sw_end >= total_sweeps);

            // Determine whether slot k_idx participates in a pair swap at boundary `epoch`
            int swap_bond = -1;
            if (!is_final_epoch && chunk_sweeps < total_sweeps) {
                const int parity = epoch & 1;
                if ((k_idx & 1) == parity) {
                    if (k_idx + 1 < n_t) swap_bond = k_idx;
                } else {
                    if (k_idx - 1 >= 0) swap_bond = k_idx - 1;
                }
            }

            // 3. Publish completed sweep epoch to rep_nodes[k_idx] via STM commit
            const int cur_hamming = run_h ? st_ptr->gs_hamming_distance() : 0;
            const double cur_ep = run_h ? eval_ep_per_spin(st_ptr->spectrum(), betas_ptr[k_idx])
                                        : std::numeric_limits<double>::quiet_NaN();
            rep_nodes[static_cast<size_t>(k_idx)]->iterate_commit([&](Tr& tr) {
                auto& pl = tr[*rep_nodes[static_cast<size_t>(k_idx)]];
                pl.log_zf = st_ptr->log_zf;
                pl.rem_wait = st_ptr->rem_wait;
                pl.accel_mode = st_ptr->accel_mode;
                pl.just_swapped = false;
                pl.swept_epoch = epoch_next;
                if (run_h) {
                    pl.gs_hamming = cur_hamming;
                    pl.last_energy_per_spin = cur_ep;
                }
                if (swap_bond < 0) {
                    pl.swapped_epoch = epoch_next;
                }
            });

            if (is_final_epoch) {
                completed_replicas.fetch_add(1, std::memory_order_release);
                continue;
            }

            if (swap_bond < 0) {
                // Boundary edge replica without partner at this parity advances immediately with zero wait!
                work_q->push(encode_token(epoch_next, k_idx));
                continue;
            }

            // Sequential-consistency StoreLoad fence guarantees Dekker visibility across rep_nodes[b] and rep_nodes[b+1]:
            // whichever partner finishes second is provably guaranteed to see both swept_epoch == epoch_next!
            std::atomic_thread_fence(std::memory_order_seq_cst);

            const int b = swap_bond;
            const int partner_idx = (b == k_idx) ? (b + 1) : b;
            {
                Shot p_shot(*rep_nodes[static_cast<size_t>(partner_idx)]);
                if (p_shot[*rep_nodes[static_cast<size_t>(partner_idx)]].swept_epoch < epoch_next) {
                    continue;  // Partner still sweeping; partner is Dekker-guaranteed to see us and commit
                }
            }

            // 4. 2-Node Atomic STM Pair-Swap Transaction on `bond_nodes[swap_bond]`
            bool committed_pair = false;
            bond_nodes[static_cast<size_t>(b)]->iterate_commit_while([&](Tr& tr) -> bool {
                committed_pair = false;
                auto& pa = tr[*rep_nodes[static_cast<size_t>(b)]];
                auto& pb = tr[*rep_nodes[static_cast<size_t>(b + 1)]];
                if (pa.swept_epoch != epoch_next || pb.swept_epoch != epoch_next) {
                    return false;  // Partner still sweeping; partner will commit when it arrives
                }
                if (pa.swapped_epoch >= epoch_next) {
                    return false;  // Partner already committed this swap
                }

                const auto& eps_a = pa.state_handle->spectrum();
                const auto& eps_b = pb.state_handle->spectrum();
                const int diff_a = pa.state_handle->gs_hamming_distance();
                const int diff_b = pb.state_handle->gs_hamming_distance();

                const double lzf_ab = eval_log_zf(eps_b, betas_ptr[b]);
                const double lzf_ba = eval_log_zf(eps_a, betas_ptr[b + 1]);
                const double d_sw = (lzf_ab + lzf_ba) - (pa.log_zf + pb.log_zf);
                if (sw_end > n_therm) {
                    pa.swap_attempts += 1;
                }
                const double u_sw = deterministic_swap_uniform(master_seed, epoch, b);
                if (d_sw >= 0.0 || std::log(u_sw) < d_sw) {
                    // Pure CoW Payload swap (8-byte tagged local_shared_ptr swap + scalars; zero heap mutation!)
                    local_shared_ptr<QmcStmStateBase> tmp = pa.state_handle;
                    pa.state_handle = pb.state_handle;
                    pb.state_handle = tmp;
                    pa.log_zf = lzf_ab;
                    pb.log_zf = lzf_ba;
                    pa.rem_wait = 0;
                    pb.rem_wait = 0;
                    pa.accel_mode = (use_hybrid_accel && sum_p_vac_ptr[b] <= 3.0 && diff_b <= 4);
                    pb.accel_mode = (use_hybrid_accel && sum_p_vac_ptr[b + 1] <= 3.0 && diff_a <= 4);
                    pa.just_swapped = true;
                    pb.just_swapped = true;
                    if (run_h) {
                        pa.gs_hamming = diff_b;
                        pb.gs_hamming = diff_a;
                        pa.last_energy_per_spin = eval_ep_per_spin(eps_b, betas_ptr[b]);
                        pb.last_energy_per_spin = eval_ep_per_spin(eps_a, betas_ptr[b + 1]);
                    }
                    if (sw_end > n_therm) {
                        pa.swap_accepts += 1;
                    }
                }
                pa.swapped_epoch = epoch_next;
                pb.swapped_epoch = epoch_next;
                committed_pair = true;
                return true;
            });

            if (committed_pair) {
                work_q->push(encode_token(epoch_next, b));
                work_q->push(encode_token(epoch_next, b + 1));
            }
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(static_cast<size_t>(std::max(0, n_workers - 1)));
    for (int t = 1; t < n_workers; ++t) {
        threads.emplace_back(worker_loop);
    }
    worker_loop();
    for (auto& th : threads) {
        th.join();
    }

    int64_t total_commits = 0;
    for (int k = 0; k < n_t; ++k) {
        total_commits += static_cast<int64_t>(rep_nodes[static_cast<size_t>(k)]->numTransactionsCommitted());
    }
    for (int b = 0; b + 1 < n_t; ++b) {
        total_commits += static_cast<int64_t>(bond_nodes[static_cast<size_t>(b)]->numTransactionsCommitted());
        Shot shot(*rep_nodes[static_cast<size_t>(b)]);
        const auto& pl = shot[*rep_nodes[static_cast<size_t>(b)]];
        swap_att_out(b) = static_cast<double>(pl.swap_attempts);
        swap_acc_out(b) = static_cast<double>(pl.swap_accepts);
    }

    // Release hard-links cleanly before destructing nodes
    for (int b = 0; b + 1 < n_t; ++b) {
        bond_nodes[static_cast<size_t>(b)]->releaseAll();
    }
    if (run_h) {
        run_h->check_or_throw_stopped();
    }
    return total_commits;
}

}  // namespace equipoise
