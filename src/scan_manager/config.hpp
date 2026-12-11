
/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "creator/config.hpp"
#include "exec/config.hpp"
#include "exec/thread_defaults.hpp"
#include "scan_manager/preparation_options.hpp"

#include <cucascade/io/config.hpp>
#include <cucascade/io/cufile/config.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace sirius::scan_manager {

/// Unresolved uring fallback; hardware resolution uses 2 reactors below 32 CPU
/// hardware threads and 4 otherwise, unless YAML explicitly sets the count.
inline constexpr std::size_t default_uring_n_reactors = 4;

/// Sirius keeps read-path chunks in cuCascade's pinned host cache for reuse,
/// with LRU eviction under memory pressure. Keep this default independent of
/// cuCascade's library defaults; YAML can still select none, os, or idle eviction.
[[nodiscard]] inline cucascade::io::cache::config default_cache_config() noexcept
{
  auto c     = cucascade::io::cache::config{};
  c.mode     = cucascade::io::cache::cache_mode::cucs;
  c.eviction = cucascade::io::cache::eviction_policy::lru;
  c.apply_mode();
  return c;
}

/// Sirius's unresolved uring backend config: cuCascade's struct defaults with
/// @c n_max_concurrent_scans = 0.  cuCascade's own default is 0 as well; the
/// explicit assignment keeps Sirius's choice independent of it.
///
/// @c sirius_config re-defaults the budget to the pipeline pool size when it
/// resolves a configuration (@c sirius_config::derive_uring_scan_budget), so this
/// zero is what a @c scan_manager_config built directly carries.
/// @c n_max_concurrent_scans_explicit stays false: this is a default, not a
/// value the config named.
[[nodiscard]] inline cucascade::io::uring::config default_uring_config() noexcept
{
  auto c                   = cucascade::io::uring::config{};
  c.n_max_concurrent_scans = 0;
  return c;
}

/// Initial scan-worker default; runtime resolution also covers every eligible
/// NUMA domain. Explicit counts retain their domain-coverage validation.
[[nodiscard]] inline constexpr int default_scan_manager_num_threads()
{
  return exec::derive_thread_defaults(0, 0).scan_manager;
}

/// How the readahead decides *when* to issue the next prefetch.
///
/// The two differ in what they assume the backend costs.  A round trip to an
/// object store is dead time no matter what else is running, so the deeper the
/// queue the better; a local NVMe read competes with the executor's own reads
/// for the same device, so issuing one while a scan is running just reorders
/// the queue rather than adding throughput.
enum class prefetch_strategy {
  /// Keep the backend's scan budget occupied at all times: every wake-up fills
  /// every free slot.  What an object store wants -- latency is hidden only by
  /// having more requests outstanding.
  eager,
  /// Issue one prefetch each time the executor deploys a task that is NOT a
  /// scan.  A non-scan task means a pipeline thread just went to compute rather
  /// than to read, so the device is idle and this prefetch costs nothing that
  /// the executor wanted.  What a local file wants.
  opportunistic,
};

/// Parse a @ref prefetch_strategy from its lowercase YAML spelling.
inline bool string_to_enum(std::string_view sv, prefetch_strategy& out)
{
  static const std::unordered_map<std::string_view, prefetch_strategy> map = {
    {"eager", prefetch_strategy::eager},
    {"opportunistic", prefetch_strategy::opportunistic},
  };
  auto it = map.find(sv);
  if (it == map.end()) { return false; }
  out = it->second;
  return true;
}

/// Render a @ref prefetch_strategy as its canonical lowercase name.
inline bool enum_to_string(prefetch_strategy s, std::string& out)
{
  switch (s) {
    case prefetch_strategy::eager: out = "eager"; return true;
    case prefetch_strategy::opportunistic: out = "opportunistic"; return true;
  }
  return false;
}

/// Whether cuFile-backed Parquet scans read each file's column chunks of a split in one
/// vectored device request (the bulk route of @c materialize_parquet) instead of cuDF's
/// general reader, which issues one request per contiguous run of chunks.  cuCascade's cuFile
/// lanes only coalesce the slices of one request, so the bulk route is what lets them coalesce.
enum class cufile_bulk_read_mode {
  /// Bulk for cuFile scans (the default).
  on,
  /// Never: cuFile scans keep cuDF's general reader.
  off,
};

/// IO backend that serves managed reads.
enum class io_backend {
  /// cuCascade's native IO stack: uring for local paths, REST for @c s3:// URLs.
  native,
  /// cuFile for local files, REST for @c s3:// URLs.
  cufile,
};

/// Parse a @ref io_backend from its lowercase YAML spelling.  @c "sirius" is the
/// deprecated spelling of @c "native" and is still accepted.
inline bool string_to_enum(std::string_view sv, io_backend& out)
{
  static const std::unordered_map<std::string_view, io_backend> map = {
    {"native", io_backend::native},
    {"sirius", io_backend::native},  // deprecated alias
    {"cufile", io_backend::cufile},
  };
  auto it = map.find(sv);
  if (it != map.end()) {
    out = it->second;
    return true;
  }
  return false;
}

/// Render a @ref io_backend as its canonical lowercase name.
inline bool enum_to_string(io_backend b, std::string& s)
{
  switch (b) {
    case io_backend::native: s = "native"; return true;
    case io_backend::cufile: s = "cufile"; return true;
  }
  return false;
}

/// What the readahead scan manager is started with, resolved from the config
/// and the backend serving the scans.  A @c budget of zero means it does not run.
struct readahead_plan {
  std::size_t budget{0};
  prefetch_strategy strategy{prefetch_strategy::eager};
};

/// Bound on the pinned cache memory one query's read-ahead splits may hold at
/// once -- staged by the readahead and not yet disposed by their scans.  One
/// split is always admitted, so neither form can turn the readahead off.
struct readahead_memory_bound {
  /// Staging bytes; takes precedence over @ref scans when set.
  std::optional<std::size_t> bytes{};
  /// Splits, each at its own size; zero is no bound.  Used when @ref bytes is unset.
  std::size_t scans{0};
  /// Whether the readahead also claims the memory it stages into from the HOST
  /// space, so that it is there when HOST fills up with spills: the whole of
  /// @ref bytes at its first split when that is set, otherwise each split's
  /// bytes as it is staged, and in both cases given back once the scans are done
  /// reading ahead.  Only sound where the readahead is the one staging chunks.
  bool reserve{false};
};

/// The scan depth and scheduling preference published by one IO backend.
struct backend_readahead_policy {
  std::size_t budget{0};
  prefetch_strategy strategy{prefetch_strategy::eager};
};

/// Select the backend policy that can sustain the most concurrent scans.
///
/// Callers supply only backends that serve the current query. Keeping that
/// boundary explicit prevents an ioctx retained from an earlier query from
/// changing this query's readahead policy. The strategy travels with the
/// winning budget so a mixed local/object-store query is not assigned one
/// backend's queue depth and another backend's scheduling model.
[[nodiscard]] inline backend_readahead_policy select_readahead_backend(
  std::span<backend_readahead_policy const> backends) noexcept
{
  backend_readahead_policy selected{};
  bool have_backend = false;
  for (auto const& backend : backends) {
    if (!have_backend || backend.budget > selected.budget) {
      selected     = backend;
      have_backend = true;
    }
  }
  return selected;
}

/**
 * @brief Configuration for the background host->GPU memory prefetcher
 *        (see scan_manager/memory_prefetcher.hpp).
 *
 * Set via the yaml block sirius.executor.scan_manager.memory_prefetcher.
 * Disabled by default; single-GPU configurations only (the prefetcher logs a
 * warning and disables itself when more than one GPU space is configured).
 */
struct memory_prefetcher_config {
  /// Master switch; when false the prefetcher is never constructed.
  bool enable{false};
  /// Number of prefetch worker threads. Each drives one in-flight batch
  /// conversion on its own stream, so this bounds conversion concurrency.
  std::size_t num_threads{2};
  /// Keep at least this fraction of the GPU space free after each prefetch;
  /// the reservation for a batch is only attempted above this floor, so the
  /// prefetcher backs off well before competing with pipeline reservations.
  double min_free_fraction{0.4};
  /// Worker sweep interval while waiting for headroom / new splits.
  std::size_t poll_interval_ms{2};
  /// A connector is considered actively draining (and skipped) until this
  /// long has passed since its last pop. Must exceed the scan's inter-pop
  /// interval (~10-40ms per 5GB batch) or sweeps race the scan.
  std::size_t drain_quiet_ms{100};
};

/**
 * @brief Configuration for the scan_manager.
 *
 * @c backend selects the IO stack: @ref io_backend::native routes local paths
 * to @c uring_ioctx and @c s3:// URLs to the REST backend (cuCascade's native
 * io_uring HTTP/1.1 transport with kTLS or user-space TLS); @ref io_backend::cufile
 * uses cuFile for local files and the same REST backend for @c s3://. Object-store
 * LIST and glob use the REST backend either way. Reads go through
 * @c cucascade::io::datasource. Raw HTTP(S) URLs are unsupported; use @c s3://
 * paths with an object-store endpoint instead. Both backends serve every
 * configured GPU.
 *
 * The backend sub-configs are cuCascade's own structs; @ref to_io_config hands
 * them to the @c cucascade::io::io_context_registry.
 *
 * @c cache is the read path's whole caching configuration, and its only home;
 * @ref apply_cache_mode derives @c uring.use_odirect and
 * @c cache.dispose_on_idle from it, so neither is settable on its own.
 *
 * Sub-configs:
 *  - @c uring   — uring reactor tunables (local-disk IO path).
 *  - @c rest    — REST reactor tunables (S3/object-store IO path).
 *  - @c cufile  — local cuFile read tunables (no fs_cache or cache-driven readahead).
 *  - @c cache   — caching mode, eviction policy and prefetching-cache tunables.
 *  - @c object_store — object-store credentials and endpoint.
 */
struct scan_manager_config {
  preparation_config preparation;
  exec::thread_pool_config thread_pool{.num_threads        = default_scan_manager_num_threads(),
                                       .thread_name_prefix = "scan_manager"};
  /// YAML preserves explicit values even when numerically equal to the default.
  /// C++ callers assigning that same value should also set this flag to request a hard limit.
  bool num_threads_explicit{false};
  /// IO backend that serves managed reads.
  io_backend backend{io_backend::native};

  /// Number of uring reactors per GPU Sirius reads into, for the local-disk IO path (each one
  /// worker thread and one ring, bound to its GPU and placed on the GPU's NUMA node; each
  /// allocates its pinned staging at @c ioctx::start()).  A reactor serves both reads and
  /// writes of its GPU.  Host reads prefer a reactor on the NUMA node they are hinted to (else
  /// the submitting thread's node).  Without GPUs this is the size of the one pool.
  std::size_t uring_n_reactors{default_uring_n_reactors};

  /// Number of REST reactors per GPU Sirius reads into, for the S3/object-store IO path (each
  /// one worker thread with its own io_uring ring and HTTP/1.1 connection pool, placed on its
  /// GPU's NUMA node), per routed REST context.  Each distinct resolved object-store
  /// configuration (endpoint or credentials) builds its own context, so N resident
  /// configurations hold N pools of `rest_n_reactors x #GPUs` reactors, each with up to
  /// @c rest.max_connections slots per reactor.  0 sizes each whole pool from the egress NIC
  /// (at least one reactor per GPU): one reactor per NIC queue IRQ CPU, pinned to it
  /// (@c rest.pin_to_irq_cpus) when that CPU is local to the reactor's GPU, when the IRQs are
  /// steered to a strict subset of the NIC's NUMA-node cores; 2 reactors otherwise.
  std::size_t rest_n_reactors{2};

  /// Keep Sirius's own thread pools (GPU pipeline, scan manager, task creator,
  /// downgrade) off the CPUs the REST reactors pin to (cuCascade's
  /// @c planned_reactor_cpus) and off every steered queue-IRQ CPU of the NICs the
  /// REST pool uses (@c planned_nic_irq_cpus), so those CPUs carry only the NIC's
  /// interrupts and the reactors.  The GPU pipeline executors then run on the
  /// remaining CPUs of their GPU's NUMA node.  No effect when the NIC IRQs are not
  /// steered to a strict subset of their node's CPUs.
  bool reserve_rest_reactor_cpus{true};

  /// Allow DuckDB byte caching through sirius_httpfs; a startup policy captured per handle.
  bool httpfs_external_file_cache{false};

  /// Engine-owned process CPU boundary, sampled from the main-thread affinity and cgroup
  /// allowance at configuration resolution. Used by metadata and lazy I/O/control startup.
  std::vector<int> startup_cpus;
  /// Default CPU mask for lazy control/native workers, excluding reserved reactor CPUs.
  /// Independent of the metadata pool's explicit cpu_affinity override.
  std::vector<int> worker_startup_cpus;

  /// Read route of cuFile-backed Parquet scans (see @ref cufile_bulk_read_mode and
  /// @ref reads_cufile_in_bulk).  YAML @c cufile_bulk_read: @c on | @c off (@c auto is
  /// accepted as @c on).
  cufile_bulk_read_mode cufile_bulk_read{cufile_bulk_read_mode::on};

  /// Scans the readahead scan manager may keep in flight, and the switch that
  /// runs it at all.  Unset (the default) defers to the caching configuration:
  /// with a cache on, the budget is the backend reactor's own
  /// @c n_max_concurrent_scans (see @ref resolve_readahead); with
  /// @c cache.mode of @c none there is nothing to read ahead into and the
  /// readahead does not run.  Set it to @c 0 to turn the readahead off even
  /// with a cache on, or to a positive count to override the backend's budget.
  std::optional<std::size_t> max_readahead_scans{};

  /// Pinned cache memory one query's readahead may hold: the staging chunks of
  /// the splits it has read ahead and whose scans are not yet done with them.
  /// Unset (the default) derives the bound from the scan budget instead; see
  /// @ref resolve_readahead_memory.  One split is always admitted, however large.
  std::optional<std::size_t> max_readahead_bytes{};

  /// The memory bound of a readahead running with @p scan_budget (the budget of
  /// its @ref readahead_plan).  An explicit @ref max_readahead_bytes is the
  /// whole answer.  Unset, the bound is counted in splits: the ones the
  /// readahead may have in flight plus the ones the executor can be reading at
  /// once, because a split holds its chunks until its scan is done with it --
  /// counting only the scan budget would stop the readahead whenever every
  /// pipeline thread was busy on a split it had read ahead.
  [[nodiscard]] readahead_memory_bound resolve_readahead_memory(
    std::size_t scan_budget) const noexcept
  {
    // Claimed from the HOST space only where the readahead is what stages the
    // cache's chunks: elsewhere every published split stages its own, outside
    // any claim made here, and would use the claimed room up.
    bool const reserve = defers_prefetch_staging();
    if (max_readahead_bytes.has_value()) {
      return {.bytes = max_readahead_bytes, .scans = 0, .reserve = reserve};
    }
    return {.bytes   = std::nullopt,
            .scans   = scan_budget + (pipeline_width > 0 ? pipeline_width : scan_budget),
            .reserve = reserve};
  }

  /// Whether the cache's staging buffers are attached by the readahead, when it
  /// takes a split, rather than for every split as it is published.  True under
  /// @c cache.eviction: @c idle: a chunk is dropped as soon as its scan is done
  /// with it, so a buffer attached at publication would hold pinned memory from
  /// publication to disposal only to save a demand read its own staging.
  [[nodiscard]] bool defers_prefetch_staging() const noexcept { return cache.dispose_on_idle; }

  /// When the readahead issues.  Unset (the default) takes the serving
  /// backend's own preference — @c eager for an object store, @c opportunistic
  /// for a local (uring) device (see @ref prefetch_strategy).  Set it to pin one
  /// strategy whatever the backend.
  std::optional<prefetch_strategy> readahead_strategy{};

  /// Scans the executor can have running at once — the pipeline pool's width.
  /// The budget @c opportunistic schedules against, since one prefetch per
  /// non-scan deployment is only useful while the executor could still take
  /// another scan.  Stamped by @c sirius_config from the pipeline config on
  /// both the config-file and the defaults path; zero means "not stamped", and
  /// the backend's own budget is used instead.
  std::size_t pipeline_width{0};

  /// Local (uring) reactor configuration. @c use_odirect is derived from
  /// @ref cache; physical operation size is selected by the worker.  Defaults
  /// to @ref default_uring_config (budget 0 until @c sirius_config derives it).
  cucascade::io::uring::config uring{default_uring_config()};

  /// REST (S3/object-store) reactor configuration — timeouts, TLS policy,
  /// logical merge hints, retry policy, connection pool, transport and reactor
  /// placement. Physical GET sizing is worker-owned, bounded by
  /// @c min_segment_bytes / @c max_segment_bytes.
  cucascade::io::rest::config rest{};

  /// Local cuFile read tunables. cuFile cannot use fs_cache, so cache-driven
  /// readahead is disabled independently of cache.mode for these reads.
  cucascade::io::cufile::config cufile{};

  /// The read path's caching configuration: mode, eviction policy and the
  /// prefetching cache's tunables.  One block, rather than a mode here and the
  /// tunables in a sibling one.
  cucascade::io::cache::config cache{default_cache_config()};

  /// Object-store credentials and endpoint consumed by the REST reactor.
  /// Empty fields disable the S3/REST backend.
  cucascade::io::object_store_config object_store{};

  /// Background host->GPU memory prefetcher for queued pinned-cache scan
  /// splits. Disabled by default.
  memory_prefetcher_config memory_prefetcher{};

  /// Whether cuFile-backed Parquet scans take the bulk route (see @ref cufile_bulk_read).
  /// Only meaningful with @c backend: cufile.
  [[nodiscard]] bool reads_cufile_in_bulk() const noexcept
  {
    return cufile_bulk_read != cufile_bulk_read_mode::off;
  }

  /// Refresh the knobs derived from @ref cache.
  void apply_cache_mode() noexcept
  {
    cache.apply_mode();
    uring.use_odirect = cache.use_odirect();
  }

  /// The cuCascade io configuration for the @c io_context_registry: the backend
  /// sub-configs and reactor counts copied verbatim, @ref backend mapped onto
  /// cuCascade's enum, and the cache-derived knobs refreshed.
  [[nodiscard]] cucascade::io::io_config to_io_config() const
  {
    cucascade::io::io_config out{};
    switch (backend) {
      case io_backend::native: out.backend = cucascade::io::io_backend::native; break;
      case io_backend::cufile: out.backend = cucascade::io::io_backend::cufile; break;
    }
    out.uring_n_reactors = uring_n_reactors;
    out.rest_n_reactors  = rest_n_reactors;
#ifdef CUCASCADE_HAS_CUFILE
    out.cufile = cufile;
#endif
    out.uring        = uring;
    out.rest         = rest;
    out.cache        = cache;
    out.object_store = object_store;
    out.apply_cache_mode();
    return out;
  }

  /// The cuFile configuration the default cufile context is built with: @ref cufile,
  /// with an empty @c devices list narrowed to @p gpu_ids (the GPUs Sirius reads
  /// into), so a reactor and its arena exist only on those.
  ///
  /// @throws std::invalid_argument when @c cufile.devices is not @p gpu_ids (in any
  ///         order): a GPU outside them would hold a reactor and arena that serve no
  ///         read, and scans are placed on every one of them, while a device read on a
  ///         GPU the context does not serve fails.
  [[nodiscard]] cucascade::io::cufile::config resolved_cufile(std::span<int const> gpu_ids) const
  {
    auto out = cufile;
    if (out.devices.empty()) {
      out.devices.assign(gpu_ids.begin(), gpu_ids.end());
      return out;
    }
    for (int const device : out.devices) {
      if (std::ranges::find(gpu_ids, device) == gpu_ids.end()) {
        throw std::invalid_argument("'cufile.devices': GPU " + std::to_string(device) +
                                    " is not one Sirius reads into");
      }
    }
    for (int const device : gpu_ids) {
      if (std::ranges::find(out.devices, device) == out.devices.end()) {
        throw std::invalid_argument("'cufile.devices': must list GPU " + std::to_string(device) +
                                    " too: Sirius places scans on every GPU it reads into");
      }
    }
    return out;
  }

  /// Resolve what the readahead should run with, or a budget of 0 to not run
  /// it at all.  @p backend_budget and @p backend_strategy come from the
  /// backend serving the scans — its @c n_max_concurrent_scans and the
  /// preference implied by its reactor type — and are what an unset
  /// @ref max_readahead_scans / @ref readahead_strategy defers to.
  [[nodiscard]] readahead_plan resolve_readahead(std::size_t backend_budget,
                                                 prefetch_strategy backend_strategy) const noexcept
  {
    readahead_plan plan{.budget = 0, .strategy = readahead_strategy.value_or(backend_strategy)};
    // An explicit budget is the whole answer, zero (off) included.
    if (max_readahead_scans.has_value()) {
      plan.budget = *max_readahead_scans;
      return plan;
    }
    // Without a cache the readahead has nowhere to read into: a prefetched
    // chunk would be dropped before its scan ever asked for it.
    if (!cache.enabled()) { return plan; }
    // A backend budget of zero is the backend opting out of readahead entirely
    // (an explicit `n_max_concurrent_scans: 0`, or the unresolved default of
    // default_uring_config).  Honor it even under the opportunistic strategy,
    // which would otherwise substitute the pipeline width and run a readahead
    // the backend asked not to have.
    if (backend_budget == 0) { return plan; }
    // Opportunistic schedules against what the executor can run, not what the
    // device can queue: one prefetch per non-scan deployment is only useful
    // while a pipeline thread could still pick up another scan.
    plan.budget = plan.strategy == prefetch_strategy::opportunistic && pipeline_width > 0
                    ? pipeline_width
                    : backend_budget;
    return plan;
  }
};

// Resolve only after GPU topology and CPU restrictions determine eligible domains.
// Preserve direct C++ overrides as well as explicitly supplied YAML values.
inline int resolve_scan_manager_num_threads(scan_manager_config const& config, size_t domains)
{
  auto workers   = config.thread_pool.num_threads;
  auto automatic = default_scan_manager_num_threads();
  if (workers <= 0) throw std::invalid_argument("scan_manager.num_threads must be positive");
  if (config.num_threads_explicit || workers != automatic) {
    if (static_cast<size_t>(workers) < domains)
      throw std::invalid_argument("scan_manager.num_threads must cover each eligible NUMA domain");
    return workers;
  }
  if (domains > static_cast<size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("too many scan metadata NUMA domains");
  return std::max(workers, static_cast<int>(domains));
}

/// Whether the cuFile arena @p cfg asks for ((read_slots_per_lane + 1) x lanes x lane_bytes
/// bytes) is representable.
[[nodiscard]] inline bool cufile_arena_fits(cucascade::io::cufile::config const& cfg) noexcept
{
  std::size_t slots = 0;
  std::size_t bytes = 0;
  return !__builtin_add_overflow(cfg.read_slots_per_lane, std::size_t{1}, &slots) &&
         !__builtin_mul_overflow(slots, cfg.lanes, &slots) &&
         !__builtin_mul_overflow(slots, cfg.lane_bytes, &bytes);
}

// Validate before any pool/reactor starts. Both defaults and explicit C++ overrides use this path.
inline scan_manager_config validate_scan_manager_config(scan_manager_config config)
{
  (void)config.preparation.resolve(config.thread_pool.num_threads);
  if (config.cufile.lanes == 0) { throw std::invalid_argument("'cufile.lanes': must be positive"); }
  if (config.cufile.read_slots_per_lane == 0) {
    throw std::invalid_argument("'cufile.read_slots_per_lane': must be positive");
  }
  if (config.cufile.lane_bytes == 0 ||
      config.cufile.lane_bytes % cucascade::io::IO_BLOCK_SIZE != 0) {
    throw std::invalid_argument("'cufile.lane_bytes': must be a positive multiple of 4 KiB");
  }
  if (!cufile_arena_fits(config.cufile)) {
    throw std::invalid_argument(
      "'cufile.read_slots_per_lane': the arena ((read_slots_per_lane + 1) x lanes x lane_bytes) "
      "is larger than the address space");
  }
  return config;
}
}  // namespace sirius::scan_manager
