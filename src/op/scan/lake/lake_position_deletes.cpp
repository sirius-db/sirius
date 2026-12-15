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

#include "op/scan/lake/lake_position_deletes.hpp"

#include "cudf/cudf_utils.hpp"
#include "io/path_utils.hpp"
#include "log/logging.hpp"
#include "memory/runtime_stream_pool.hpp"
#include "op/scan/block_span.hpp"
#include "op/scan/lake/lake_position_reader.hpp"
#include "op/scan/lake/lake_scan_catalog.hpp"
#include "op/scan/lake/lake_scan_outcome.hpp"
#include "op/scan/lake/lake_scan_request.hpp"
#include "op/scan/lake/lake_store_route.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/detail/error.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/object_store_config.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <system_error>
#include <tuple>
#include <utility>
#include <vector>

namespace sirius::op::scan::lake {

std::shared_ptr<iceberg_delete_sets const> position_visibility::sets_of(std::int64_t scan_id) const
{
  std::lock_guard lock(_mutex);
  if (!_installed) return nullptr;
  auto const found = _sets.find(scan_id);
  return found == _sets.end() ? nullptr : found->second;
}

void position_visibility::install(scan_sets sets)
{
  std::lock_guard lock(_mutex);
  if (_installed) return;
  _sets      = std::move(sets);
  _installed = true;
}

bool position_visibility::installed() const
{
  std::lock_guard lock(_mutex);
  return _installed;
}

void position_visibility::note_first_claim() const noexcept
{
  std::shared_ptr<preparation_observer> observer;
  {
    std::lock_guard lock(_mutex);
    observer = _observer;
  }
  if (observer) observer->first_claims.fetch_add(1, std::memory_order_relaxed);
}

void position_visibility::observe(std::shared_ptr<preparation_observer> observer)
{
  std::lock_guard lock(_mutex);
  _observer = std::move(observer);
}

struct preparation_fence::state {
  std::mutex mutex;
  std::condition_variable released;
  std::uint64_t uses = 0;
};

preparation_fence::preparation_fence() : _state(std::make_shared<state>()) {}

std::shared_ptr<void> preparation_fence::hold()
{
  {
    std::lock_guard lock(_state->mutex);
    ++_state->uses;
  }
  // The use keeps the fence's state: it may be returned after the fence itself is gone.
  return std::shared_ptr<void>(nullptr, [state = _state](void*) {
    {
      std::lock_guard lock(state->mutex);
      --state->uses;
    }
    state->released.notify_all();
  });
}

void preparation_fence::wait() const
{
  std::unique_lock lock(_state->mutex);
  _state->released.wait(lock, [&] { return _state->uses == 0; });
}

std::string read_path_of(route_table const& routes, std::string const& location)
{
  if (routes.binding_for(location).local) return local_path_of(location);
  // The binding matched the scheme in any case; the backend names it in lower case.
  auto path = location;
  path.replace(0, 5, "s3://");
  return path;
}

namespace {

// Admission sizes the device reservation. The stream allocator enforces it even when
// dictionary expansion costs more than the footer suggests.
constexpr std::uint64_t k_row_device_bytes = 320;
constexpr std::uint64_t k_device_floor     = std::uint64_t{16} << 20;

[[noreturn]] void fail(reason why, char const* what)
{
  throw lake_scan_error(why, phase::preparation, what);
}

std::uint64_t add(std::uint64_t a, std::uint64_t b) noexcept
{
  return a > std::numeric_limits<std::uint64_t>::max() - b
           ? std::numeric_limits<std::uint64_t>::max()
           : a + b;
}

std::uint64_t times(std::uint64_t a, std::uint64_t b) noexcept
{
  return b != 0 && a > std::numeric_limits<std::uint64_t>::max() / b
           ? std::numeric_limits<std::uint64_t>::max()
           : a * b;
}

std::uint64_t round_up(std::uint64_t bytes, std::uint64_t quantum) noexcept
{
  if (quantum <= 1 || bytes == 0) return bytes;
  return times(add(bytes, quantum - 1) / quantum, quantum);
}

/// The observer of an attempt, which may be absent.
struct witness {
  preparation_observer* seen = nullptr;

  void count(std::atomic<std::uint64_t> preparation_observer::* member) const noexcept
  {
    if (seen) (seen->*member).fetch_add(1, std::memory_order_relaxed);
  }
  void set(std::atomic<std::uint64_t> preparation_observer::* member,
           std::uint64_t value) const noexcept
  {
    if (seen) (seen->*member).store(value, std::memory_order_relaxed);
  }
  void raise(std::atomic<std::uint64_t> preparation_observer::* member,
             std::uint64_t value) const noexcept
  {
    if (!seen) return;
    auto& peak   = seen->*member;
    auto current = peak.load(std::memory_order_relaxed);
    while (current < value && !peak.compare_exchange_weak(current, value)) {}
  }
};

/// One distinct sidecar of the build.
struct sidecar {
  delete_file const& descriptor;
  std::shared_ptr<scan_observer> observer;
  std::vector<std::size_t> listed_by;
  std::unique_ptr<cucascade::io::datasource> source;
  position_reader::footer* footer = nullptr;
};

/// A data file that lists a delete, in one scan.
struct target {
  std::int64_t scan_id = -1;
  std::string read_path;
  std::string_view key;
  std::uint64_t listed_rows  = 0;
  std::uint64_t listed_files = 0;
  std::uint64_t offset = 0, matched = 0;
};

void check_stop(std::stop_token const& stop)
{
  if (stop.stop_requested()) fail(reason::lake_cancelled, "the caller stopped the preparation");
}

/// Opens a sidecar through its route and checks that it is the declared object. The scan's
/// observer is told as for a data file: the request for a context, and the open.
void open(sidecar& file,
          route_table const& routes,
          preparation_environment const& environment,
          std::stop_token const& stop,
          witness const& seen)
{
  auto const& descriptor                           = file.descriptor;
  auto const& route                                = routes.binding_for(descriptor.location);
  cucascade::io::object_store_config const* config = nullptr;
  auto const path                                  = read_path_of(routes, descriptor.location);
  std::string_view endpoint;
  if (!route.local) {
    auto const& store = routes.stores()->io_config_of(route.store_index);
    config            = store.get();
    endpoint          = store->endpoint;
  }
  auto* const observer = file.observer.get();
  seen.count(&preparation_observer::reader_starts);
  std::shared_ptr<cucascade::io::ioctx> io;
  bool refused = false;
  try {
    io = environment.io_context(config, path);
  } catch (lake_scan_error const&) {
    throw;
  } catch (std::bad_alloc const&) {
    throw;
  } catch (std::exception const&) {
    refused = true;
  }
  if (observer) {
    observer->factory_requests.fetch_add(1, std::memory_order_relaxed);
    if (observer->on_factory_request)
      observer->on_factory_request(io ? endpoint : std::string_view{});
  }
  if (refused || !io) fail(reason::lake_io, "no backend serves a sidecar");
  check_stop(stop);
  if (observer && observer->before_open) observer->before_open(descriptor.location, endpoint);
  // The observer may have blocked.
  check_stop(stop);
  if (observer) {
    observer->open_attempts.fetch_add(1, std::memory_order_relaxed);
    if (!endpoint.empty()) observer->stat_attempts.fetch_add(1, std::memory_order_relaxed);
  }
  std::optional<reason> failure;
  try {
    // A REST footer probe would retain a suffix on every open handle, before its size check.
    file.source = sirius::io::open_datasource(io, path);
  } catch (lake_scan_error const&) {
    throw;
  } catch (std::bad_alloc const&) {
    throw;
  } catch (cucascade::io::credential_error const&) {
    failure = reason::lake_credentials;
  } catch (cucascade::io::object_changed_error const&) {
    failure = reason::lake_object_changed;
  } catch (std::exception const&) {
    failure = reason::lake_io;
  }
  if (observer && observer->after_open_issued) observer->after_open_issued(descriptor.location);
  check_stop(stop);
  if (failure) fail(*failure, "the store did not open a sidecar");
  // A declaration names its object by size as well: the handle that is read must have it.
  if (!file.source || file.source->size() != descriptor.size)
    fail(reason::lake_object_size, "a sidecar does not have its declared size");
  auto const& object = file.source->get_io_object();
  if (descriptor.version &&
      (!object.validation_tag_is_strong() || object.validation_tag() != descriptor.version->value))
    fail(reason::lake_object_version, "a sidecar does not have its declared version");
  seen.count(&preparation_observer::sidecars_opened);
}

std::uint64_t device_bytes_of(position_reader::row_group const& group) noexcept
{
  auto const encoded = add(group.path.encoded, group.position.encoded);
  auto const plain   = add(group.path.uncompressed, group.position.uncompressed);
  return add(add(encoded, times(plain, 2)), times(group.rows, k_row_device_bytes));
}

// One device range per declared target. No per-row-group owners or concatenation
// lists survive a chunk, even when a sidecar is shared across scans.
void select_positions(position_reader::batch batch,
                      std::span<std::size_t const> listed_by,
                      std::span<target> targets,
                      std::int64_t* matches,
                      ::cuda::stream_ref stream,
                      rmm::device_async_resource_ref mr)
{
  if (batch.positions.empty()) return;
  auto const rows   = static_cast<cudf::size_type>(batch.positions.size());
  auto const upload = [stream, mr](auto values) {
    return rmm::device_buffer(values.data(), values.size_bytes(), stream, mr);
  };
  auto offsets = std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
                                                rows + 1,
                                                upload(batch.offsets),
                                                rmm::device_buffer{},
                                                0);
  auto paths   = cudf::make_strings_column(rows, std::move(offsets), std::move(batch.chars), 0, {});
  auto positions = upload(batch.positions);
  cudf::column_view const where{
    cudf::data_type{cudf::type_id::INT64}, rows, positions.data(), nullptr, 0};
  // The next chunk overwrites the same host storage.
  if (cudaStreamSynchronize(stream.get()) != cudaSuccess)
    fail(reason::lake_internal, "the sidecar upload did not finish successfully");

  while (!listed_by.empty()) {
    auto const key = targets[listed_by.front()].key;
    cudf::string_scalar const name(key, true, stream, mr);
    auto const same = cudf::binary_operation(paths->view(),
                                             name,
                                             cudf::binary_operator::EQUAL,
                                             cudf::data_type{cudf::type_id::BOOL8},
                                             stream,
                                             mr);
    auto const selected =
      sirius::apply_retention_mask(cudf::table_view{{where}}, same->view(), stream, mr);
    auto const count = static_cast<std::uint64_t>(selected->num_rows());
    do {
      auto& wanted = targets[listed_by.front()];
      listed_by    = listed_by.subspan(1);
      if (!count) continue;
      if (count > wanted.listed_rows - wanted.matched)
        fail(reason::lake_position_file_corrupt, "a sidecar exceeded its row count");
      RMM_CUDA_TRY(cudaMemcpyAsync(matches + wanted.offset + wanted.matched,
                                   selected->get_column(0).view().data<std::int64_t>(),
                                   count * sizeof(std::int64_t),
                                   cudaMemcpyDeviceToDevice,
                                   stream.get()));
      wanted.matched += count;
    } while (!listed_by.empty() && targets[listed_by.front()].key == key);
  }
}

// Keep both ends of outstanding host transfers and the exclusive stream together.
struct transfer_storage {
  transfer_storage(preparation_environment const& environment,
                   preparation_options const& options,
                   std::size_t files)
    : reader(environment, options, files)
  {
  }
  position_reader::workspace reader;
  // String scalars take their upload sources from the declarations.
  std::vector<std::shared_ptr<request const>> key_owners;
  std::optional<scan_manager::preparation_ledger> retained;
  scan_manager::charged_blocks downloading;
  std::optional<sirius::memory::runtime_stream_pool::lease> lease;
};

class device_work {
 public:
  device_work(cucascade::memory::memory_space& space,
              std::uint64_t bytes,
              witness const& seen,
              std::unique_ptr<transfer_storage>& storage)
    : _device(rmm::cuda_device_id{space.get_device_id()}), _storage(storage), _seen(seen)
  {
    _storage->lease.emplace(sirius::memory::runtime_stream_pool::acquire(space));
    auto reservation = space.make_reservation_or_null(bytes);
    if (!reservation)
      fail(reason::lake_reservation_denied, "the device did not reserve the decode work");
    auto* const allocator = reservation->get_memory_resource_of<cucascade::memory::Tier::GPU>();
    if (!allocator) fail(reason::lake_internal, "the device space has no allocator");
    if (!allocator->attach_reservation_to_tracker(
          stream(),
          std::move(reservation),
          std::make_unique<cucascade::memory::fail_reservation_limit_policy>()))
      fail(reason::lake_reservation_denied, "the device did not reserve the decode work");
    _allocator = allocator;
    _seen.set(&preparation_observer::live_device_bytes, bytes);
  }
  device_work(device_work const&)            = delete;
  device_work& operator=(device_work const&) = delete;
  ~device_work() noexcept
  {
    if (!_allocator) return;
    // Cleanup never replaces the cause. A reported error need not have joined the stream.
    measure();
    auto const status = cudaStreamSynchronize(stream().get());
    if (status != cudaSuccess) {
      log::log_noexcept([&] {
        SIRIUS_LOG_ERROR("Position delete cleanup: stream wait failed: {}",
                         cudaGetErrorName(status));
      });
      if (cudaStreamSynchronize(stream().get()) != cudaSuccess &&
          cudaStreamQuery(stream().get()) != cudaSuccess) {
        // Neither transfer endpoint nor the stream can be reused without a join.
        (void)_storage.release();
        return;
      }
    }
    try {
      reset_reservation();
    } catch (...) {
      log::log_noexcept(
        [] { SIRIUS_LOG_ERROR("Position delete cleanup: reservation reset failed"); });
      (void)_storage.release();
    }
  }

  [[nodiscard]] ::cuda::stream_ref stream() const noexcept { return _storage->lease->get(); }
  [[nodiscard]] rmm::device_async_resource_ref mr() const noexcept
  {
    return rmm::device_async_resource_ref{*_allocator};
  }
  void measure() const noexcept
  {
    if (!_allocator) return;
    try {
      _seen.raise(&preparation_observer::peak_device_bytes,
                  _allocator->get_peak_allocated_bytes(stream()));
    } catch (...) {  // NOLINT(bugprone-empty-catch)
    }
  }
  /// Publication needs a successful join, not just a cleanup attempt.
  void finish()
  {
    measure();
    if (_seen.seen && _seen.seen->before_final_wait) _seen.seen->before_final_wait();
    if (cudaStreamSynchronize(stream().get()) != cudaSuccess)
      fail(reason::lake_internal, "the sidecar preparation stream did not finish successfully");
    try {
      reset_reservation();
    } catch (...) {
      fail(reason::lake_internal, "the sidecar device reservation could not be released");
    }
  }

 private:
  void reset_reservation()
  {
    _allocator->reset_stream_reservation(stream());
    _allocator = nullptr;
    _storage->lease.reset();
    _seen.set(&preparation_observer::live_device_bytes, 0);
  }

  rmm::cuda_set_device_raii _device;
  std::unique_ptr<transfer_storage>& _storage;
  witness _seen;
  cucascade::memory::reservation_aware_resource_adaptor* _allocator = nullptr;
};

void copy_to_host(cudf::column_view const& positions,
                  block_span<std::int64_t> const& host,
                  ::cuda::stream_ref stream)
{
  auto const* const device = positions.data<std::int64_t>();
  for (std::size_t done = 0; done < host.size();) {
    auto const run = host.run(done);
    RMM_CUDA_TRY(cudaMemcpyAsync(run.data(),
                                 device + done,
                                 run.size() * sizeof(std::int64_t),
                                 cudaMemcpyDeviceToHost,
                                 stream.get()));
    done += run.size();
  }
  if (cudaStreamSynchronize(stream.get()) != cudaSuccess)
    fail(reason::lake_internal, "the position download did not finish successfully");
}

}  // namespace

void prepare_positions(std::span<prepared_scan const> scans,
                       std::shared_ptr<route_table const> const& routes,
                       preparation_options const& options,
                       preparation_fence const& fence,
                       preparation_environment const& environment,
                       position_visibility& visibility)
{
  witness const seen{options.observer.get()};
  auto const& limits = options.limits;
  if (!routes) fail(reason::lake_internal, "the build has no routes");

  // What the declarations alone say: the distinct sidecars, and the files that list them.
  std::vector<sidecar> sidecars;
  std::vector<target> targets;
  std::map<std::tuple<std::string_view, std::uint64_t, std::string_view>, std::size_t> distinct;
  for (auto const& scan : scans) {
    if (!scan.value) fail(reason::lake_internal, "a scan of the build has no request");
    auto const deletes = scan.value->delete_files();
    // A file's visibility is found by the path the scan reads it by. A declaration refuses a
    // request that lists a delete and reads two of its files by one path; the same rule holds
    // for a caller that did not come through one.
    if (!deletes.empty()) {
      std::set<std::string> read_paths;
      for (auto const& file : scan.value->files())
        if (!read_paths.insert(read_path_of(*routes, file.location)).second)
          fail(reason::lake_duplicate_file, "two files of a scan are read by one path");
    }
    for (auto const& file : scan.value->files()) {
      if (file.deletes.empty()) continue;
      target wanted;
      wanted.scan_id      = scan.scan_id;
      wanted.read_path    = read_path_of(*routes, file.location);
      wanted.key          = effective_delete_key(file);
      wanted.listed_files = file.deletes.size();
      for (auto const index : file.deletes) {
        auto const& listed = deletes[index];
        // Validation admits no other kind in a build that reaches its preparation.
        if (listed.kind != delete_kind::position)
          fail(reason::lake_internal, "a listed delete is not a position delete");
        auto const tag =
          listed.version ? std::string_view(listed.version->value) : std::string_view{};
        auto const [entry, added] =
          distinct.try_emplace({listed.location, listed.size, tag}, sidecars.size());
        if (added) sidecars.push_back({listed, scan.observer, {}, nullptr});
        auto& listed_by = sidecars[entry->second].listed_by;
        if (listed_by.empty() || listed_by.back() != targets.size())
          listed_by.push_back(targets.size());
      }
      targets.push_back(std::move(wanted));
    }
  }

  std::unique_ptr<transfer_storage> storage;
  std::optional<device_work> device;
  position_visibility::scan_sets prepared;
  bool waited = false, released = false;
  auto const wait_for_uses = [&] {
    if (!waited) {
      fence.wait();
      waited = true;
    }
  };
  auto const release = [&]() noexcept {
    if (!released) {
      bool const submitted = device.has_value();
      device.reset();
      if (submitted && !storage) return;  // Unjoined: the credits are still live.
      storage.reset();
      seen.count(&preparation_observer::fences_released);
      released = true;
    }
  };

  try {
    check_stop(options.stop);
    storage            = std::make_unique<transfer_storage>(environment, options, sidecars.size());
    std::uint64_t rows = 0, largest_chunk = 0, applicable_rows = 0;
    std::size_t scratch = 0;
    for (auto& file : sidecars) {
      check_stop(options.stop);
      open(file, *routes, environment, options.stop, seen);
      file.footer = &storage->reader.read_footer(*file.source, limits.footer_bytes);
      // Advance a copy of the cursor. Payload reads start only after every footer agrees.
      auto cursor         = *file.footer;
      std::uint64_t total = 0;
      while (cursor.remaining) {
        check_stop(options.stop);
        auto const group = cursor.next();
        total            = add(total, group.rows);
        largest_chunk    = std::max(largest_chunk, device_bytes_of(group));
        scratch          = std::max(scratch, group.workspace_bytes());
      }
      if (total != cursor.rows)
        fail(reason::lake_position_file_corrupt, "the row counts of a sidecar disagree");
      seen.count(&preparation_observer::sidecars_validated);
      rows = add(rows, total);
      // Before sorting by key the edges are in scan order. The builder guarantees
      // unique keys within each scan, so one input row can match at most once per scan.
      std::optional<std::int64_t> previous;
      for (auto const index : file.listed_by) {
        auto& wanted       = targets[index];
        wanted.listed_rows = add(wanted.listed_rows, total);
        if (wanted.scan_id != previous) applicable_rows = add(applicable_rows, total);
        previous = wanted.scan_id;
      }
      std::sort(file.listed_by.begin(), file.listed_by.end(), [&](auto a, auto b) {
        return targets[a].key < targets[b].key;
      });
    }
    if (rows > limits.decode_rows)
      fail(reason::lake_position_budget, "the sidecars of the build hold too many rows");
    std::uint64_t listed = 0, largest_target = 0;
    for (auto& wanted : targets) {
      wanted.offset  = listed;
      listed         = add(listed, wanted.listed_rows);
      largest_target = std::max(largest_target, wanted.listed_rows);
    }
    // Positions stay on the device until they are sorted: at most one per listed row, and the
    // sort of the largest file beside them.
    auto const device_need = add(
      add(k_device_floor, largest_chunk),
      add(times(listed, sizeof(std::int64_t)), times(largest_target, 3 * sizeof(std::int64_t))));
    if (device_need == std::numeric_limits<std::uint64_t>::max() ||
        device_need > limits.device_work_bytes)
      fail(reason::lake_position_budget, "the sidecars of the build are over the device bound");
    storage->reader.scratch(scratch);

    // The host bytes the positions may take are reserved before the first decode; what a file
    // retains is charged when it is known.
    auto* const provider = options.provider ? options.provider.get() : environment.provider;
    if (!provider || !environment.host_space)
      fail(reason::lake_internal, "the host has no reservation provider");
    auto const host_space = *environment.host_space;
    auto const quantum = std::max<std::uint64_t>(1, provider->allocation_granularity(host_space));
    std::uint64_t by_target = 0;
    for (auto const& wanted : targets)
      by_target = add(by_target,
                      round_up(std::min(limits.retained_bytes_per_target,
                                        times(wanted.listed_rows, sizeof(std::int64_t))),
                               quantum));
    auto const padding = times(targets.size(), quantum);
    auto const reserve = std::min({by_target,
                                   add(times(applicable_rows, sizeof(std::int64_t)), padding),
                                   add(round_up(limits.retained_bytes_total, quantum), padding)});
    auto& ledger       = storage->retained.emplace(*provider);
    scan_manager::scan_envelope envelope;
    envelope.qualified = true;
    envelope.retained.push_back(reserve);
    // One unit at a time is charged: the files take their positions in turn.
    envelope.units.emplace_back();
    auto const decision = ledger.admit(std::span(&envelope, 1), host_space, 1);
    if (!decision.deferred)
      fail(reason::lake_reservation_denied, "the host did not reserve what the positions take");
    seen.set(&preparation_observer::live_host_bytes, ledger.granted_capacity());

    if (!environment.device_space) fail(reason::lake_internal, "the engine has no device space");
    std::optional<rmm::device_buffer> matches;
    if (!sidecars.empty()) {
      for (auto const& scan : scans)
        if (!scan.value->delete_files().empty()) storage->key_owners.push_back(scan.value);
      device.emplace(*environment.device_space, device_need, seen, storage);
      matches.emplace(listed * sizeof(std::int64_t), device->stream(), device->mr());
    }

    std::uint64_t chunk = 0;
    for (auto& file : sidecars) {
      while (file.footer->remaining) {
        check_stop(options.stop);
        seen.count(&preparation_observer::decode_starts);
        if (options.fail_read_at && *options.fail_read_at == chunk)
          fail(reason::lake_io, "a read of a sidecar failed");
        auto const stream = device->stream();
        auto const mr     = device->mr();
        select_positions(
          position_reader::decode(
            *file.source, file.footer->next(), storage->reader, options.stop, stream, mr),
          file.listed_by,
          targets,
          static_cast<std::int64_t*>(matches->data()),
          stream,
          mr);
        device->measure();
        seen.count(&preparation_observer::chunks_decoded);
        if (seen.seen && seen.seen->after_chunk) seen.seen->after_chunk(chunk);
        ++chunk;
      }
      file.footer = nullptr;
      file.source.reset();
    }
    check_stop(options.stop);

    // Each file's positions: sorted, once each, in host memory the ledger charged.
    std::uint64_t retained_positions = 0, retained_bytes = 0, charged = 0;
    std::map<std::pair<std::int64_t, std::string>, std::shared_ptr<iceberg_delete_set const>>
      of_target;
    for (std::size_t index = 0; index < targets.size(); ++index) {
      check_stop(options.stop);
      auto& wanted = targets[index];
      std::unique_ptr<cudf::column> positions;
      if (wanted.matched) {
        auto const stream = device->stream();
        auto const mr     = device->mr();
        if (wanted.matched >
            static_cast<std::uint64_t>(std::numeric_limits<cudf::size_type>::max()))
          fail(reason::lake_reservation_denied, "a file has more positions than it may retain");
        cudf::column_view const all{cudf::data_type{cudf::type_id::INT64},
                                    static_cast<cudf::size_type>(wanted.matched),
                                    static_cast<std::int64_t*>(matches->data()) + wanted.offset,
                                    nullptr,
                                    0};
        auto ordered =
          cudf::sort(cudf::table_view{{all}}, {cudf::order::ASCENDING}, {}, stream, mr);
        auto once = cudf::unique(ordered->view(),
                                 {0},
                                 cudf::duplicate_keep_option::KEEP_FIRST,
                                 cudf::null_equality::EQUAL,
                                 stream,
                                 mr);
        ordered.reset();
        positions = std::move(once->release().front());
        device->measure();
      }
      auto const count = positions ? static_cast<std::uint64_t>(positions->size()) : 0;
      auto const bytes = count * sizeof(std::int64_t);
      // The charge of what the file retains: refused where it passes a bound of retention.
      if (count > limits.retained_positions_per_target || bytes > limits.retained_bytes_per_target)
        fail(reason::lake_reservation_denied, "a file has more positions than it may retain");
      retained_positions = add(retained_positions, count);
      retained_bytes     = add(retained_bytes, bytes);
      if (retained_positions > limits.retained_positions_total ||
          retained_bytes > limits.retained_bytes_total)
        fail(reason::lake_reservation_denied, "the build has more positions than it may retain");
      auto& backing = storage->downloading;
      if (count > 0) {
        auto permit = ledger.try_acquire_unit(scan_manager::unit_key{0, index}, bytes, 0);
        if (!permit) fail(reason::lake_internal, "the host ledger gave no permit");
        backing = ledger.allocator(permit).allocate_retained_blocks(bytes);
        copy_to_host(positions->view(),
                     block_span<std::int64_t>(backing.blocks(), backing.block_size(), count),
                     device->stream());
        charged = add(charged, bytes);
        seen.raise(&preparation_observer::peak_host_bytes, charged);
      }
      positions.reset();
      of_target.emplace(std::pair{wanted.scan_id, wanted.read_path},
                        std::make_shared<iceberg_delete_set const>(
                          wanted.read_path, std::move(backing), count, wanted.listed_files));
    }
    matches.reset();

    // One set for every file of every scan: a file that lists nothing has an empty one.
    for (auto const& scan : scans) {
      auto sets = std::make_shared<iceberg_delete_sets>();
      for (auto const& file : scan.value->files()) {
        auto path        = read_path_of(*routes, file.location);
        auto const found = of_target.find({scan.scan_id, path});
        auto set         = found != of_target.end() ? found->second
                                                    : std::make_shared<iceberg_delete_set const>(
                                                path, scan_manager::charged_blocks{}, 0, 0);
        sets->emplace(std::move(path), std::move(set));
      }
      prepared.emplace(scan.scan_id, std::move(sets));
    }
    of_target.clear();
    ledger.close();
    // The last point at which a stop ends the attempt. The checked drain can still fail.
    check_stop(options.stop);
    wait_for_uses();
    if (device) device->finish();
    release();
    visibility.install(std::move(prepared));
    prepared.clear();
    seen.count(&preparation_observer::installs);
    // A build that retains nothing gives its host reservation back now; otherwise the sets
    // keep it until the last of them is gone.
    if (charged == 0) seen.set(&preparation_observer::live_host_bytes, 0);
  } catch (...) {
    // Keep host backing alive across the device join even when finishing failed.
    wait_for_uses();
    release();
    prepared.clear();
    if (released) seen.set(&preparation_observer::live_host_bytes, 0);
    try {
      throw;
    } catch (lake_scan_error const&) {
      throw;
    } catch (rmm::out_of_memory const&) {
      fail(reason::lake_reservation_denied, "the device work passed its reservation");
    } catch (scan_manager::preparation_resource_error const&) {
      fail(reason::lake_reservation_denied, "the host denied a position preparation allocation");
    } catch (std::bad_alloc const&) {
      fail(reason::lake_allocation, "the preparation could not allocate");
    } catch (cucascade::io::object_changed_error const&) {
      fail(reason::lake_object_changed, "a sidecar changed while it was read");
    } catch (cucascade::io::credential_error const&) {
      fail(reason::lake_credentials, "the store refused the credentials of a sidecar");
    } catch (std::system_error const&) {
      fail(reason::lake_io, "a read of a sidecar failed");
    } catch (std::invalid_argument const&) {
      // The ledger refuses a charge beyond what was admitted this way.
      fail(reason::lake_reservation_denied, "the host denied a charge of the positions");
    } catch (std::exception const&) {
      fail(reason::lake_internal, "the preparation failed");
    }
  }
}

}  // namespace sirius::op::scan::lake
