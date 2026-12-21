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

#include "dynamic_filter_accumulation_test_utils.hpp"
#include "memory/peer_islands.hpp"
#include "op/dynamic_filter/detail/union_plan.hpp"
#include "op/dynamic_filter/dynamic_filter_replica_reservation.hpp"
#include "sirius/exception.hpp"
#include "utils/child_process_environment.hpp"
#include "utils/cuda_status_fault.hpp"
#include "utils/stream_gate.hpp"

#include <cuda/memory_resource>

#include <cucascade/error.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace {
namespace acc = sirius::test::accumulation;
using fault   = sirius::test::scoped_cuda_status_fault;

bool has_two_gpus()
{
  int count = 0;
  REQUIRE(cudaGetDeviceCount(&count) == cudaSuccess);
  if (count < 2) {
    WARN("accumulation publication test needs 2 GPUs, " << count << " visible; skipping");
    return false;
  }
  return true;
}

struct failure_point {
  fault::operation operation;
  std::size_t skip;
  bool staged;  // Every GPU in an island of its own: the publication crosses the host
};

/// The islands a failure point publishes with among `devices` GPUs.
std::span<std::uint8_t const> islands_of(failure_point const& point, std::size_t devices)
{
  return point.staged ? std::span{acc::separate_gpus}.first(devices)
                      : std::span<std::uint8_t const>{};
}
}  // namespace

TEST_CASE("accumulated publication faults drain all registered streams and retain the CUDA cause",
          "[dynamic_filter][accumulation_fault][multi_gpu][cuda_status_fault]")
{
  if (!has_two_gpus()) { return; }
  auto const point = GENERATE(failure_point{fault::copy_peer, 1, false},
                              failure_point{fault::copy_peer, 4, false},
                              failure_point{fault::copy_peer, 6, false},
                              failure_point{fault::copy_peer, 11, false},
                              failure_point{fault::record_event, 4, false},
                              failure_point{fault::synchronize_stream_unjoined, 0, false},
                              failure_point{fault::enqueue_copy_batch, 1, true},
                              failure_point{fault::enqueue_copy_batch, 3, true},
                              failure_point{fault::enqueue_copy_batch, 12, true},
                              failure_point{fault::enqueue_copy_batch, 23, true},
                              failure_point{fault::wait_event, 2, true},
                              failure_point{fault::synchronize_stream_unjoined, 0, true});
  CAPTURE(point.operation, point.skip, point.staged);
  acc::fixture fixture({.devices = 2});
  if (!point.staged && !acc::has_pool_access(fixture.spaces)) { return; }
  auto const geometry = acc::bloom_geometry(2'097'153);
  auto builder        = acc::make_builder(fixture, geometry, 2, islands_of(point, 2));
  auto first          = fixture.make_batch(0, 0, 100);
  auto second         = fixture.make_batch(1, 1000, 100);
  acc::add_to_builder(builder, fixture, first);
  acc::add_to_builder(builder, fixture, second);
  auto const before = fixture.allocated_bytes();
  auto* host        = fixture.spaces[0]
                 .get_host_staging_space()
                 .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  auto const host_before = host->get_total_allocated_bytes();
  auto const start       = std::chrono::steady_clock::now();
  {
    fault injection{
      point.operation, cudaErrorInvalidValue, point.skip, nullptr, std::chrono::milliseconds{80}};
    try {
      (void)builder.finish(rmm::cuda_device_id{0},
                           fixture.publication_stream(0),
                           fixture.gpu(0).get_default_allocator());
      FAIL("the publication CUDA failure must escape");
    } catch (sirius::op::detail::accumulation_cuda_error const& error) {
      REQUIRE(error.code() == cudaErrorInvalidValue);
      REQUIRE_FALSE(error.transient_launch_failure());
    }
    REQUIRE(injection.consumed());
    REQUIRE(injection.observed_stream_count() > 0);
    REQUIRE_FALSE(injection.invalid_join());
    REQUIRE(injection.all_submitted_streams_joined());
  }
  REQUIRE(std::chrono::steady_clock::now() - start >= std::chrono::milliseconds{70});
  REQUIRE(host->get_total_allocated_bytes() == host_before);
  REQUIRE(fixture.allocated_bytes() == before);
  for (int device = 0; device < 2; ++device) {
    auto const partial = builder.inspect_partial(0, rmm::cuda_device_id{device});
    REQUIRE(partial);
    REQUIRE(partial->stream_idle);
  }
}

TEST_CASE("accumulation preparation event failure preserves partials and retires scratch",
          "[dynamic_filter][accumulation_fault][multi_gpu][cuda_status_fault]")
{
  if (!has_two_gpus()) { return; }
  auto const skip = GENERATE(std::size_t{0}, std::size_t{10});
  acc::fixture fixture({.devices = 2});
  if (!acc::has_pool_access(fixture.spaces)) { return; }
  auto builder    = acc::make_builder(fixture, acc::bloom_geometry(8000));
  auto root_batch = fixture.make_batch(0, 1000, 100);
  auto batch      = fixture.make_batch(1, 0, 100);
  acc::add_to_builder(builder, fixture, root_batch);
  acc::add_to_builder(builder, fixture, batch);
  auto const before   = fixture.allocated_bytes();
  auto const expected = acc::partial_union(builder, 2, 2);
  {
    // Eleven events are created after scratch is acquired on both GPUs; ten prior ones place the
    // late failure at the last.
    fault injection{fault::create_event, cudaErrorInvalidValue, skip};
    REQUIRE_THROWS_AS(builder.finish(rmm::cuda_device_id{0},
                                     fixture.publication_stream(0),
                                     fixture.gpu(0).get_default_allocator()),
                      cucascade::cuda_error);
    REQUIRE(injection.consumed());
    REQUIRE(injection.observed_stream_count() == 0);
    REQUIRE_FALSE(injection.invalid_join());
    REQUIRE(injection.all_submitted_streams_joined());
  }
  REQUIRE(fixture.allocated_bytes() == before);
  REQUIRE(acc::partial_union(builder, 2, 2) == expected);
}

TEST_CASE(
  "delayed accumulation ingress merge and egress preserve every bitmap byte across halves and keys",
  "[dynamic_filter][accumulation_fault][multi_gpu][cuda_status_fault]")
{
  if (!has_two_gpus()) { return; }
  auto const point = GENERATE(failure_point{fault::copy_peer, 0, false},
                              failure_point{fault::copy_peer, 1, false},
                              failure_point{fault::copy_peer, 4, false},
                              failure_point{fault::copy_peer, 6, false},
                              failure_point{fault::record_event, 2, false},
                              failure_point{fault::enqueue_copy_batch, 1, true},
                              failure_point{fault::enqueue_copy_batch, 3, true});
  CAPTURE(point.operation, point.skip, point.staged);
  acc::fixture fixture({.devices = 2});
  if (!point.staged && !acc::has_pool_access(fixture.spaces)) { return; }
  auto builder =
    acc::make_builder(fixture, acc::bloom_geometry(2'097'153), 2, islands_of(point, 2));
  auto first  = fixture.make_batch(0, 0, 100);
  auto second = fixture.make_batch(1, 1000, 100);
  acc::add_to_builder(builder, fixture, first);
  acc::add_to_builder(builder, fixture, second);
  auto const expected = acc::partial_union(builder, 2, 2);
  std::optional<sirius::op::detail::accumulated_bloom_builder::publication> published;
  {
    fault injection{
      point.operation, cudaSuccess, point.skip, nullptr, std::chrono::milliseconds{80}};
    published = builder.finish(rmm::cuda_device_id{0},
                               fixture.publication_stream(0),
                               fixture.gpu(0).get_default_allocator());
    REQUIRE(injection.consumed());
    REQUIRE_FALSE(injection.invalid_join());
  }
  REQUIRE(published);
  REQUIRE(published->crossed_host == point.staged);
  REQUIRE_FALSE(published->degraded);
  acc::require_exact_union(published->filters, expected, 2);
}

TEST_CASE("a held upload does not stop the other islands' uploads or the next downloads",
          "[dynamic_filter][accumulation_fault][multi_gpu][cuda_status_fault]")
{
  if (auto const visible = acc::visible_gpus(); visible < 3) {
    WARN("upload overlap test needs 3 GPUs, " << visible << " visible; skipping");
    return;
  }
  acc::fixture fixture({.devices = 3});
  // Three chunks per key: later chunks reuse the window slots of the held upload's chunk.
  auto const geometry = acc::bloom_geometry(2'097'153);
  REQUIRE(geometry.chunks_per_key() == 3);
  auto builder = acc::make_builder(fixture, geometry, 2, std::span{acc::separate_gpus}.first(3));
  std::vector<acc::batch_ptr> batches;
  for (int device = 0; device < 3; ++device) {
    batches.push_back(fixture.make_batch(device, std::int64_t{1000} * device, 100));
    acc::add_to_builder(builder, fixture, batches.back());
  }
  auto const expected = acc::partial_union(builder, 2, 3);
  auto* host          = fixture.spaces[0]
                 .get_host_staging_space()
                 .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  REQUIRE(host);
  auto const host_before = host->get_total_allocated_bytes();
  auto const baseline    = fixture.allocated_bytes();
  std::optional<sirius::op::detail::accumulated_bloom_builder::publication> published;
  {
    // For chunk 0, three inputs download first (batches 0..2), then each island uploads its two
    // remote slots (batches 3..8). Delaying batch 3 holds island 0's first upload of chunk 0.
    fault injection{
      fault::enqueue_copy_batch, cudaSuccess, 3, nullptr, std::chrono::milliseconds{200}};
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
    published = builder.finish(rmm::cuda_device_id{0},
                               fixture.publication_stream(0),
                               fixture.gpu(0).get_default_allocator());
    REQUIRE(injection.consumed());
    REQUIRE_FALSE(injection.invalid_join());
    auto const delayed  = injection.delayed_stream();
    auto const activity = injection.copy_batch_activity();
    REQUIRE(delayed != nullptr);
    std::size_t download_streams               = 0;
    std::size_t unblocked_download_streams     = 0;
    std::size_t unblocked_other_upload_streams = 0;
    for (auto const& entry : activity) {
      if (entry.before_match > 0) {
        // Batches 0..2 are the three islands' chunk-0 downloads, on dedicated download streams.
        REQUIRE(entry.stream != delayed);
        REQUIRE(entry.before_match == 1);
        ++download_streams;
        if (entry.during_delay_unblocked > 0) { ++unblocked_download_streams; }
      } else if (entry.stream != delayed && entry.during_delay_unblocked > 0) {
        ++unblocked_other_upload_streams;
      }
    }
    REQUIRE(download_streams == 3);
    // While island 0's upload is held, all three islands submit next-chunk downloads without
    // waiting on it and both other islands submit their uploads.
    REQUIRE(unblocked_download_streams == 3);
    REQUIRE(unblocked_other_upload_streams == 2);
  }
  REQUIRE(published);
  REQUIRE(published->crossed_host);
  REQUIRE_FALSE(published->degraded);
  acc::require_exact_union(published->filters, expected, 3);
  REQUIRE(host->get_total_allocated_bytes() == host_before);
  REQUIRE(fixture.allocated_bytes() == baseline);
}

TEST_CASE(
  "a HOST pool with room for one chunk in flight publishes; with less it refuses and "
  "changes no partial",
  "[dynamic_filter][multi_partition][accumulation_fault][multi_gpu][cuda_status_fault]")
{
  if (!has_two_gpus()) { return; }
  bool const one_chunk_fits = GENERATE(true, false);
  CAPTURE(one_chunk_fits);
  acc::fixture fixture({.devices = 2});
  auto const geometry = acc::bloom_geometry(8000);
  auto builder = acc::make_builder(fixture, geometry, 2, std::span{acc::separate_gpus}.first(2));
  auto batch   = fixture.make_batch(1, 0, 100);
  acc::add_to_builder(builder, fixture, batch);
  auto const expected = acc::partial_union(builder, 2, 2);
  std::array<std::array<std::vector<std::byte>, 2>, 2> before;
  for (std::size_t key = 0; key < 2; ++key) {
    for (int device = 0; device < 2; ++device) {
      before[key][device] = builder.inspect_partial(key, rmm::cuda_device_id{device})->bytes;
    }
  }
  auto* host = fixture.spaces[0]
                 .get_host_staging_space()
                 .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  auto const block = host->get_block_size();
  // One contributing GPU is passed through: one slot per chunk in flight, two chunks in all.
  auto const slot = ((geometry.chunk_bytes + block - 1) / block) * block;
  auto blocker    = host->reserve_upto(host->get_available_memory());
  REQUIRE(blocker);
  auto const keep        = one_chunk_fits ? slot : slot - block;
  auto remaining         = host->allocate_multiple_blocks(host->get_available_memory() - keep);
  auto const baseline    = fixture.allocated_bytes();
  auto const host_before = host->get_total_allocated_bytes();
  std::optional<sirius::op::detail::accumulated_bloom_builder::publication> result;
  {
    fault injection{fault::enqueue_copy_batch, cudaErrorInvalidValue, 1000};
    result = builder.finish(rmm::cuda_device_id{0},
                            fixture.publication_stream(0),
                            fixture.gpu(0).get_default_allocator());
    REQUIRE_FALSE(injection.consumed());
    REQUIRE_FALSE(injection.invalid_join());
    if (!one_chunk_fits) { REQUIRE(injection.observed_stream_count() == 0); }
  }
  REQUIRE(host->get_total_allocated_bytes() == host_before);
  REQUIRE(fixture.allocated_bytes() == baseline);
  REQUIRE(cudaStreamQuery(fixture.publication_stream(0).get()) == cudaSuccess);
  if (one_chunk_fits) {
    REQUIRE(result);
    // Room for one of the two chunks in flight.
    REQUIRE(result->degraded);
    REQUIRE(result->crossed_host);
    acc::require_exact_union(result->filters, expected, 2);
    return;
  }
  REQUIRE_FALSE(result);
  for (std::size_t key = 0; key < 2; ++key) {
    for (int device = 0; device < 2; ++device) {
      auto const partial = builder.inspect_partial(key, rmm::cuda_device_id{device});
      REQUIRE(partial);
      REQUIRE(partial->stream_idle);
      REQUIRE(partial->bytes == before[key][device]);
    }
  }
}

namespace {
enum class skip_origin : std::uint8_t { ABSOLUTE, STAGE3_PEER_COPY };

/// A failure of one transfer stage on a machine whose GPUs form several islands.
struct island_failure {
  fault::operation operation;
  std::size_t skip;
  bool refuse_root_scratch;
  char const* stage;
  skip_origin origin = skip_origin::ABSOLUTE;
};

struct peer_copy_counts {
  std::size_t stage1 = 0;
  std::size_t stage3 = 0;
};

/// Counts Stage 1 and Stage 3 peer copies when every GPU in @p islands contributes @p total_chunks
/// chunks across at least two islands.
[[nodiscard]] peer_copy_counts count_peer_copies(std::span<std::uint8_t const> islands,
                                                 std::size_t total_chunks)
{
  auto const contributed = std::make_unique<bool[]>(islands.size());
  std::fill_n(contributed.get(), islands.size(), true);
  auto const plan =
    sirius::op::detail::union_plan::make(islands, {contributed.get(), islands.size()}, 0);
  peer_copy_counts counts;
  for (auto const& island : plan.islands) {
    if (island.members.size() < 2) { continue; }
    for (std::size_t chunk = 0; chunk < total_chunks; ++chunk) {
      counts.stage1 += island.sources_for(island.owner(chunk)).size();
    }
    counts.stage3 += total_chunks * (island.members.size() - 1);
  }
  return counts;
}
}  // namespace

TEST_CASE("a fault in any stage of a publication over several islands is joined and cleaned up",
          "[dynamic_filter][accumulation_fault][multi_gpu][cuda_status_fault]")
{
  auto const devices = acc::visible_gpus();
  if (devices < 3) {
    WARN("island fault test needs 3 GPUs, " << devices << " visible; skipping");
    return;
  }
  auto const point = GENERATE(
    island_failure{fault::copy_peer, 0, false, "stage-1 ingress"},
    island_failure{fault::copy_peer, 1, false, "second stage-1 ingress"},
    island_failure{fault::copy_peer, 3, false, "stage-3 fan-out", skip_origin::STAGE3_PEER_COPY},
    island_failure{fault::wait_event, 0, false, "source ready"},
    island_failure{fault::wait_event, 7, false, "stage-1 merge"},
    island_failure{fault::wait_event, 25, false, "later chunk"},
    island_failure{fault::record_event, 0, false, "source ready"},
    island_failure{fault::record_event, 9, false, "settled"},
    island_failure{fault::record_event, 20, false, "later chunk"},
    island_failure{fault::enqueue_copy_batch, 0, false, "download"},
    island_failure{fault::enqueue_copy_batch, 4, false, "upload"},
    island_failure{fault::enqueue_copy_batch, 9, false, "later chunk"},
    island_failure{fault::synchronize_event, 0, true, "degraded host OR, first chunk"},
    island_failure{fault::synchronize_event, 5, true, "degraded host OR, later chunk"},
    island_failure{fault::synchronize_stream_unjoined, 0, false, "final wait"});
  CAPTURE(devices, point.operation, point.skip, point.refuse_root_scratch, point.stage);
  acc::fixture fixture({.devices = static_cast<std::size_t>(std::min(devices, 4))});
  auto const count = fixture.spaces.size();
  std::vector<cucascade::memory::memory_space const*> gpu_spaces;
  gpu_spaces.reserve(count);
  for (auto const& space : fixture.spaces) {
    gpu_spaces.push_back(&space.get_gpu_space());
  }
  auto const real = sirius::memory::peer_islands(gpu_spaces);
  std::vector<std::uint8_t> islands;
  if (count == 4 && real[0] == real[1] && real[2] == real[3]) {
    islands = {0, 0, 1, 1};
  } else if (count >= 3 && real[0] == real[1]) {
    islands.assign(count, 1);
    islands[0] = 0;
    islands[1] = 0;
    for (std::size_t idx = 2; idx < count; ++idx) {
      islands[idx] = static_cast<std::uint8_t>(idx - 1);
    }
  } else {
    WARN("GPUs 0 and 1 lack mutual pool access for multi-island peer+host fault test; skipping");
    return;
  }
  constexpr std::size_t keys = 2;
  auto const geometry        = acc::bloom_geometry(2'097'153, keys);
  auto builder               = acc::make_builder(fixture, geometry, keys, islands);
  std::vector<acc::batch_ptr> batches;
  for (std::size_t device = 0; device < count; ++device) {
    batches.push_back(
      fixture.make_batch(static_cast<int>(device), static_cast<std::int64_t>(1000 * device), 100));
    acc::add_to_builder(builder, fixture, batches.back());
  }
  auto const before = fixture.allocated_bytes();
  auto* host        = fixture.spaces[0]
                 .get_host_staging_space()
                 .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  auto const host_before = host->get_total_allocated_bytes();
  auto const stream      = fixture.publication_stream(0);
  std::optional<acc::task_reservation> refusing_task;
  if (point.refuse_root_scratch) {
    refusing_task.emplace(fixture.gpu(0), 256, stream, acc::task_reservation::beyond::REFUSED);
  }
  auto skip = point.skip;
  if (point.origin == skip_origin::STAGE3_PEER_COPY) {
    auto const peer_counts = count_peer_copies(islands, keys * geometry.chunks_per_key());
    REQUIRE(peer_counts.stage3 > 0);
    skip = peer_counts.stage1 + std::min(point.skip, peer_counts.stage3 - 1);
  }
  CAPTURE(skip);
  {
    fault injection{point.operation, cudaErrorInvalidValue, skip};
    try {
      (void)builder.finish(rmm::cuda_device_id{0},
                           stream,
                           refusing_task ? ::cuda::mr::device_resource_ref{fixture.allocator(0)}
                                         : fixture.gpu(0).get_default_allocator());
      FAIL("the publication CUDA failure must escape");
    } catch (sirius::op::detail::accumulation_cuda_error const& error) {
      REQUIRE(error.code() == cudaErrorInvalidValue);
    }
    REQUIRE(injection.consumed());
    REQUIRE_FALSE(injection.invalid_join());
    REQUIRE(injection.all_submitted_streams_joined());
  }
  refusing_task.reset();
  REQUIRE(host->get_total_allocated_bytes() == host_before);
  REQUIRE(fixture.allocated_bytes() == before);
  for (std::size_t device = 0; device < count; ++device) {
    auto const partial = builder.inspect_partial(0, rmm::cuda_device_id{static_cast<int>(device)});
    REQUIRE(partial);
    REQUIRE(partial->stream_idle);
  }
}

TEST_CASE("a publication that moves nothing submits no copy and allocates nothing",
          "[dynamic_filter][accumulation_fault][multi_gpu][cuda_status_fault]")
{
  auto const devices = GENERATE(std::size_t{1}, std::size_t{2});
  if (static_cast<std::size_t>(acc::visible_gpus()) < devices) { return; }
  // Any copy of the armed kind would consume the fault and fail the publication.
  auto const copy        = GENERATE(fault::copy_peer, fault::enqueue_copy_batch);
  bool const contributes = devices == 1;
  CAPTURE(devices, contributes, copy);
  acc::fixture fixture({.devices = devices});
  auto builder = acc::make_builder(fixture, acc::bloom_geometry(8000));
  acc::batch_ptr batch;
  if (contributes) {
    batch = fixture.make_batch(0, 0, 100);
    acc::add_to_builder(builder, fixture, batch);
  }
  auto const expected = acc::partial_union(builder, 2, devices);
  auto const before   = fixture.allocated_bytes();
  auto* host          = fixture.spaces[0]
                 .get_host_staging_space()
                 .get_memory_resource_of<cucascade::memory::Tier::HOST>();
  REQUIRE(host);
  auto const host_before = host->get_total_allocated_bytes();
  std::optional<sirius::op::detail::accumulated_bloom_builder::publication> published;
  {
    fault injection{copy, cudaErrorInvalidValue};
    published = builder.finish(rmm::cuda_device_id{0},
                               fixture.publication_stream(0),
                               fixture.gpu(0).get_default_allocator());
    REQUIRE_FALSE(injection.consumed());
  }
  REQUIRE(published);
  REQUIRE_FALSE(published->crossed_host);
  REQUIRE_FALSE(published->degraded);
  REQUIRE(host->get_total_allocated_bytes() == host_before);
  REQUIRE(fixture.allocated_bytes() == before);
  acc::require_exact_union(published->filters, expected, devices);
}

namespace {
constexpr char const* k_accum_unjoined_child_env = "SIRIUS_ACCUM_UNJOINED_CHILD";

std::string_view accum_unjoined_child_mode()
{
  auto const* value = std::getenv(k_accum_unjoined_child_env);
  return value != nullptr ? std::string_view{value} : std::string_view{};
}

struct isolated_accum_child_result {
  bool timed_out = false;
  int exit_code  = -1;
  int signal     = -1;
  std::string output;
};

isolated_accum_child_result run_isolated_accum_child(std::string const& test_name,
                                                     std::string const& mode)
{
  namespace fs = std::filesystem;
  static std::atomic<unsigned> next_id{0};
  auto const output_path =
    fs::temp_directory_path() / ("sirius_accum_unjoined_child_" + std::to_string(::getpid()) + "_" +
                                 std::to_string(next_id.fetch_add(1)) + ".log");
  auto const fd = ::open(output_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
  REQUIRE(fd >= 0);

  std::vector<std::string> arguments{"sirius_cuda_fault_test", test_name, "--reporter", "compact"};
  std::vector<char*> argv;
  argv.reserve(arguments.size() + 1);
  for (auto& argument : arguments) {
    argv.push_back(argument.data());
  }
  argv.push_back(nullptr);

  sirius::test::child_process_environment environment({{k_accum_unjoined_child_env, mode}});

  posix_spawn_file_actions_t actions;
  REQUIRE(::posix_spawn_file_actions_init(&actions) == 0);
  REQUIRE(::posix_spawn_file_actions_adddup2(&actions, fd, STDOUT_FILENO) == 0);
  REQUIRE(::posix_spawn_file_actions_adddup2(&actions, fd, STDERR_FILENO) == 0);
  REQUIRE(::posix_spawn_file_actions_addclose(&actions, fd) == 0);

  pid_t pid{};
  auto const spawn_result =
    ::posix_spawn(&pid, "/proc/self/exe", &actions, nullptr, argv.data(), environment.data());
  (void)::posix_spawn_file_actions_destroy(&actions);
  (void)::close(fd);
  REQUIRE(spawn_result == 0);

  int status      = 0;
  bool timed_out  = true;
  bool wait_error = false;
  auto const stop = std::chrono::steady_clock::now() + std::chrono::seconds{60};
  while (std::chrono::steady_clock::now() < stop) {
    auto const waited = ::waitpid(pid, &status, WNOHANG);
    if (waited == pid) {
      timed_out = false;
      break;
    }
    if (waited < 0 && errno != EINTR) {
      timed_out  = false;
      wait_error = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{25});
  }
  if (timed_out) {
    (void)::kill(pid, SIGKILL);
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
  }

  std::ifstream input(output_path);
  std::ostringstream output;
  output << input.rdbuf();
  std::error_code remove_error;
  fs::remove(output_path, remove_error);
  return {timed_out,
          !timed_out && !wait_error && WIFEXITED(status) ? WEXITSTATUS(status) : -1,
          !timed_out && !wait_error && WIFSIGNALED(status) ? WTERMSIG(status) : -1,
          output.str()};
}

void run_builder_quarantine_child()
{
  std::optional<sirius::test::stream_gate> gate;
  bool ok           = true;
  auto const expect = [&](bool condition, char const* what) {
    if (!condition) {
      std::cerr << "FAIL: " << what << '\n';
      ok = false;
    }
  };
  try {
    acc::fixture fixture({.devices = 2});
    auto const separate = std::span{acc::separate_gpus}.first(2);
    auto const geometry = acc::bloom_geometry(8000);
    auto const first    = fixture.make_batch(0, 0, 100);
    auto const second   = fixture.make_batch(1, 1000, 100);

    // Warm up CUDA kernels before enqueuing transfers behind a stream_gate.
    {
      auto warmup = acc::make_builder(fixture, geometry, 2, separate);
      acc::add_to_builder(warmup, fixture, first);
      acc::add_to_builder(warmup, fixture, second);
      auto const warmed = warmup.finish(rmm::cuda_device_id{0},
                                        fixture.publication_stream(0),
                                        fixture.gpu(0).get_default_allocator());
      expect(warmed.has_value(), "warmup builder finish succeeded");
    }

    auto* const host = fixture.spaces[0]
                         .get_host_staging_space()
                         .get_memory_resource_of<cucascade::memory::Tier::HOST>();
    expect(host != nullptr, "host staging resource present");
    auto const baseline    = fixture.allocated_bytes();
    auto const host_before = host->get_total_allocated_bytes();

    auto control = std::make_optional(acc::make_builder(fixture, geometry, 2, separate));
    acc::add_to_builder(*control, fixture, first);
    acc::add_to_builder(*control, fixture, second);
    auto const after_control = fixture.allocated_bytes();

    auto victim = std::make_optional(acc::make_builder(fixture, geometry, 2, separate));
    acc::add_to_builder(*victim, fixture, first);
    acc::add_to_builder(*victim, fixture, second);
    auto const before_finish = fixture.allocated_bytes();

    for (std::size_t dev = 0; dev < 2; ++dev) {
      expect(after_control[dev] - baseline[dev] == geometry.arrays_bytes,
             "control builder partial charge matches geometry.arrays_bytes");
      expect(before_finish[dev] - after_control[dev] == geometry.arrays_bytes,
             "victim builder partial charge matches geometry.arrays_bytes");
    }

    cudaStream_t blocked_download = nullptr;
    int blocked_device            = -1;
    bool second_enqueue_failed    = false;
    bool cleanup_fault_fired      = false;
    bool observed_busy_at_cleanup = false;
    bool threw_unjoined           = false;
    bool nested_cuda_error        = false;
    std::string unexpected_error;

    {
      std::optional<fault> injection;
      injection.emplace(
        fault::enqueue_copy_batch, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
          blocked_download = injection->matched_stream();
          (void)cudaGetDevice(&blocked_device);
          try {
            gate.emplace(::cuda::stream_ref{blocked_download});
          } catch (...) {
          }
          injection->rearm(fault::enqueue_copy_batch,
                           cudaErrorInvalidValue,
                           0,
                           nullptr,
                           std::chrono::milliseconds{},
                           [&] {
                             second_enqueue_failed = true;
                             injection->rearm(fault::synchronize_stream_unjoined,
                                              cudaErrorInvalidValue,
                                              0,
                                              blocked_download,
                                              std::chrono::milliseconds{},
                                              [&] {
                                                cleanup_fault_fired = true;
                                                observed_busy_at_cleanup =
                                                  cudaStreamQuery(blocked_download) ==
                                                  cudaErrorNotReady;
                                                (void)cudaGetLastError();
                                              });
                           });
        });

      try {
        (void)victim->finish(rmm::cuda_device_id{0},
                             fixture.publication_stream(0),
                             fixture.gpu(0).get_default_allocator());
      } catch (sirius::unjoined_gpu_work const& error) {
        threw_unjoined = true;
        try {
          std::rethrow_if_nested(error);
        } catch (sirius::op::detail::accumulation_cuda_error const& nested) {
          nested_cuda_error = nested.code() == cudaErrorInvalidValue;
        } catch (...) {
        }
      } catch (std::exception const& other) {
        unexpected_error = other.what();
      }
      expect(injection->consumed(), "cleanup unjoined fault consumed");
    }

    auto const after_throw = fixture.allocated_bytes();
    auto const host_after  = host->get_total_allocated_bytes();

    // Destroy the victim builder BEFORE opening the gate: its partials must remain retained so
    // the pending transfer stream never reads freed memory.
    victim.reset();
    auto const after_victim_destroyed = fixture.allocated_bytes();

    // Destroy the unrelated control builder BEFORE opening the gate: its partials must be freed.
    control.reset();
    auto const after_control_destroyed = fixture.allocated_bytes();

    bool const gate_created    = gate.has_value();
    bool const gate_still_held = gate_created && !gate->passed();
    cudaError_t post_query     = cudaSuccess;
    if (blocked_download != nullptr && blocked_device >= 0) {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{blocked_device}};
      post_query = cudaStreamQuery(blocked_download);
      (void)cudaGetLastError();
    }

    if (gate) { gate->open(); }
    cudaError_t drain_status = cudaErrorInvalidValue;
    if (blocked_download != nullptr && blocked_device >= 0) {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{blocked_device}};
      drain_status = cudaStreamSynchronize(blocked_download);
    }
    bool const gate_healthy = gate_created && !gate->timed_out();

    if (!unexpected_error.empty()) {
      std::cerr << "FAIL: unexpected exception: " << unexpected_error << '\n';
      ok = false;
    }
    expect(gate_created, "stream_gate installed on first download stream");
    expect(second_enqueue_failed, "second enqueue failure fired");
    expect(cleanup_fault_fired, "cleanup synchronize_stream_unjoined fired on blocked stream");
    expect(observed_busy_at_cleanup,
           "cudaStreamQuery observed cudaErrorNotReady during failed cleanup");
    expect(threw_unjoined, "builder finish threw sirius::unjoined_gpu_work");
    expect(nested_cuda_error,
           "unjoined_gpu_work nested original accumulation_cuda_error(cudaErrorInvalidValue)");
    expect(gate_still_held, "blocked download remained pending after builder destruction");
    expect(post_query == cudaErrorNotReady,
           "blocked download stream still reported cudaErrorNotReady after builder destruction");
    expect(after_throw[0] > before_finish[0] && after_throw[1] > before_finish[1],
           "unite retained device scratch on both GPUs");
    expect(host_after > host_before, "unite retained pinned host window bytes");
    expect(after_victim_destroyed == after_throw,
           "destroying victim builder released zero partial bytes while transfer was pending");
    for (std::size_t dev = 0; dev < 2; ++dev) {
      expect(after_victim_destroyed[dev] - after_control_destroyed[dev] == geometry.arrays_bytes,
             "destroying unrelated control builder released its exact partial charge");
      expect(after_control_destroyed[dev] - baseline[dev] ==
               geometry.arrays_bytes + (after_throw[dev] - before_finish[dev]),
             "retained bytes equal exact victim partial charge plus quarantined unite scratch");
    }
    expect(gate_healthy, "stream_gate did not time out");
    expect(drain_status == cudaSuccess, "blocked download drained cleanly after opening gate");
  } catch (std::exception const& error) {
    if (gate) { gate->open(); }
    std::cerr << "FAIL: builder child threw: " << error.what() << '\n';
    ok = false;
  }
  std::fflush(stdout);
  std::fflush(stderr);
  std::_Exit(ok ? 0 : 1);
}

void run_session_quarantine_child()
{
  std::optional<sirius::test::stream_gate> gate;
  bool ok           = true;
  auto const expect = [&](bool condition, char const* what) {
    if (!condition) {
      std::cerr << "FAIL: " << what << '\n';
      ok = false;
    }
  };
  try {
    acc::load_accumulation_kernels(2);
    acc::fixture fixture({.devices = 2});
    bool const peer_island  = acc::has_pool_access(fixture.spaces);
    auto const transfer_op  = peer_island ? fault::copy_peer : fault::enqueue_copy_batch;
    auto const follow_up_op = peer_island ? fault::record_event : fault::enqueue_copy_batch;

    std::vector<acc::batch_ptr> batches{fixture.make_batch(0, 0, 100),
                                        fixture.make_batch(1, 1000, 100)};
    auto const expected_geometry = acc::bloom_geometry(200, 2);
    auto const before_begin      = fixture.allocated_bytes();
    expect(fixture.begin(batches), "session began accumulation");
    auto const after_begin = fixture.allocated_bytes();
    for (std::size_t dev = 0; dev < 2; ++dev) {
      expect(after_begin[dev] - before_begin[dev] == expected_geometry.arrays_bytes,
             "session builder partial charge matches geometry.arrays_bytes");
    }
    for (auto const& batch : batches) {
      fixture.contribute(batch);
    }

    cudaStream_t blocked_stream   = nullptr;
    int blocked_device            = -1;
    bool second_transfer_failed   = false;
    bool cleanup_fault_fired      = false;
    bool observed_busy_at_cleanup = false;
    bool threw_unjoined           = false;
    std::string unexpected_error;

    {
      std::optional<fault> injection;
      injection.emplace(transfer_op, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
        blocked_stream = injection->matched_stream();
        (void)cudaGetDevice(&blocked_device);
        try {
          gate.emplace(::cuda::stream_ref{blocked_stream});
        } catch (...) {
        }
        injection->rearm(
          follow_up_op, cudaErrorInvalidValue, 0, nullptr, std::chrono::milliseconds{}, [&] {
            second_transfer_failed = true;
            injection->rearm(fault::synchronize_stream_unjoined,
                             cudaErrorInvalidValue,
                             0,
                             blocked_stream,
                             std::chrono::milliseconds{},
                             [&] {
                               cleanup_fault_fired = true;
                               observed_busy_at_cleanup =
                                 cudaStreamQuery(blocked_stream) == cudaErrorNotReady;
                               (void)cudaGetLastError();
                             });
          });
      });

      try {
        fixture.publish(0, batches.back()->get_batch_id());
      } catch (sirius::unjoined_gpu_work const&) {
        threw_unjoined = true;
      } catch (std::exception const& other) {
        unexpected_error = other.what();
      }
      expect(injection->consumed(), "session cleanup unjoined fault consumed");
    }

    auto const after_throw = fixture.allocated_bytes();
    // Destroy the session (and its builder) BEFORE opening the gate.
    fixture.session.reset();
    auto const after_session_destroyed = fixture.allocated_bytes();

    auto const snapshot = fixture.channel->snapshot();
    auto const stats    = fixture.stats.snapshot();

    bool const gate_created    = gate.has_value();
    bool const gate_still_held = gate_created && !gate->passed();
    if (gate) { gate->open(); }
    cudaError_t drain_status = cudaErrorInvalidValue;
    if (blocked_stream != nullptr && blocked_device >= 0) {
      rmm::cuda_set_device_raii guard{rmm::cuda_device_id{blocked_device}};
      drain_status = cudaStreamSynchronize(blocked_stream);
    }
    bool const gate_healthy = gate_created && !gate->timed_out();

    if (!unexpected_error.empty()) {
      std::cerr << "FAIL: unexpected exception: " << unexpected_error << '\n';
      ok = false;
    }
    expect(gate_created, "stream_gate installed on first transfer stream");
    expect(second_transfer_failed, "second transfer failure fired");
    expect(cleanup_fault_fired, "cleanup synchronize_stream_unjoined fired on blocked stream");
    expect(observed_busy_at_cleanup,
           "cudaStreamQuery observed cudaErrorNotReady during session failed cleanup");
    expect(threw_unjoined, "session publish threw sirius::unjoined_gpu_work");
    expect(gate_still_held, "blocked transfer remained pending after session destruction");
    expect(after_session_destroyed == after_throw,
           "destroying session released zero partial bytes while transfer was pending");
    for (std::size_t dev = 0; dev < 2; ++dev) {
      expect(after_session_destroyed[dev] >= after_begin[dev],
             "session partial bytes remained charged on each GPU");
    }
    expect(snapshot.terminal(), "channel settled to terminal state");
    expect(snapshot.empty(), "no dynamic filters pushed on failed cleanup");
    expect(stats.filters_pushed == 0, "stats recorded zero filters pushed");
    expect(stats.accumulation_publications_finished == 0,
           "stats recorded zero finished publications");
    expect(stats.accumulation_storage_leaks == 1, "stats recorded one storage leak");
    expect(stats.accumulations_skipped_error == 1, "stats recorded one error outcome");
    expect(stats.publications_failed == 1, "stats recorded one failed publication");
    expect(gate_healthy, "stream_gate did not time out");
    expect(drain_status == cudaSuccess, "blocked stream drained cleanly after opening gate");
  } catch (std::exception const& error) {
    if (gate) { gate->open(); }
    std::cerr << "FAIL: session child threw: " << error.what() << '\n';
    ok = false;
  }
  std::fflush(stdout);
  std::fflush(stderr);
  std::_Exit(ok ? 0 : 1);
}
}  // namespace

TEST_CASE("failed cleanup of a pending publication retains builder partials and records a leak",
          "[dynamic_filter][accumulation_fault][multi_gpu][cuda_status_fault]")
{
  auto const mode = accum_unjoined_child_mode();
  if (!mode.empty()) {
    if (acc::visible_gpus() < 2) {
      std::cerr << "FAIL: isolated child expected at least 2 visible GPUs\n";
      std::fflush(stderr);
      std::_Exit(1);
    }
    if (mode == "builder") { run_builder_quarantine_child(); }
    if (mode == "session") { run_session_quarantine_child(); }
    std::cerr << "FAIL: unknown child mode: " << mode << '\n';
    std::fflush(stderr);
    std::_Exit(1);
  }

  if (!has_two_gpus()) { return; }

  // Controls in the parent process: full release after success and after a joined transfer error.
  {
    acc::fixture fixture({.devices = 2});
    auto const separate = std::span{acc::separate_gpus}.first(2);
    auto const geometry = acc::bloom_geometry(8000);
    auto const first    = fixture.make_batch(0, 0, 100);
    auto const second   = fixture.make_batch(1, 1000, 100);
    auto* const host    = fixture.spaces[0]
                         .get_host_staging_space()
                         .get_memory_resource_of<cucascade::memory::Tier::HOST>();
    REQUIRE(host != nullptr);
    auto const baseline    = fixture.allocated_bytes();
    auto const host_before = host->get_total_allocated_bytes();

    // Success control: warmup + release all partial and published storage.
    {
      auto builder = acc::make_builder(fixture, geometry, 2, separate);
      acc::add_to_builder(builder, fixture, first);
      acc::add_to_builder(builder, fixture, second);
      auto const published = builder.finish(rmm::cuda_device_id{0},
                                            fixture.publication_stream(0),
                                            fixture.gpu(0).get_default_allocator());
      REQUIRE(published);
    }
    REQUIRE(host->get_total_allocated_bytes() == host_before);
    REQUIRE(fixture.allocated_bytes() == baseline);

    // Joined-error control: gate the first download and fail the second enqueue without failing
    // cleanup synchronization. Cleanup joins the gated stream and destroying the builder returns
    // all partial and workspace storage to baseline.
    {
      auto builder = acc::make_builder(fixture, geometry, 2, separate);
      acc::add_to_builder(builder, fixture, first);
      acc::add_to_builder(builder, fixture, second);
      std::optional<sirius::test::stream_gate> gate;
      std::atomic<bool> gate_ready{false};
      std::atomic<bool> second_enqueue_failed{false};
      std::atomic<bool> finish_done{false};

      auto releaser = std::async(std::launch::async, [&] {
        auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
        while (!second_enqueue_failed.load(std::memory_order_acquire) &&
               !finish_done.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < deadline) {
          std::this_thread::sleep_for(std::chrono::milliseconds{2});
        }
        if (finish_done.load(std::memory_order_acquire)) { return false; }
        std::this_thread::sleep_for(std::chrono::milliseconds{40});
        bool const waited_on_gate = !finish_done.load(std::memory_order_acquire);
        if (gate_ready.load(std::memory_order_acquire)) { gate->open(); }
        return waited_on_gate;
      });

      struct releaser_unblocker {
        std::atomic<bool>& done;
        std::atomic<bool>& ready;
        std::optional<sirius::test::stream_gate>& gate;
        ~releaser_unblocker() noexcept
        {
          done.store(true, std::memory_order_release);
          if (ready.load(std::memory_order_acquire)) { gate->open(); }
        }
      };

      bool threw_cuda_error = false;
      cudaError_t cuda_code = cudaSuccess;
      bool consumed         = false;
      bool joined           = false;
      {
        releaser_unblocker const unblock{finish_done, gate_ready, gate};
        std::optional<fault> injection;
        injection.emplace(
          fault::enqueue_copy_batch, cudaSuccess, 0, nullptr, std::chrono::milliseconds{}, [&] {
            auto const blocked_stream = injection->matched_stream();
            try {
              gate.emplace(::cuda::stream_ref{blocked_stream});
              gate_ready.store(true, std::memory_order_release);
            } catch (...) {
            }
            injection->rearm(fault::enqueue_copy_batch,
                             cudaErrorInvalidValue,
                             0,
                             nullptr,
                             std::chrono::milliseconds{},
                             [&] { second_enqueue_failed.store(true, std::memory_order_release); });
          });
        try {
          (void)builder.finish(rmm::cuda_device_id{0},
                               fixture.publication_stream(0),
                               fixture.gpu(0).get_default_allocator());
        } catch (sirius::op::detail::accumulation_cuda_error const& error) {
          threw_cuda_error = true;
          cuda_code        = error.code();
        }
        consumed = injection->consumed();
        joined   = injection->all_submitted_streams_joined() && !injection->invalid_join();
      }
      CHECK(gate_ready.load(std::memory_order_acquire));
      CHECK(releaser.get());
      CHECK(consumed);
      CHECK(joined);
      CHECK(threw_cuda_error);
      CHECK(cuda_code == cudaErrorInvalidValue);
      REQUIRE(gate);
      CHECK_FALSE(gate->timed_out());
      CHECK(gate->passed());
    }
    REQUIRE(host->get_total_allocated_bytes() == host_before);
    REQUIRE(fixture.allocated_bytes() == baseline);
  }

  auto const test_name = Catch::getResultCapture().getCurrentTestName();
  for (std::string const mode_name : {"builder", "session"}) {
    CAPTURE(mode_name);
    auto const child = run_isolated_accum_child(test_name, mode_name);
    INFO(child.output);
    REQUIRE_FALSE(child.timed_out);
    REQUIRE(child.signal == -1);
    REQUIRE(child.exit_code == 0);
  }
}
