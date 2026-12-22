/*
 * Copyright 2025, Sirius Contributors.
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

// The windowed MERGE_SORT under the failures it is designed to survive: a run that changes tier
// while it is being merged, a downgrade racing the merge tasks, a run no reader can window, and
// GPU out-of-memory inside a task (with and without room left to shrink the windows).

#include "catch.hpp"
#include "creator/task_creator.hpp"
#include "data/convertible_data_batch.hpp"
#include "data/data_batch_utils.hpp"
#include "data/data_repository_manager_registry.hpp"
#include "data/sirius_converter_registry.hpp"
#include "data/sirius_row_range_reader_registry.hpp"
#include "downgrade/downgrade_executor.hpp"
#include "exec/config.hpp"
#include "helper/type_conversions.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/merge/bounded_kway_merge.hpp"
#include "op/merge/merge_chunk_position.hpp"
#include "op/merge/merge_config.hpp"
#include "op/merge/windowed_merge.hpp"
#include "op/merge/windowed_merge_input.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "op/sirius_physical_merge_sort.hpp"
#include "operator/merge/merge_test_utils.hpp"
#include "operator/operator_test_utils.hpp"
#include "pipeline/completion_handler.hpp"
#include "pipeline/gpu_pipeline_task.hpp"
#include "pipeline/oom_reschedule_exception.hpp"
#include "pipeline/query_retirement_test_utils.hpp"
#include "pipeline/repository_wiring.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "pipeline/sirius_pipeline_task_states.hpp"
#include "pipeline/task_scheduler.hpp"
#include "utils/telemetry_utils.hpp"
#include "utils/utils.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/sorting.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/cuda_stream.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime.h>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>
#include <cucascade/data/data_repository_manager.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/error.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

using namespace sirius::op;
using namespace sirius::test::merge_utils;
using cucascade::memory::Tier;

namespace {

namespace utils = sirius::test::operator_utils;

constexpr std::size_t kMiB = std::size_t{1} << 20;
constexpr std::size_t kGiB = std::size_t{1} << 30;

/// sort_merge_disabled_rules with only the in-place reservation switched off.
constexpr std::uint64_t kNoInPlaceReservation =
  static_cast<std::uint64_t>(merge::merge_rule::in_place_reservation);

// ---------------------------------------------------------------------------
// Memory: one GPU space with a software limit, a host space and a disk space
// ---------------------------------------------------------------------------

/// merge_utils::tiers_fixture with a 256 MiB GPU space unless a test asks for another size.
struct fault_fixture : tiers_fixture {
  explicit fault_fixture(std::size_t gpu_bytes = 256 * kMiB) : tiers_fixture(gpu_bytes) {}
};

Tier tier_of(cucascade::data_batch& batch) { return batch.to_read_only().get_current_tier(); }

/// Converts @p batch in place; blocks until no task holds a lock on it.
template <typename Representation>
void convert_batch(fault_fixture& fx,
                   cucascade::data_batch& batch,
                   cucascade::memory::memory_space* space)
{
  {
    auto mut = batch.to_mutable();
    mut.convert_to<Representation>(sirius::converter_registry::get(), space, fx.stream_ref());
  }
  fx.stream.synchronize();
}

/// Same, but fails the test instead of waiting when the batch is locked.
template <typename Representation>
void convert_unlocked_batch(fault_fixture& fx,
                            cucascade::data_batch& batch,
                            cucascade::memory::memory_space* space)
{
  {
    auto mut = batch.try_to_mutable();
    REQUIRE(mut.has_value());
    mut->convert_to<Representation>(sirius::converter_registry::get(), space, fx.stream_ref());
  }
  fx.stream.synchronize();
}

// ---------------------------------------------------------------------------
// Rows and runs
// ---------------------------------------------------------------------------

/// Sorts @p unsorted and adds it to @p partition of @p repository as one single-batch GPU run.
test_run add_sorted_run(cucascade::shared_data_repository& repository,
                        cucascade::memory::memory_space& space,
                        const cudf::table_view& unsorted,
                        std::size_t partition = 0)
{
  auto stream = utils::default_stream();
  test_run out;
  out.rows   = stable_sort(unsorted, ascending_key());
  auto batch = ::sirius::make_data_batch(
    std::make_unique<cudf::table>(out.rows->view(), stream, utils::get_resource_ref(space)),
    space,
    stream,
    ::sirius::telemetry::batch_telemetry_info{});
  repository.add_data_batch(batch, partition);
  out.run.batch_ids.push_back(batch->get_batch_id());
  out.run.batch_rows.push_back(static_cast<std::size_t>(out.rows->num_rows()));
  out.batches.push_back(std::move(batch));
  return out;
}

bool same_cursors(const std::vector<merge::merge_input_cursor>& lhs,
                  const std::vector<merge::merge_input_cursor>& rhs)
{
  return std::equal(
    lhs.begin(), lhs.end(), rhs.begin(), rhs.end(), [](const auto& a, const auto& b) {
      return a.batch == b.batch && a.row == b.row && a.run.batch_ids == b.run.batch_ids &&
             a.run.batch_rows == b.run.batch_rows;
    });
}

// ---------------------------------------------------------------------------
// The operator, driven task by task
// ---------------------------------------------------------------------------

/// Set while the calling thread is inside the MERGE_SORT's execute().
thread_local bool t_in_merge_execute = false;

/// The MERGE_SORT's input repository; remembers the intermediate runs merge tasks add to it.
class intermediate_run_repository final : public cucascade::shared_data_repository {
 public:
  void add_data_batch_unlocked(const std::shared_ptr<cucascade::data_batch>& batch,
                               std::size_t partition = 0) override
  {
    cucascade::shared_data_repository::add_data_batch_unlocked(batch, partition);
    if (!t_in_merge_execute) { return; }
    std::lock_guard<std::mutex> lock(_mutex);
    _intermediate.push_back(batch);
  }

  [[nodiscard]] std::size_t intermediate_runs() const
  {
    std::lock_guard<std::mutex> lock(_mutex);
    return _intermediate.size();
  }

  /// How many intermediate runs still alive are off the GPU tier right now. A run that is
  /// locked (being moved, or being read) is not counted.
  [[nodiscard]] std::size_t count_intermediate_off_gpu() const
  {
    std::vector<std::shared_ptr<cucascade::data_batch>> alive;
    {
      std::lock_guard<std::mutex> lock(_mutex);
      for (auto const& weak : _intermediate) {
        if (auto batch = weak.lock()) { alive.push_back(std::move(batch)); }
      }
    }
    std::size_t off_gpu = 0;
    for (auto const& batch : alive) {
      auto const ro = batch->try_to_read_only();
      if (ro.has_value() && ro->get_current_tier() != Tier::GPU) { ++off_gpu; }
    }
    return off_gpu;
  }

 private:
  mutable std::mutex _mutex;
  std::vector<std::weak_ptr<cucascade::data_batch>> _intermediate;
};

std::unique_ptr<sirius_physical_merge_sort> make_merge(cucascade::shared_data_repository& repo,
                                                       merge::merge_settings settings)
{
  duckdb::vector<duckdb::LogicalType> logical{duckdb::LogicalType::BIGINT,
                                              duckdb::LogicalType::BIGINT};
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(duckdb::BoundOrderByNode(
    duckdb::OrderType::ASCENDING,
    duckdb::OrderByNullType::NULLS_LAST,
    duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::BIGINT, 0)));
  auto op =
    std::make_unique<sirius_physical_merge_sort>(sirius::from_duckdb_vec(std::move(logical)),
                                                 std::move(orders),
                                                 duckdb::vector<std::size_t>{0, 1},
                                                 0);
  op->add_port("default",
               std::make_unique<sirius_physical_operator::port>(
                 MemoryBarrierType::FULL, &repo, nullptr, nullptr));
  op->set_merge_settings(settings);
  // A fixed device budget, so the route and the fan-in do not depend on the test's GPU limit.
  op->set_device_budget_provider([](const memory_space*) {
    return merge::device_budget{
      .gpu_available_bytes = 8 * kGiB, .gpu_total_bytes = 8 * kGiB, .concurrent_tasks = 1};
  });
  return op;
}

merge::windowed_merge_input& as_windowed(const std::unique_ptr<operator_data>& input)
{
  REQUIRE(input);
  REQUIRE(input->get_type() == operator_data_type::WINDOWED_MERGE);
  return dynamic_cast<merge::windowed_merge_input&>(*input);
}

/// The output chunks of a merge, keyed by their position. Thread-safe.
class merge_output {
 public:
  /// Copies the batches of one task's output out of the GPU space.
  void add(const operator_data& output)
  {
    auto const& data = dynamic_cast<const pipelineable_operator_data&>(output);
    if (data.get_data_batches().empty()) { return; }
    std::vector<std::unique_ptr<cudf::table>> tables;
    for (auto const& batch : data.get_data_batches()) {
      auto const ro = batch->to_read_only();
      tables.push_back(std::make_unique<cudf::table>(sirius::get_cudf_table_view(ro)));
    }
    std::lock_guard<std::mutex> lock(_mutex);
    for (auto& table : tables) {
      _chunks.push_back({data.get_position(), std::move(table)});
    }
  }

  [[nodiscard]] std::size_t num_chunks() const
  {
    std::lock_guard<std::mutex> lock(_mutex);
    return _chunks.size();
  }

  /// Requires that every chunk has its own position and that the chunks of each partition are
  /// numbered 0, 1, 2, ... without a gap; returns the chunks of @p partition in chunk order.
  std::unique_ptr<cudf::table> partition_table(std::size_t partition)
  {
    std::lock_guard<std::mutex> lock(_mutex);
    std::sort(_chunks.begin(), _chunks.end(), [](const auto& a, const auto& b) {
      return a.position < b.position;
    });
    std::vector<cudf::table_view> views;
    std::optional<std::size_t> previous;
    std::size_t next_chunk = 0;
    for (auto const& chunk : _chunks) {
      REQUIRE(chunk.position.has_value());
      REQUIRE(chunk.position != previous);
      previous                   = chunk.position;
      auto const [owner, number] = merge::split_merge_chunk_position(*chunk.position);
      if (owner != partition) { continue; }
      REQUIRE(number == next_chunk);
      ++next_chunk;
      views.push_back(chunk.table->view());
    }
    REQUIRE_FALSE(views.empty());
    return cudf::concatenate(views);
  }

 private:
  struct chunk {
    std::optional<std::size_t> position;
    std::unique_ptr<cudf::table> table;
  };
  mutable std::mutex _mutex;
  std::vector<chunk> _chunks;
};

/// Runs one task on the calling thread, the way a GPU pipeline task runs the operator.
void run_task_inline(sirius_physical_merge_sort& op,
                     operator_data& input,
                     cucascade::memory::memory_space& space,
                     ::cuda::stream_ref stream,
                     merge_output& output)
{
  input.prepare_for_processing(&space, stream);
  auto result = op.execute(input, stream);
  REQUIRE(result);
  output.add(*result);
}

// ---------------------------------------------------------------------------
// The GPU task scheduler around the operator, for the OOM tests
// ---------------------------------------------------------------------------

constexpr std::size_t kTaskReservation = 8 * kMiB;

class fault_global_state : public sirius::pipeline::sirius_pipeline_task_global_state {
 public:
  fault_global_state()
    : sirius_pipeline_task_global_state(nullptr, sirius::test::make_test_telemetry_context())
  {
  }
};

/// What one attempt of a task saw when it started.
struct task_attempt {
  std::size_t retry_floor{0};
  std::uint32_t retry_count{0};
  merge::window_config config;
  std::vector<merge::merge_input_cursor> cursors;
  bool under_pressure{false};
  bool oom{false};
  std::size_t usage_before_merge{0};  ///< GPU bytes allocated when the merge started
  std::size_t usage_at_oom{0};        ///< GPU bytes allocated when the allocation failed
};

/// Script and record of one task and its retries.
struct fault_probe {
  sirius_physical_merge_sort* op = nullptr;
  merge_output* output           = nullptr;
  /// The first `pressured_attempts` attempts run with the GPU space filled up to
  /// `free_room_bytes`, so the merge runs out of memory once its output has grown past that.
  std::size_t pressured_attempts{0};
  std::size_t free_room_bytes{0};

  std::atomic<bool> done{false};
  std::mutex mutex;
  std::vector<task_attempt> attempts;
  std::string error;

  std::vector<task_attempt> observed()
  {
    std::lock_guard<std::mutex> lock(mutex);
    return attempts;
  }
};

/// A GPU pipeline task whose compute step is one sirius_physical_merge_sort::execute(), with the
/// OOM handling of gpu_pipeline_task: raise the retry floor, hand the input back for a retry.
class merge_fault_task : public sirius::pipeline::gpu_pipeline_task {
 public:
  merge_fault_task(uint64_t task_id,
                   std::unique_ptr<sirius::pipeline::gpu_pipeline_task_local_state> local_state,
                   std::shared_ptr<fault_global_state> global_state,
                   std::shared_ptr<fault_probe> probe)
    : gpu_pipeline_task(task_id,
                        std::vector<cucascade::shared_data_repository*>{},
                        std::move(local_state),
                        std::move(global_state)),
      _probe(std::move(probe))
  {
  }

  std::unique_ptr<operator_data> compute_task(::cuda::stream_ref) override { return nullptr; }
  void publish_output(operator_data&, ::cuda::stream_ref) override {}
  std::vector<sirius_physical_operator*> get_output_consumers() override { return {}; }

  sirius::pipeline::reservation_size_info get_estimated_reservation_size_info(
    const cucascade::memory::memory_space*) const override
  {
    auto const floor = _local_state->cast<sirius::pipeline::gpu_pipeline_task_local_state>()
                         .get_retry_reservation_floor();
    sirius::pipeline::reservation_size_info info;
    info.retry_reservation_floor = floor;
    info.reservation_size        = std::max(kTaskReservation, floor);
    return info;
  }

  void execute(::cuda::stream_ref stream) override
  {
    using cucascade::memory::reservation_aware_resource_adaptor;
    auto& local = _local_state->cast<sirius::pipeline::gpu_pipeline_task_local_state>();

    auto reservation = local.release_reservation();
    if (!reservation) { throw std::runtime_error("merge fault task: no GPU reservation"); }
    auto* space = const_cast<cucascade::memory::memory_space*>(&reservation->get_memory_space());
    auto* allocator = reservation->get_memory_resource_as<reservation_aware_resource_adaptor>();
    if (allocator == nullptr) { throw std::runtime_error("merge fault task: no allocator"); }
    if (!allocator->attach_reservation_to_tracker(
          stream,
          std::move(reservation),
          std::make_unique<cucascade::memory::ignore_reservation_limit_policy>(),
          nullptr)) {
      throw std::runtime_error("merge fault task: could not attach the reservation");
    }
    struct reservation_guard {
      reservation_aware_resource_adaptor* allocator;
      ::cuda::stream_ref stream;
      ~reservation_guard() { allocator->reset_stream_reservation(stream); }
    } guard{allocator, stream};

    auto& input       = dynamic_cast<merge::windowed_merge_input&>(*local._input_data);
    std::size_t index = 0;
    bool pressure     = false;
    {
      std::lock_guard<std::mutex> lock(_probe->mutex);
      index    = _probe->attempts.size();
      pressure = index < _probe->pressured_attempts;
      _probe->attempts.push_back({.retry_floor    = local.get_retry_reservation_floor(),
                                  .retry_count    = local.retry_count,
                                  .config         = input.config(),
                                  .cursors        = input.cursors(),
                                  .under_pressure = pressure});
    }
    auto const record = [&](auto&& update) {
      std::lock_guard<std::mutex> lock(_probe->mutex);
      update(_probe->attempts[index]);
    };

    // Memory pressure: fill the GPU space until only `free_room_bytes` are left.
    struct hog_guard {
      reservation_aware_resource_adaptor* allocator;
      ::cuda::stream_ref stream;
      void* data{nullptr};
      std::size_t bytes{0};
      void release()
      {
        if (data != nullptr) {
          allocator->deallocate(stream, data, bytes, alignof(std::max_align_t));
          data = nullptr;
        }
      }
      ~hog_guard() { release(); }
    } hog{allocator, stream};
    if (pressure) {
      auto const available = allocator->get_available_memory(stream);
      hog.bytes = available > _probe->free_room_bytes ? available - _probe->free_room_bytes : 0;
      while (hog.bytes > 0 && hog.data == nullptr) {
        try {
          hog.data = allocator->allocate(stream, hog.bytes, alignof(std::max_align_t));
        } catch (const rmm::out_of_memory&) {
          hog.bytes = hog.bytes > kMiB ? hog.bytes - kMiB : 0;
        }
      }
    }
    record([&](task_attempt& a) { a.usage_before_merge = allocator->get_total_allocated_bytes(); });

    try {
      input.prepare_for_processing(space, stream);
      auto result = _probe->op->execute(input, stream);
      hog.release();
      if (result) { _probe->output->add(*result); }
      _probe->done.store(true, std::memory_order_release);
    } catch (const rmm::out_of_memory& oom) {
      hog.release();
      std::size_t usage_at_oom = 0;
      if (auto const* detail =
            dynamic_cast<const cucascade::memory::cucascade_out_of_memory*>(&oom)) {
        usage_at_oom = detail->global_usage;
      }
      record([&](task_attempt& a) {
        a.oom          = true;
        a.usage_at_oom = usage_at_oom;
      });
      // As gpu_pipeline_task does at its OOM throw sites.
      local.update_retry_reservation_floor_after_oom(
        std::max(kTaskReservation, local.get_retry_reservation_floor()), 0, std::nullopt);
      throw sirius::pipeline::oom_reschedule_exception(
        std::move(local._input_data), 0, "OOM in a windowed merge task");
    }
  }

  std::unique_ptr<gpu_pipeline_task> create_rescheduled_task(
    uint64_t task_id,
    std::unique_ptr<sirius::pipeline::sirius_pipeline_task_local_state> local_state) override
  {
    auto typed_local = std::unique_ptr<sirius::pipeline::gpu_pipeline_task_local_state>(
      static_cast<sirius::pipeline::gpu_pipeline_task_local_state*>(local_state.release()));
    return std::make_unique<merge_fault_task>(
      task_id,
      std::move(typed_local),
      std::dynamic_pointer_cast<fault_global_state>(_global_state),
      _probe);
  }

 private:
  std::shared_ptr<fault_probe> _probe;
};

/// The GPU task scheduler of one query, with one worker thread.
struct scheduler_fixture {
  sirius::exec::query_lifecycle_registry lifecycle;
  std::unique_ptr<sirius::pipeline::task_scheduler> executor;
  std::unique_ptr<sirius::creator::task_creator> creator;
  std::shared_ptr<sirius::pipeline::completion_handler> completion =
    std::make_shared<sirius::pipeline::completion_handler>();
  std::shared_ptr<fault_global_state> global_state;
  uint64_t next_task_id{0};

  explicit scheduler_fixture(fault_fixture& fx)
  {
    sirius::exec::thread_pool_config config;
    config.num_threads        = 1;
    config.thread_name_prefix = "merge-fault";
    lifecycle.open_query(sirius::make_query_id(0));
    executor = std::make_unique<sirius::pipeline::task_scheduler>(
      lifecycle, config, *fx.manager, sirius::test::make_test_telemetry_context());
    creator = std::make_unique<sirius::creator::task_creator>(
      lifecycle, sirius::creator::task_creator_config{}, *fx.manager);
    creator->set_task_scheduler(*executor);
    executor->set_task_creator(*creator);
    global_state = std::make_shared<fault_global_state>();
    global_state->set_completion_handler(completion);
    executor->start();
  }

  // GPU workers borrow the creator, so stop them before member destruction.
  ~scheduler_fixture() { executor->stop(); }

  /// Schedules one task over @p input and waits for it (and its retries). False when the task
  /// did not complete: the query failed, or the deadline passed.
  bool run(const std::shared_ptr<fault_probe>& probe,
           std::unique_ptr<operator_data> input,
           std::chrono::seconds timeout = std::chrono::seconds(180))
  {
    executor->schedule(std::make_unique<merge_fault_task>(
      next_task_id++,
      std::make_unique<sirius::pipeline::gpu_pipeline_task_local_state>(std::move(input)),
      global_state,
      probe));
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    while (!probe->done.load(std::memory_order_acquire) && !completion->has_error() &&
           std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return probe->done.load(std::memory_order_acquire);
  }
};

/// A repository with four single-batch runs of (key, id) rows, the second and fourth spilled to
/// the host tier, and the windowed operator over it.
struct oom_scenario {
  fault_fixture fx{512 * kMiB};
  cucascade::shared_data_repository repo;
  std::vector<test_run> runs;
  std::unique_ptr<sirius_physical_merge_sort> op;
  merge_output output;

  oom_scenario(std::size_t rows_per_run, merge::merge_settings settings)
  {
    for (std::size_t i = 0; i < 4; ++i) {
      auto const first_id = static_cast<std::int64_t>(i * rows_per_run);
      runs.push_back(add_sorted_run(
        repo,
        *fx.gpu,
        random_rows(rows_per_run, 1'000'000, first_id, static_cast<std::uint32_t>(41 + i))
          ->view()));
    }
    convert_batch<cucascade::host_data_representation>(fx, *runs[1].batches[0], fx.host);
    convert_batch<cucascade::host_data_representation>(fx, *runs[3].batches[0], fx.host);
    op = make_merge(repo, settings);
  }

  std::shared_ptr<fault_probe> make_probe(std::size_t pressured_attempts,
                                          std::size_t free_room_bytes)
  {
    auto probe                = std::make_shared<fault_probe>();
    probe->op                 = op.get();
    probe->output             = &output;
    probe->pressured_attempts = pressured_attempts;
    probe->free_room_bytes    = free_room_bytes;
    return probe;
  }

  /// Runs the partition's remaining tasks through @p scheduler, without faults.
  void finish(scheduler_fixture& scheduler)
  {
    for (std::size_t task = 0; task < 10000; ++task) {
      auto input = op->get_next_task_input_data();
      if (!input) { return; }
      REQUIRE(scheduler.run(make_probe(0, 0), std::move(input)));
    }
    FAIL("the merge did not finish");
  }

  void require_exact_output()
  {
    auto const expected = expected_full_sort(runs, ascending_key());
    auto const merged   = output.partition_table(0);
    REQUIRE(merged->num_rows() == expected->num_rows());
    REQUIRE(tables_equal(merged->view(), expected->view()));
  }
};

}  // namespace

// ---------------------------------------------------------------------------
// 1. Tier change between rounds
// ---------------------------------------------------------------------------

TEST_CASE("windowed merge reads a HOST run from DISK after it is spilled between two rounds",
          "[merge_sort_faults]")
{
  if (!has_gpu()) { SKIP("No GPU available"); }
  fault_fixture fx;
  cucascade::shared_data_repository repo;
  std::vector<test_run> runs;
  runs.push_back(add_sorted_run(repo, *fx.gpu, random_rows(6000, 50000, 0, 1)->view()));
  runs.push_back(add_sorted_run(repo, *fx.gpu, random_rows(5000, 50000, 10000, 2)->view()));
  runs.push_back(add_sorted_run(repo, *fx.gpu, random_rows(4000, 50000, 20000, 3)->view()));
  convert_batch<cucascade::host_data_representation>(fx, *runs[0].batches[0], fx.host);
  convert_batch<cucascade::host_data_representation>(fx, *runs[2].batches[0], fx.host);
  REQUIRE(tier_of(*runs[0].batches[0]) == Tier::HOST);

  constexpr std::size_t window_rows = 512;
  constexpr std::size_t spill_round = 3;
  std::size_t round                 = 0;
  std::size_t run0_rows_before      = 0;  // rows of run 0 merged before it changed tier
  bool gpu_run_was_locked           = false;
  // The merge kernel, plus the fault: once round 3 has merged, run 0 moves from HOST to DISK.
  merge::bounded_merge_fn spilling_merge = [&](std::span<const cudf::table_view> windows,
                                               const merge::merge_key_spec& keys,
                                               std::span<const std::uint8_t> truncated,
                                               cudf::size_type max_rows,
                                               ::cuda::stream_ref stream,
                                               ::cuda::mr::device_resource_ref mr) {
    auto result = merge::bounded_kway_merge(windows, keys, truncated, max_rows, stream, mr);
    ++round;
    if (round <= spill_round) {
      // No run can be exhausted this early, so window 0 is run 0.
      REQUIRE(windows.size() == 3);
      run0_rows_before += static_cast<std::size_t>(result.consumed[0]);
    }
    if (round == spill_round) {
      // A GPU run is sliced under a read lock held for the whole task: it cannot move now.
      gpu_run_was_locked = !runs[1].batches[0]->try_to_mutable().has_value();
      // A spilled run is locked only while a window is refilled.
      convert_unlocked_batch<cucascade::disk_data_representation>(fx, *runs[0].batches[0], fx.disk);
    }
    return result;
  };

  auto cursors = make_cursors(runs);
  merge::windowed_merger merger(run_batches(runs),
                                cursors,
                                kTwoCols,
                                kTwoInt64,
                                ascending_key(),
                                {.window_rows = window_rows, .output_target_bytes = kGiB},
                                sirius::row_range_reader_registry::get(),
                                *fx.gpu,
                                spilling_merge);
  merge::merge_round_stats stats;
  auto const merged = merger.run(fx.stream_ref(), fx.mr(), &stats);

  REQUIRE(all_exhausted(cursors));
  REQUIRE(round > spill_round);
  CHECK(gpu_run_was_locked);
  CHECK(tier_of(*runs[0].batches[0]) == Tier::DISK);
  // Run 0 still had unread rows beyond its buffered window, so later refills read the disk copy.
  REQUIRE(run0_rows_before + window_rows < runs[0].run.total_rows());
  CHECK(stats.rounds == round);
  CHECK(stats.fallback_conversions == 0);
  // Every row of the two spilled runs went through a window buffer.
  CHECK(stats.refill_rows >= runs[0].run.total_rows() + runs[2].run.total_rows());

  auto const expected = expected_full_sort(runs, ascending_key());
  REQUIRE(merged->num_rows() == expected->num_rows());
  REQUIRE(tables_equal(merged->view(), expected->view()));
}

TEST_CASE("windowed merge follows a run across GPU, HOST and DISK between tasks",
          "[merge_sort_faults]")
{
  if (!has_gpu()) { SKIP("No GPU available"); }
  fault_fixture fx;
  cucascade::shared_data_repository repo;
  std::vector<test_run> runs;
  runs.push_back(add_sorted_run(repo, *fx.gpu, random_rows(6000, 50000, 0, 4)->view()));
  runs.push_back(add_sorted_run(repo, *fx.gpu, random_rows(5000, 50000, 10000, 5)->view()));
  runs.push_back(add_sorted_run(repo, *fx.gpu, random_rows(4000, 50000, 20000, 6)->view()));
  convert_batch<cucascade::host_data_representation>(fx, *runs[0].batches[0], fx.host);
  auto& gpu_batch  = *runs[1].batches[0];
  auto& host_batch = *runs[0].batches[0];

  auto cursors = make_cursors(runs);
  // A 1-byte output target ends every run() after one round, as a task boundary would.
  merge::windowed_merger merger(run_batches(runs),
                                cursors,
                                kTwoCols,
                                kTwoInt64,
                                ascending_key(),
                                {.window_rows = 512, .output_target_bytes = 1},
                                sirius::row_range_reader_registry::get(),
                                *fx.gpu);
  merge::merge_round_stats stats;
  std::vector<std::unique_ptr<cudf::table>> chunks;
  std::vector<cudf::table_view> views;
  std::size_t tier_changes = 0;
  while (!all_exhausted(cursors)) {
    REQUIRE(chunks.size() < 1000);
    chunks.push_back(merger.run(fx.stream_ref(), fx.mr(), &stats));
    views.push_back(chunks.back()->view());
    // Between two tasks no batch is locked, so each of these conversions goes through.
    switch (chunks.size()) {
      case 2:  // the GPU run is downgraded while it is half read
        REQUIRE(cursors[1].row > 0);
        REQUIRE_FALSE(cursors[1].exhausted());
        convert_unlocked_batch<cucascade::host_data_representation>(fx, gpu_batch, fx.host);
        ++tier_changes;
        break;
      case 4:  // and spilled further
        REQUIRE_FALSE(cursors[1].exhausted());
        convert_unlocked_batch<cucascade::disk_data_representation>(fx, gpu_batch, fx.disk);
        ++tier_changes;
        break;
      case 6:  // a spilled run comes back to the GPU: it is sliced again
        REQUIRE_FALSE(cursors[0].exhausted());
        convert_unlocked_batch<cucascade::gpu_table_representation>(fx, host_batch, fx.gpu);
        ++tier_changes;
        break;
      default: break;
    }
  }
  REQUIRE(tier_changes == 3);
  CHECK(tier_of(gpu_batch) == Tier::DISK);
  CHECK(tier_of(host_batch) == Tier::GPU);
  CHECK(stats.fallback_conversions == 0);
  // Rows of the downgraded run were read through its window buffer afterwards.
  CHECK(stats.refill_rows > 0);

  auto const merged   = cudf::concatenate(views);
  auto const expected = expected_full_sort(runs, ascending_key());
  REQUIRE(merged->num_rows() == expected->num_rows());
  REQUIRE(tables_equal(merged->view(), expected->view()));
}

// ---------------------------------------------------------------------------
// 2. Downgrade during a merge
// ---------------------------------------------------------------------------

namespace {

/// What a downgrade race sets up: the merge's input, and the merge tasks that race the spills.
struct race_settings {
  std::size_t num_partitions = 3;
  std::size_t runs_per_part  = 4;
  std::size_t rows_per_run   = 60000;
  merge::merge_settings merge;
  std::size_t workers = 2;
};

/// The pipeline that produced the merge's runs: finished, as it is when a MERGE_SORT starts.
class finished_producer final : public sirius::pipeline::sirius_pipeline {
 public:
  finished_producer() : sirius_pipeline{sirius::pipeline::pipeline_build_context{nullptr}} {}
  [[nodiscard]] bool is_pipeline_finished() const override { return true; }
};

/**
 * @brief The windowed MERGE_SORT of @p Repository's runs on worker threads while the downgrade
 * executor of the GPU space spills from another thread.
 *
 * The constructor builds the runs (and a bystander repository of another operator, after the
 * merge's in the manager's order), wires the residency policy the way repository wiring does,
 * registers the query's spill order, and checks that a sweep before the merge takes the merge's
 * runs, not the bystander's. run() races the merge with the spills and records what happened; a
 * worker that throws records the error and stops the others.
 */
template <typename Repository>
struct downgrade_race {
  fault_fixture fx;
  sirius::exec::query_lifecycle_registry lifecycle;
  sirius::data::data_repository_manager_registry repo_registry;
  /// Owned by the query's repository manager.
  Repository* repo = nullptr;
  std::vector<test_run> bystanders;
  std::vector<std::vector<test_run>> runs;
  std::unique_ptr<sirius_physical_merge_sort> op;
  /// The pipelines of the merge's input wiring, which the query's spill order is built from.
  std::shared_ptr<sirius::pipeline::sirius_pipeline> producer_pipeline =
    std::make_shared<finished_producer>();
  std::shared_ptr<sirius::pipeline::sirius_pipeline> merge_pipeline;
  merge_output output;
  std::size_t run_bytes = 0;

  // What run() saw.
  std::atomic<std::size_t> tasks_started{0};
  std::atomic<std::size_t> tasks_done{0};
  std::atomic<std::size_t> freed_during_merge{0};
  std::atomic<std::size_t> requests_during_merge{0};
  /// Intermediate runs the spiller found off the GPU, summed over its requests.
  std::atomic<std::size_t> intermediate_off_gpu{0};
  std::string error;

  explicit downgrade_race(race_settings settings) : _settings(std::move(settings))
  {
    auto const query = sirius::make_query_id(1);
    lifecycle.open_query(query);
    auto& repo_mgr = *repo_registry.create_for_query(query);

    // A repository of some other operator, after the merge's input in the manager's order: with
    // equal priorities the sweep would spill it before the merge's input.
    auto bystander_owner = std::make_unique<cucascade::shared_data_repository>();
    for (std::size_t i = 0; i < 4; ++i) {
      bystanders.push_back(add_sorted_run(
        *bystander_owner,
        *fx.gpu,
        random_rows(_settings.rows_per_run, 1000, 0, static_cast<std::uint32_t>(90 + i))->view()));
    }
    auto merge_owner = std::make_unique<Repository>();
    repo             = merge_owner.get();
    repo->set_num_partitions(_settings.num_partitions);
    runs.resize(_settings.num_partitions);
    for (std::size_t p = 0; p < _settings.num_partitions; ++p) {
      for (std::size_t r = 0; r < _settings.runs_per_part; ++r) {
        auto const index = p * _settings.runs_per_part + r;
        runs[p].push_back(
          add_sorted_run(*repo,
                         *fx.gpu,
                         random_rows(_settings.rows_per_run,
                                     20000,
                                     static_cast<std::int64_t>(index * _settings.rows_per_run),
                                     static_cast<std::uint32_t>(100 + index))
                           ->view(),
                         p));
        run_bytes = sirius::get_batch_rows_and_bytes(*runs[p].back().batches[0]).bytes;
      }
    }

    op = make_merge(*repo, _settings.merge);
    // What repository wiring copies onto the input port of a windowed sort.
    auto const policy = op->input_residency_policy("default");
    REQUIRE(policy.downgrade_priority == 100);
    REQUIRE_FALSE(policy.materialize_inputs_on_gpu);
    op->get_port("default")->residency = policy;
    op->operator_id                    = 1;
    repo_mgr.add_new_repository(1, "default", std::move(merge_owner));
    repo_mgr.add_new_repository(2, "out", std::move(bystander_owner));

    // The query's spill order, registered as sirius_engine does it. The merge's input is the only
    // wired repository and its producer has finished, so it ties with the bystander on rank: the
    // priority of its port alone puts it first.
    merge_pipeline = std::make_shared<sirius::pipeline::sirius_pipeline>(
      sirius::pipeline::pipeline_build_context{nullptr});
    sirius::pipeline::sirius_pipeline_build_state build_state;
    build_state.add_pipeline_operator(*merge_pipeline, *op);
    std::vector<sirius::pipeline::repository_wiring> wirings;
    wirings.push_back({std::string_view{"default"},
                       MemoryBarrierType::FULL,
                       nullptr,
                       producer_pipeline,
                       merge_pipeline});
    repo_registry.set_spill_order(
      query,
      std::make_shared<const sirius::data::data_repository_manager_registry::spill_order_fn>(
        sirius::pipeline::make_spill_order(wirings, repo_mgr)));
  }

  /// Runs every merge task while the downgrade executor spills; returns once the merge is done or
  /// a worker failed.
  void run()
  {
    sirius::exec::downgrade_executor_config config{
      .thread_pool    = {.num_threads = 1, .thread_name_prefix = "downgrade"},
      .monitor_period = std::chrono::milliseconds{0}};
    sirius::parallel::downgrade_executor downgrader(
      lifecycle,
      config,
      repo_registry,
      cucascade::memory::memory_space_id(Tier::GPU, 0),
      fx.gpu,
      *fx.manager);
    downgrader.start();
    struct stop_downgrader {
      sirius::parallel::downgrade_executor& downgrader;
      ~stop_downgrader() { downgrader.stop(); }
    } stop_at_exit{downgrader};

    // Before the merge starts: the sweep takes the merge's runs, not the bystander's batches.
    REQUIRE(downgrader.request_free_memory_and_wait(3 * run_bytes) > 0);
    REQUIRE(merge_runs_off_gpu() >= 1);
    REQUIRE(count_on(bystanders, Tier::GPU) == bystanders.size());

    std::atomic<int> in_flight{0};
    std::atomic<bool> failed{false};
    std::atomic<bool> merge_done{false};
    std::mutex error_mutex;
    auto const fail = [&](std::string what) {
      std::lock_guard<std::mutex> lock(error_mutex);
      if (error.empty()) { error = std::move(what); }
      failed.store(true);
    };
    auto const worker = [&] {
      bool holding = false;  // whether this worker's in_flight count is taken
      try {
        rmm::cuda_stream stream;
        ::cuda::stream_ref const stream_ref{stream.value()};
        while (!failed.load()) {
          in_flight.fetch_add(1);
          holding    = true;
          auto input = op->get_next_task_input_data();
          if (!input) {
            // Nothing to arm: either every partition has a task in flight, or the merge is done.
            holding = false;
            if (in_flight.fetch_sub(1) == 1) { break; }
            std::this_thread::yield();
            continue;
          }
          tasks_started.fetch_add(1);
          input->prepare_for_processing(fx.gpu, stream_ref);
          std::unique_ptr<operator_data> result;
          {
            struct in_execute {
              in_execute() { t_in_merge_execute = true; }
              ~in_execute() { t_in_merge_execute = false; }
            } scope;
            result = op->execute(*input, stream_ref);
          }
          if (!result) { throw std::runtime_error("a merge task returned no output"); }
          output.add(*result);
          tasks_done.fetch_add(1);
          holding = false;
          in_flight.fetch_sub(1);
        }
      } catch (const std::exception& e) {
        fail(e.what());
      } catch (...) {
        fail("unknown error in a merge task");
      }
      // A failed task leaves its partition owned; release the count so no other worker spins on
      // it forever.
      if (holding) { in_flight.fetch_sub(1); }
    };

    // The downgrade requests race the merge tasks from here on.
    std::thread spiller([&] {
      try {
        while (!merge_done.load()) {
          auto const freed = downgrader.request_free_memory_and_wait(run_bytes);
          if (tasks_started.load() > 0 && !merge_done.load()) {
            freed_during_merge.fetch_add(freed);
            requests_during_merge.fetch_add(1);
          }
          if constexpr (requires(Repository& r) { r.count_intermediate_off_gpu(); }) {
            intermediate_off_gpu.fetch_add(repo->count_intermediate_off_gpu());
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      } catch (const std::exception& e) {
        fail(std::string{"downgrade request failed: "} + e.what());
      }
    });
    std::vector<std::thread> workers;
    for (std::size_t i = 0; i < _settings.workers; ++i) {
      workers.emplace_back(worker);
    }
    for (auto& thread : workers) {
      thread.join();
    }
    merge_done.store(true);
    spiller.join();
  }

  [[nodiscard]] static std::size_t count_on(const std::vector<test_run>& group, Tier tier)
  {
    return static_cast<std::size_t>(std::count_if(
      group.begin(), group.end(), [tier](auto& run) { return tier_of(*run.batches[0]) == tier; }));
  }

  [[nodiscard]] std::size_t merge_runs_off_gpu() const
  {
    std::size_t total = 0;
    for (auto const& group : runs) {
      total += group.size() - count_on(group, Tier::GPU);
    }
    return total;
  }

 private:
  race_settings _settings;
};

}  // namespace

TEST_CASE("merge sort stays exact while the downgrade executor spills its runs",
          "[merge_sort_faults]")
{
  if (!has_gpu()) { SKIP("No GPU available"); }
  constexpr std::size_t num_partitions = 3;
  downgrade_race<cucascade::shared_data_repository> race({
    .num_partitions = num_partitions,
    .runs_per_part  = 4,
    .rows_per_run   = 60000,
    .merge          = {.mode         = sirius::sort_merge_mode::windowed,
                       .window_rows  = 2048,
                       .output_bytes = 256 * 1024},
    .workers        = 2,
  });

  race.run();

  INFO("merge error: " << race.error);
  REQUIRE(race.error.empty());
  // Several tasks per partition, with downgrades landing between and during them.
  CHECK(race.tasks_done.load() > num_partitions);
  CHECK(race.requests_during_merge.load() > 0);
  CHECK(race.freed_during_merge.load() > 0);
  // Every run was read to its end and popped.
  CHECK(race.repo->total_size() == 0);
  REQUIRE_FALSE(race.op->get_next_task_input_data());

  for (std::size_t p = 0; p < num_partitions; ++p) {
    CAPTURE(p);
    auto const expected = expected_full_sort(race.runs[p], ascending_key());
    auto const merged   = race.output.partition_table(p);
    REQUIRE(merged->num_rows() == expected->num_rows());
    REQUIRE(tables_equal(merged->view(), expected->view()));
  }
}

TEST_CASE("merge sort fan-in passes stay exact while the downgrade executor spills their runs",
          "[merge_sort_faults]")
{
  if (!has_gpu()) { SKIP("No GPU available"); }
  constexpr std::size_t num_partitions = 3;
  downgrade_race<intermediate_run_repository> race({
    .num_partitions = num_partitions,
    .runs_per_part  = 6,
    .rows_per_run   = 30000,
    .merge          = {.mode         = sirius::sort_merge_mode::windowed,
                       .window_rows  = 2048,
                       .output_bytes = 256 * 1024,
                       .max_fan_in   = 2},
    .workers        = 3,
  });

  race.run();

  INFO("merge error: " << race.error);
  REQUIRE(race.error.empty());
  // Several tasks per partition, with downgrades landing between and during them.
  CHECK(race.tasks_done.load() > num_partitions);
  CHECK(race.requests_during_merge.load() > 0);
  CHECK(race.freed_during_merge.load() > 0);
  // Every run, the intermediate ones included, was read to its end and popped.
  CHECK(race.repo->total_size() == 0);
  REQUIRE_FALSE(race.op->get_next_task_input_data());
  // Six runs under a fan-in of two take four intermediate merges and then the final one, and
  // the sweep caught intermediate runs between the task that wrote them and the one that read
  // them.
  auto const counters = race.op->counters();
  CHECK(counters.windowed_partitions == num_partitions);
  CHECK(counters.intermediate_tasks >= 4 * num_partitions);
  CHECK(race.repo->intermediate_runs() >= 4 * num_partitions);
  CHECK(race.intermediate_off_gpu.load() > 0);

  for (std::size_t p = 0; p < num_partitions; ++p) {
    CAPTURE(p);
    // A pass reorders runs, so rows with equal keys need not keep the run order: compare the
    // key order, and the rows as a set (ids are unique).
    auto const merged = race.output.partition_table(p);
    auto const keys   = cudf::table_view{{merged->view().column(0)}};
    REQUIRE(cudf::is_sorted(keys, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}));
    std::vector<cudf::table_view> inputs;
    for (auto const& run : race.runs[p]) {
      inputs.push_back(run.rows->view());
    }
    auto const all      = cudf::concatenate(inputs);
    auto const expected = cudf::sort(all->view());
    auto const actual   = cudf::sort(merged->view());
    REQUIRE(actual->num_rows() == expected->num_rows());
    REQUIRE(tables_equal(actual->view(), expected->view()));
  }
}

// ---------------------------------------------------------------------------
// 3. No reader: whole-batch fallback
// ---------------------------------------------------------------------------

TEST_CASE("merge sort falls back when a run loses its reader between two tasks",
          "[merge_sort_faults]")
{
  if (!has_gpu()) { SKIP("No GPU available"); }
  fault_fixture fx;
  cucascade::shared_data_repository repo;
  std::vector<test_run> runs;
  runs.push_back(add_sorted_run(repo, *fx.gpu, random_rows(30000, 40000, 0, 9)->view()));
  runs.push_back(add_sorted_run(repo, *fx.gpu, random_rows(25000, 40000, 100000, 10)->view()));
  auto& spilled = *runs[1].batches[0];
  convert_batch<cucascade::host_data_representation>(fx, spilled, fx.host);

  auto op = make_merge(
    repo,
    {.mode = sirius::sort_merge_mode::windowed, .window_rows = 1024, .output_bytes = 128 * 1024});
  merge_output output;

  // The partition is armed, and its first task windows the spilled run through the host reader.
  auto first = op->get_next_task_input_data();
  REQUIRE(as_windowed(first).cursors().size() == 2);
  run_task_inline(*op, *first, *fx.gpu, fx.stream_ref(), output);
  REQUIRE(tier_of(spilled) == Tier::HOST);

  // The run is now re-spilled in a layout no reader can window.
  convert_batch<cucascade::gpu_table_representation>(fx, spilled, fx.gpu);
  convert_batch<cucascade::host_data_packed_representation>(fx, spilled, fx.host);
  REQUIRE(holds<cucascade::host_data_packed_representation>(spilled));

  auto second          = op->get_next_task_input_data();
  auto const& resumed  = as_windowed(second);
  auto const spill_pos = resumed.cursors()[1];
  REQUIRE(spill_pos.row > 0);
  REQUIRE_FALSE(spill_pos.exhausted());
  run_task_inline(*op, *second, *fx.gpu, fx.stream_ref(), output);
  // The task converted the whole batch and went on from the cursor.
  CHECK(holds<cucascade::gpu_table_representation>(spilled));
  CHECK(spilled.to_read_only().get_memory_space() == fx.gpu);

  for (std::size_t task = 0;; ++task) {
    REQUIRE(task < 1000);
    auto input = op->get_next_task_input_data();
    if (!input) { break; }
    run_task_inline(*op, *input, *fx.gpu, fx.stream_ref(), output);
  }
  CHECK(output.num_chunks() > 3);
  CHECK(repo.total_size() == 0);

  auto const expected = expected_full_sort(runs, ascending_key());
  auto const merged   = output.partition_table(0);
  REQUIRE(merged->num_rows() == expected->num_rows());
  REQUIRE(tables_equal(merged->view(), expected->view()));
}

// ---------------------------------------------------------------------------
// 4. OOM in execute
// ---------------------------------------------------------------------------

TEST_CASE("merge sort task that runs out of memory is retried with smaller windows",
          "[merge_sort_faults]")
{
  if (!has_gpu()) { SKIP("No GPU available"); }
  constexpr std::size_t window_rows  = 8192;
  constexpr std::size_t output_bytes = 32 * kMiB;
  constexpr std::size_t rows_per_run = 650'000;  // 4 runs x 16 bytes: ~39.7 MiB, two chunks
  constexpr std::size_t round_bytes  = window_rows * 16;
  constexpr std::size_t free_room    = 4 * kMiB;
  constexpr std::size_t oom_attempts = 2;
  // Without the in-place reservation every run is charged from the start, so the first retry
  // shrinks (with it, the first retry charges the runs planned in place: see the tests below).
  oom_scenario s(rows_per_run,
                 {.mode           = sirius::sort_merge_mode::windowed,
                  .window_rows    = window_rows,
                  .output_bytes   = output_bytes,
                  .disabled_rules = kNoInPlaceReservation});
  scheduler_fixture scheduler(s.fx);

  // The first task completes untouched, so the faulted one starts from cursors inside the runs.
  auto first = s.op->get_next_task_input_data();
  REQUIRE(as_windowed(first).final_pass());
  REQUIRE(scheduler.run(s.make_probe(0, 0), std::move(first)));
  REQUIRE(s.output.num_chunks() == 1);
  // The partition keeps the merger of its first task, with the rows it buffered.
  REQUIRE(s.op->counters().mergers_built == 1);
  auto const refilled_by_first = s.op->counters().rounds.refill_rows;

  auto second         = s.op->get_next_task_input_data();
  auto const& input   = as_windowed(second);
  auto const snapshot = input.cursors();
  REQUIRE(input.first_chunk() == 1);
  REQUIRE(input.config().window_rows == window_rows);
  REQUIRE(input.config().output_target_bytes == output_bytes);
  REQUIRE(std::any_of(snapshot.begin(), snapshot.end(), [](auto& c) { return c.row > 0; }));

  // Two attempts run with only 4 MiB of the GPU space free: the merge starts, and fails once its
  // rounds of output have used that up.
  auto probe = s.make_probe(oom_attempts, free_room);
  REQUIRE(scheduler.run(probe, std::move(second)));
  REQUIRE_FALSE(scheduler.completion->has_error());

  auto const attempts = probe->observed();
  REQUIRE(attempts.size() == oom_attempts + 1);
  for (std::size_t i = 0; i < attempts.size(); ++i) {
    CAPTURE(i);
    auto const& attempt = attempts[i];
    CHECK(attempt.oom == (i < oom_attempts));
    CHECK(attempt.retry_count == i);
    // The input halved its windows, so the reservation floor was not raised.
    CHECK(attempt.retry_floor == 0);
    CHECK(attempt.config.window_rows == window_rows >> i);
    CHECK(attempt.config.output_target_bytes == std::max(output_bytes >> i, 16 * kMiB));
    // Every attempt starts from the cursors of the task, not from where a failed one got to.
    CHECK(same_cursors(attempt.cursors, snapshot));
    if (attempt.oom) {
      // The failure came after rounds of the merge had produced output, not at its first step.
      CHECK(attempt.usage_at_oom >= attempt.usage_before_merge + 2 * (round_bytes >> i));
    }
  }
  // The failed attempts emitted nothing: one chunk per completed task.
  REQUIRE(s.output.num_chunks() == 2);
  // The first attempt continued the kept merger, which its failure destroyed; each retry built
  // its own, for its smaller windows (both counted in mergers_built); only the attempt that
  // completed counts as a windowed task and keeps its merger.
  auto const after_retries = s.op->counters();
  CHECK(after_retries.mergers_built == 1 + oom_attempts);
  CHECK(after_retries.windowed_tasks == 2);
  // The retry read again what the destroyed merger had buffered.
  CHECK(after_retries.rounds.refill_rows > refilled_by_first);

  s.finish(scheduler);
  REQUIRE_FALSE(scheduler.completion->has_error());
  CHECK(s.repo.total_size() == 0);
  // A task after the retry runs with the partition's own sizes again, so it builds one more
  // merger, which then serves the rest of the partition.
  auto const done = s.op->counters();
  CHECK(done.mergers_built <= 2 + oom_attempts);
  CHECK(done.windowed_tasks == s.output.num_chunks());
  CHECK(done.rounds.rows_out == 4 * rows_per_run);
  s.require_exact_output();
}

TEST_CASE("merge sort task that planned runs in place reserves for every run when it is retried",
          "[merge_sort_faults][oom_reschedule]")
{
  if (!has_gpu()) { SKIP("No GPU available"); }
  constexpr std::size_t window_rows  = 8192;
  constexpr std::size_t output_bytes = 32 * kMiB;
  constexpr std::size_t rows_per_run = 650'000;
  // Two of the four runs are on the GPU: the task plans to slice them in place.
  oom_scenario s(rows_per_run,
                 {.mode         = sirius::sort_merge_mode::windowed,
                  .window_rows  = window_rows,
                  .output_bytes = output_bytes});
  scheduler_fixture scheduler(s.fx);

  auto first          = s.op->get_next_task_input_data();
  auto const& input   = as_windowed(first);
  auto const snapshot = input.cursors();
  REQUIRE(input.gpu_runs() == 2);
  // One of the two is the spare: three runs are charged, the fourth is not.
  auto const planned = input.get_estimated_size_in_bytes();
  REQUIRE(planned == merge::estimate_task_bytes(4, 1, window_rows, 16, 8, output_bytes, 0, 2, 0));

  // Three attempts are starved. The first retry keeps the sizes and charges every run; only the
  // ones after it shrink.
  constexpr std::size_t oom_attempts = 3;
  auto probe                         = s.make_probe(oom_attempts, 4 * kMiB);
  REQUIRE(scheduler.run(probe, std::move(first)));
  REQUIRE_FALSE(scheduler.completion->has_error());

  auto const attempts = probe->observed();
  REQUIRE(attempts.size() == oom_attempts + 1);
  const std::vector<std::size_t> expected_windows{
    window_rows, window_rows, window_rows / 2, window_rows / 4};
  for (std::size_t i = 0; i < attempts.size(); ++i) {
    CAPTURE(i);
    CHECK(attempts[i].oom == (i < oom_attempts));
    CHECK(attempts[i].retry_count == i);
    CHECK(attempts[i].config.window_rows == expected_windows[i]);
    // The input changed its own estimate each time, so the reservation floor was not raised.
    CHECK(attempts[i].retry_floor == 0);
    CHECK(same_cursors(attempts[i].cursors, snapshot));
  }
  auto const counters = s.op->counters();
  CHECK(counters.recharges == 1);
  CHECK(counters.shrinks == 2);
  CHECK(counters.windowed_tasks == 1);
  CHECK(s.output.num_chunks() == 1);

  s.finish(scheduler);
  REQUIRE_FALSE(scheduler.completion->has_error());
  CHECK(s.repo.total_size() == 0);
  CHECK(s.op->counters().rounds.rows_out == 4 * rows_per_run);
  CHECK(s.op->counters().recharges == 1);
  s.require_exact_output();
}

TEST_CASE("merge sort task completes when the runs it planned in place are spilled before it runs",
          "[merge_sort_faults][oom_reschedule]")
{
  if (!has_gpu()) { SKIP("No GPU available"); }
  fault_fixture fx;
  cucascade::shared_data_repository repo;
  std::vector<test_run> runs;
  for (std::size_t i = 0; i < 4; ++i) {
    runs.push_back(add_sorted_run(
      repo,
      *fx.gpu,
      random_rows(
        40000, 100000, static_cast<std::int64_t>(i * 40000), static_cast<std::uint32_t>(71 + i))
        ->view()));
  }
  auto op = make_merge(
    repo,
    {.mode = sirius::sort_merge_mode::windowed, .window_rows = 2048, .output_bytes = 256 * 1024});
  merge_output output;

  // Planned with every run on the GPU: no window buffer but the spare run's is reserved.
  auto first        = op->get_next_task_input_data();
  auto const& input = as_windowed(first);
  REQUIRE(input.gpu_runs() == 4);
  REQUIRE(input.get_estimated_size_in_bytes() ==
          merge::estimate_task_bytes(4, 3, 2048, 16, 8, 256 * 1024, 0, 2, 0));
  REQUIRE(input.get_estimated_size_in_bytes() <
          merge::estimate_task_bytes(4, 0, 2048, 16, 8, 256 * 1024, 0, 2, 0));

  // Before the task locks them, three of the four are spilled: two to the host, one to disk.
  convert_unlocked_batch<cucascade::host_data_representation>(fx, *runs[0].batches[0], fx.host);
  convert_unlocked_batch<cucascade::host_data_representation>(fx, *runs[2].batches[0], fx.host);
  convert_unlocked_batch<cucascade::host_data_representation>(fx, *runs[3].batches[0], fx.host);
  convert_unlocked_batch<cucascade::disk_data_representation>(fx, *runs[3].batches[0], fx.disk);

  // The task reads them through window buffers it did not reserve; the space has the room.
  run_task_inline(*op, *first, *fx.gpu, fx.stream_ref(), output);
  REQUIRE(output.num_chunks() == 1);
  auto const after_first = op->counters();
  CHECK(after_first.rounds.refill_rows > 0);
  CHECK(after_first.rounds.refill_bytes_host > 0);
  CHECK(after_first.rounds.refill_bytes_disk > 0);
  CHECK(after_first.rounds.fallback_conversions == 0);
  CHECK(after_first.recharges == 0);

  // The next task is planned from what the runs are now: one in place, three buffered.
  auto second = op->get_next_task_input_data();
  REQUIRE(as_windowed(second).gpu_runs() == 1);
  // While that task waits, the last GPU run is spilled too, and a spilled one comes back.
  convert_unlocked_batch<cucascade::host_data_representation>(fx, *runs[1].batches[0], fx.host);
  convert_unlocked_batch<cucascade::gpu_table_representation>(fx, *runs[0].batches[0], fx.gpu);
  run_task_inline(*op, *second, *fx.gpu, fx.stream_ref(), output);

  for (std::size_t task = 0;; ++task) {
    REQUIRE(task < 1000);
    auto next = op->get_next_task_input_data();
    if (!next) { break; }
    // Keep moving a run between two tasks, in both directions.
    auto& moving = *runs[task % 4].batches[0];
    if (auto mut = moving.try_to_mutable(); mut.has_value()) {
      if (mut->get_current_tier() == Tier::GPU) {
        mut->convert_to<cucascade::host_data_representation>(
          sirius::converter_registry::get(), fx.host, fx.stream_ref());
      } else if (mut->get_current_tier() == Tier::HOST) {
        mut->convert_to<cucascade::gpu_table_representation>(
          sirius::converter_registry::get(), fx.gpu, fx.stream_ref());
      }
    }
    fx.stream.synchronize();
    run_task_inline(*op, *next, *fx.gpu, fx.stream_ref(), output);
  }
  CHECK(output.num_chunks() > 3);
  CHECK(repo.total_size() == 0);
  CHECK(op->counters().rounds.rows_out == 4 * 40000);

  auto const expected = expected_full_sort(runs, ascending_key());
  auto const merged   = output.partition_table(0);
  REQUIRE(merged->num_rows() == expected->num_rows());
  REQUIRE(tables_equal(merged->view(), expected->view()));
}

TEST_CASE("merge sort with in-place reservations stays exact while the downgrade executor spills",
          "[merge_sort_faults][oom_reschedule]")
{
  if (!has_gpu()) { SKIP("No GPU available"); }
  // Derived sizes (no explicit window): tasks plan their GPU runs in place while the sweep moves
  // runs between planning and execution. Seven runs under a fan-in of three, so that every
  // partition takes several tasks; with a derived window a partition of this size that fits
  // the fan-in is merged by one task, which leaves the sweep nothing to race.
  constexpr std::size_t num_partitions = 3;
  constexpr std::uint64_t fan_in       = 3;
  downgrade_race<intermediate_run_repository> race({
    .num_partitions = num_partitions,
    .runs_per_part  = 7,
    .rows_per_run   = 30000,
    .merge          = {.mode         = sirius::sort_merge_mode::windowed,
                       .output_bytes = 256 * 1024,
                       .max_fan_in   = fan_in},
    .workers        = 3,
  });

  race.run();

  INFO("merge error: " << race.error);
  REQUIRE(race.error.empty());
  CHECK(race.tasks_done.load() > num_partitions);
  CHECK(race.requests_during_merge.load() > 0);
  CHECK(race.repo->total_size() == 0);
  REQUIRE_FALSE(race.op->get_next_task_input_data());
  auto const counters = race.op->counters();
  CHECK(counters.windowed_partitions == num_partitions);
  // Seven runs at fan-in 3 are merged 3 + 3 + 3: two intermediate merges and the final pass.
  CHECK(counters.intermediate_tasks >= 2 * num_partitions);

  for (std::size_t p = 0; p < num_partitions; ++p) {
    CAPTURE(p);
    auto const merged = race.output.partition_table(p);
    auto const keys   = cudf::table_view{{merged->view().column(0)}};
    REQUIRE(cudf::is_sorted(keys, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}));
    std::vector<cudf::table_view> inputs;
    for (auto const& run : race.runs[p]) {
      inputs.push_back(run.rows->view());
    }
    auto const all      = cudf::concatenate(inputs);
    auto const expected = cudf::sort(all->view());
    auto const actual   = cudf::sort(merged->view());
    REQUIRE(actual->num_rows() == expected->num_rows());
    REQUIRE(tables_equal(actual->view(), expected->view()));
  }
}

// ---------------------------------------------------------------------------
// 5. OOM at the shrink floor
// ---------------------------------------------------------------------------

TEST_CASE("merge sort task at its shrink floor escalates the reservation floor and completes",
          "[merge_sort_faults]")
{
  if (!has_gpu()) { SKIP("No GPU available"); }
  // One halving away from the window floor, and already at the 16 MiB output floor.
  constexpr std::size_t window_rows  = 2 * merge::kShrinkWindowRowsFloor;
  constexpr std::size_t output_floor = 16 * kMiB;
  oom_scenario s(150'000,
                 {.mode           = sirius::sort_merge_mode::windowed,
                  .window_rows    = window_rows,
                  .output_bytes   = output_floor,
                  .disabled_rules = kNoInPlaceReservation});
  scheduler_fixture scheduler(s.fx);

  auto input = s.op->get_next_task_input_data();
  REQUIRE(as_windowed(input).config().window_rows == window_rows);
  auto const snapshot = as_windowed(input).cursors();
  auto probe          = s.make_probe(3, kMiB);
  REQUIRE(scheduler.run(probe, std::move(input)));
  REQUIRE_FALSE(scheduler.completion->has_error());

  auto const attempts = probe->observed();
  REQUIRE(attempts.size() == 4);
  for (std::size_t i = 0; i < attempts.size(); ++i) {
    CAPTURE(i);
    CHECK(attempts[i].oom == (i < 3));
    CHECK(attempts[i].retry_count == i);
    CHECK(attempts[i].config.output_target_bytes == output_floor);
    CHECK(attempts[i].config.window_rows == (i == 0 ? window_rows : merge::kShrinkWindowRowsFloor));
    CHECK(same_cursors(attempts[i].cursors, snapshot));
  }
  // The first OOM is answered by the last possible shrink (floor kept); the next two find the
  // input at its floors, so the reservation floor escalates as for any other task.
  CHECK(attempts[0].retry_floor == 0);
  CHECK(attempts[1].retry_floor == 0);
  CHECK(attempts[2].retry_floor >= 2 * kTaskReservation);
  CHECK(attempts[3].retry_floor >= 2 * attempts[2].retry_floor);

  s.finish(scheduler);
  REQUIRE_FALSE(scheduler.completion->has_error());
  CHECK(s.repo.total_size() == 0);
  s.require_exact_output();
}

TEST_CASE("merge sort task that keeps running out of memory fails at the retry limit",
          "[merge_sort_faults]")
{
  if (!has_gpu()) { SKIP("No GPU available"); }
  constexpr std::size_t retry_limit = 3;
  oom_scenario s(150'000,
                 {.mode           = sirius::sort_merge_mode::windowed,
                  .window_rows    = merge::kShrinkWindowRowsFloor,
                  .output_bytes   = 16 * kMiB,
                  .disabled_rules = kNoInPlaceReservation});
  scheduler_fixture scheduler(s.fx);
  auto injections                       = std::make_shared<sirius::op::scan::test_injections>();
  injections->gpu_task_retry_limit      = retry_limit;
  injections->gpu_task_retry_backoff_ms = 0;
  scheduler.completion->injections      = std::move(injections);

  auto input          = s.op->get_next_task_input_data();
  auto const snapshot = as_windowed(input).cursors();
  // Every attempt is starved, however large its reservation grows.
  auto probe         = s.make_probe(std::numeric_limits<std::size_t>::max(), kMiB);
  auto const started = std::chrono::steady_clock::now();
  REQUIRE_FALSE(scheduler.run(probe, std::move(input), std::chrono::seconds(120)));
  auto const elapsed = std::chrono::steady_clock::now() - started;

  // The query fails with the retry-limit error instead of retrying forever.
  REQUIRE(scheduler.completion->has_error());
  CHECK(elapsed < std::chrono::seconds(120));
  try {
    scheduler.completion->get_awaitable().get();
    FAIL("the retry limit must fail the query");
  } catch (std::exception const& e) {
    CHECK(std::string(e.what()).find("exceeded maximum retry limit") != std::string::npos);
  }
  sirius::test::retire_scheduler_query(scheduler.lifecycle,
                                       *scheduler.executor,
                                       sirius::make_query_id(0),
                                       false,
                                       scheduler.creator.get());

  auto const attempts = probe->observed();
  REQUIRE(attempts.size() == retry_limit + 1);
  std::size_t previous_floor = 0;
  for (std::size_t i = 0; i < attempts.size(); ++i) {
    CAPTURE(i);
    CHECK(attempts[i].oom);
    CHECK(attempts[i].config.window_rows == merge::kShrinkWindowRowsFloor);
    CHECK(attempts[i].config.output_target_bytes == 16 * kMiB);
    CHECK(same_cursors(attempts[i].cursors, snapshot));
    if (i > 0) { CHECK(attempts[i].retry_floor > previous_floor); }
    previous_floor = attempts[i].retry_floor;
  }
  // Nothing was emitted or consumed: the runs are all still in the repository, and the failed
  // task still owns the partition, so no second task can start on it.
  CHECK(s.output.num_chunks() == 0);
  CHECK(s.repo.total_size() == 4);
  CHECK_FALSE(s.op->get_next_task_input_data());
}
