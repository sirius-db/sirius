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

// A streamed RIGHT hash join (BUILD_PROBE), driven task by task as the task creator and the
// pipeline executor drive it: every probe row is matched or counted once and every build row
// comes out once, whichever task fails an allocation and runs again.

#include "data/sirius_converter_registry.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "operator_test_utils.hpp"
#include "utils/scan_resource_test_utils.hpp"
#include "utils/scoped_temp_directory.hpp"
#include "utils/test_physical_operator.hpp"

#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/error.hpp>

#include <catch.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_repository_manager.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <helper/type_conversions.hpp>
#include <op/sirius_physical_hash_join.hpp>
#include <pipeline/repository_wiring.hpp>
#include <pipeline/sirius_pipeline.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string_view>
#include <tuple>
#include <vector>

using namespace sirius::op;
using namespace cucascade::memory;
using sirius::pipeline::materialize_repository_wiring;
using sirius::pipeline::repository_wiring;
using sirius::pipeline::sirius_pipeline;
using sirius::pipeline::sirius_pipeline_build_state;
using sirius::test::operator_utils::copy_column_to_host;
using sirius::test::operator_utils::copy_validity_to_host;
using sirius::test::operator_utils::default_stream;

namespace {

using join_key   = std::optional<int32_t>;
using count_spec = sirius_physical_hash_join::build_count_spec;

/// One probe row: the join key and the counted value, either of which may be NULL.
struct probe_row {
  join_key key;
  std::optional<int32_t> value;
};

memory_space* gpu_space() { return sirius::test::operator_utils::get_default_gpu_space(); }

std::unique_ptr<cudf::column> int_column(std::vector<std::optional<int32_t>> const& rows,
                                         memory_space& space)
{
  auto const stream = default_stream();
  auto const mr     = space.get_default_allocator();
  std::vector<int32_t> values(rows.size());
  std::vector<bool> valid(rows.size());
  for (std::size_t i = 0; i < rows.size(); ++i) {
    values[i] = rows[i].value_or(0);
    valid[i]  = rows[i].has_value();
  }
  auto column = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                          static_cast<cudf::size_type>(rows.size()),
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          mr);
  if (!rows.empty()) {
    REQUIRE(cudaMemcpy(column->mutable_view().data<int32_t>(),
                       values.data(),
                       values.size() * sizeof(int32_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
  }
  if (std::ranges::find(valid, false) == valid.end()) { return column; }
  return sirius::test::operator_utils::with_nulls(std::move(column), valid, stream, mr);
}

std::shared_ptr<cucascade::data_batch> make_batch(
  std::vector<std::vector<std::optional<int32_t>>> const& columns, memory_space& space)
{
  std::vector<std::unique_ptr<cudf::column>> owned;
  for (auto const& column : columns) {
    owned.push_back(int_column(column, space));
  }
  return sirius::make_data_batch(std::make_unique<cudf::table>(std::move(owned)),
                                 space,
                                 default_stream(),
                                 sirius::telemetry::batch_telemetry_info{});
}

std::shared_ptr<cucascade::data_batch> probe_batch(std::vector<probe_row> const& rows,
                                                   memory_space& space)
{
  std::vector<std::optional<int32_t>> keys, values;
  for (auto const& row : rows) {
    keys.push_back(row.key);
    values.push_back(row.value);
  }
  return make_batch({keys, values}, space);
}

partition_sizing_input measured_build_sizing(uint64_t bytes)
{
  auto const rows = bytes / sizeof(int32_t);
  return {.total_bytes          = bytes,
          .is_build_side        = true,
          .build_foldable       = true,
          .combined_total_bytes = bytes,
          .total_rows           = rows,
          .measured_rows        = rows,
          .resident_bytes       = bytes};
}

class finished_stub_pipeline : public sirius_pipeline {
 public:
  using sirius_pipeline::sirius_pipeline;
  bool is_pipeline_finished() const override { return finished; }

  bool finished = false;
};

/// A RIGHT hash join that may stream, with its two ports wired to stub source pipelines. The probe
/// child is `{INTEGER key, INTEGER value}`, the build child `{INTEGER key}`.
struct right_join_harness {
  duckdb::unique_ptr<duckdb::LogicalComparisonJoin> logical_join;
  duckdb::unique_ptr<sirius_physical_hash_join> hash_join;

  sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  cucascade::shared_data_repository_manager repo_manager;
  std::vector<std::shared_ptr<sirius_pipeline>> pipelines;
  std::shared_ptr<finished_stub_pipeline> probe_src_pipeline;
  std::shared_ptr<finished_stub_pipeline> build_src_pipeline;
  std::shared_ptr<sirius_pipeline> dest_pipeline;
  test_physical_operator probe_sink, probe_op, build_sink, build_op, dest_sink;
};

std::unique_ptr<right_join_harness> make_harness(std::optional<count_spec> counts,
                                                 std::vector<int> gpus = {0})
{
  auto h             = std::make_unique<right_join_harness>();
  auto const integer = duckdb::LogicalType::INTEGER;
  h->logical_join    = duckdb::make_uniq<duckdb::LogicalComparisonJoin>(duckdb::JoinType::RIGHT);
  h->logical_join->types = {integer, integer, integer};

  auto probe_child = duckdb::make_uniq<test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{integer, integer}),
    0);
  auto build_child = duckdb::make_uniq<test_physical_operator>(
    SiriusPhysicalOperatorType::PROJECTION,
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{integer}),
    0);

  duckdb::vector<duckdb::JoinCondition> conditions;
  conditions.emplace_back(duckdb::make_uniq<duckdb::BoundReferenceExpression>(integer, 0),
                          duckdb::make_uniq<duckdb::BoundReferenceExpression>(integer, 0),
                          duckdb::ExpressionType::COMPARE_EQUAL);

  h->hash_join = duckdb::make_uniq<sirius_physical_hash_join>(
    *h->logical_join,
    std::move(probe_child),
    std::move(build_child),
    sirius::wrap_join_conditions(std::move(conditions)),
    duckdb::JoinType::RIGHT,
    duckdb::vector<duckdb::idx_t>{},
    duckdb::vector<duckdb::idx_t>{},
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{}),
    1000);
  h->hash_join->set_active_gpu_ids(std::move(gpus));
  h->hash_join->set_right_may_stream(true);
  if (counts) {
    h->hash_join->enable_build_counts(*counts,
                                      sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{
                                        integer, duckdb::LogicalType::BIGINT}));
  }

  auto build_stub = [&](sirius_physical_operator* sink,
                        const std::vector<sirius_physical_operator*>& operators,
                        std::size_t pipeline_id) {
    auto pipeline = std::make_shared<finished_stub_pipeline>(h->build_ctx);
    sirius_pipeline_build_state build_state;
    build_state.set_pipeline_sink(*pipeline, sink, /*pipeline_idx=*/0);
    for (auto* op : operators) {
      build_state.add_pipeline_operator(*pipeline, *op);
    }
    pipeline->set_pipeline_id(pipeline_id);
    h->pipelines.push_back(pipeline);
    return pipeline;
  };
  h->probe_src_pipeline = build_stub(&h->probe_sink, {&h->probe_op}, 0);
  h->build_src_pipeline = build_stub(&h->build_sink, {&h->build_op}, 1);
  {
    auto pipeline = std::make_shared<sirius_pipeline>(h->build_ctx);
    sirius_pipeline_build_state build_state;
    build_state.set_pipeline_sink(*pipeline, &h->dest_sink, /*pipeline_idx=*/0);
    build_state.add_pipeline_operator(*pipeline, *h->hash_join);
    pipeline->set_pipeline_id(2);
    h->pipelines.push_back(pipeline);
    h->dest_pipeline = pipeline;
  }

  std::vector<repository_wiring> wirings = {
    {std::string_view{"default"},
     MemoryBarrierType::PARTIAL,
     &h->probe_sink,
     h->probe_src_pipeline,
     h->dest_pipeline},
    {std::string_view{"build"},
     MemoryBarrierType::FULL,
     &h->build_sink,
     h->build_src_pipeline,
     h->dest_pipeline},
  };
  sirius::pipeline::assign_operator_ids(h->pipelines);
  materialize_repository_wiring(wirings, h->repo_manager);
  return h;
}

/// Sizes the join as the build PARTITION would: BUILD_PROBE, one partition per GPU.
void size_as_build_probe(right_join_harness& h, std::size_t partitions)
{
  auto const strategy = h.hash_join->get_partition_strategy(measured_build_sizing(64ULL << 20));
  REQUIRE(strategy.build_probe);
  REQUIRE_FALSE(strategy.broadcast);
  REQUIRE(static_cast<std::size_t>(strategy.num_partitions) == partitions);
  h.hash_join->set_placement(std::make_shared<const partition_placement>(strategy.placement));
}

/// Leaves the join STANDARD, as a build over its budgets does: one partition, pinned to a GPU, so
/// the join pairs batches and records its build matches (or counts) across tasks.
void size_as_standard(right_join_harness& h)
{
  REQUIRE_FALSE(h.hash_join->is_build_probe_mode());
  h.hash_join->set_placement(
    std::make_shared<const partition_placement>(partition_placement::round_robin(1, {0})));
  REQUIRE(h.hash_join->records_matches());
}

/// The tasks one task-creation request makes: as task_creator's worker, which asks for input
/// until the join has none.
std::vector<std::unique_ptr<operator_data>> create_tasks(right_join_harness& h)
{
  std::vector<std::unique_ptr<operator_data>> tasks;
  auto const hint = h.hash_join->get_next_task_hint();
  if (!hint || hint->hint != TaskCreationHint::READY) { return tasks; }
  while (!h.hash_join->all_ports_empty()) {
    auto input = h.hash_join->get_next_task_input_data();
    if (!input) { break; }
    if (dynamic_cast<pipelineable_operator_data&>(*input).get_data_batches().empty()) { break; }
    tasks.push_back(std::move(input));
  }
  return tasks;
}

/// Installs a counting resource as the current device resource; `fail_next(n)` makes the n-th
/// allocation from now throw `rmm::out_of_memory`, once.
struct failing_allocator {
  failing_allocator()
    : resource(gpu_space()->get_default_allocator(), default_stream()),
      previous(cudf::set_current_device_resource(
        ::cuda::mr::any_resource<::cuda::mr::device_accessible>{resource}))
  {
  }
  ~failing_allocator() { (void)cudf::set_current_device_resource(std::move(previous)); }

  void fail_next(std::size_t n) { resource.state->fail_at = resource.state->attempts + n; }
  void disarm() { resource.state->fail_at = std::numeric_limits<std::size_t>::max(); }

  sirius::test::tracked_scan_resource resource;
  ::cuda::mr::any_resource<::cuda::mr::device_accessible> previous;
};

/// How a task ended: at once, after an attempt that ran out of memory, or with an error the
/// executor does not retry (the query fails).
enum class task_end { clean, retried, failed };

/// Runs one task as the pipeline executor does: an attempt that throws `rmm::out_of_memory`
/// releases its batch locks, and the task runs again on the same input. Any other error fails the
/// query: libcudf reports a failed temporary allocation inside a CUB algorithm as a CUDA error.
std::pair<std::unique_ptr<operator_data>, task_end> run_task(right_join_harness& h,
                                                             operator_data& input,
                                                             failing_allocator* allocator,
                                                             std::optional<std::size_t> fail_at)
{
  auto const stream = default_stream();
  input.prepare_for_processing(gpu_space(), stream);
  if (allocator == nullptr || !fail_at) {
    return {h.hash_join->execute(input, stream), task_end::clean};
  }
  allocator->fail_next(*fail_at);
  try {
    auto output = h.hash_join->execute(input, stream);
    allocator->disarm();
    return {std::move(output), task_end::clean};
  } catch (rmm::out_of_memory const&) {
    allocator->disarm();
  } catch (cudf::cuda_error const&) {
    allocator->disarm();
    return {nullptr, task_end::failed};
  }
  stream.sync();
  dynamic_cast<pipelineable_operator_data&>(input).remove_read_only_lock();
  input.prepare_for_processing(gpu_space(), stream);
  return {h.hash_join->execute(input, stream), task_end::retried};
}

std::vector<std::optional<int32_t>> host_ints(cudf::column_view const& column)
{
  auto const values = copy_column_to_host<int32_t>(column);
  auto const valid  = copy_validity_to_host(column);
  std::vector<std::optional<int32_t>> out(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    if (valid[i]) { out[i] = values[i]; }
  }
  return out;
}

/// The rows of a join's outputs: `[key, count]` rows of a counting join, else
/// `[probe key, probe value, build key]`.
struct collected {
  std::vector<std::pair<join_key, int64_t>> counts;
  std::vector<std::tuple<join_key, std::optional<int32_t>, join_key>> rows;

  void add(operator_data const& output, bool counting)
  {
    default_stream().sync();
    for (auto const& batch :
         dynamic_cast<pipelineable_operator_data const&>(output).get_data_batches()) {
      auto const view = sirius::get_cudf_table_view(*batch);
      if (counting) {
        REQUIRE(view.num_columns() == 2);
        REQUIRE(view.column(1).type().id() == cudf::type_id::INT64);
        auto const keys   = host_ints(view.column(0));
        auto const values = copy_column_to_host<int64_t>(view.column(1));
        REQUIRE(view.column(1).null_count() == 0);
        for (std::size_t i = 0; i < keys.size(); ++i) {
          counts.emplace_back(keys[i], values[i]);
        }
      } else {
        REQUIRE(view.num_columns() == 3);
        auto const probe_keys   = host_ints(view.column(0));
        auto const probe_values = host_ints(view.column(1));
        auto const build_keys   = host_ints(view.column(2));
        for (std::size_t i = 0; i < build_keys.size(); ++i) {
          rows.emplace_back(probe_keys[i], probe_values[i], build_keys[i]);
        }
      }
    }
  }
};

/// What DuckDB returns for `SELECT b.key, COUNT(...) FROM probe RIGHT JOIN build ... GROUP BY 1`.
std::vector<std::pair<join_key, int64_t>> expected_counts(std::vector<join_key> const& build,
                                                          std::vector<probe_row> const& probe,
                                                          count_spec const& spec)
{
  std::map<join_key, int64_t> groups;
  for (auto const& key : build) {
    int64_t joined = 0, counted = 0;
    for (auto const& row : probe) {
      if (!key || !row.key || *row.key != *key) { continue; }
      ++joined;
      if (!spec.probe_value || row.value) { ++counted; }
    }
    // An unmatched build row joins one NULL-extended row, which COUNT(*) counts.
    groups[key] += joined == 0 ? spec.unmatched_fill : counted;
  }
  return {groups.begin(), groups.end()};
}

std::vector<std::tuple<join_key, std::optional<int32_t>, join_key>> expected_rows(
  std::vector<join_key> const& build, std::vector<probe_row> const& probe)
{
  std::vector<std::tuple<join_key, std::optional<int32_t>, join_key>> rows;
  for (auto const& key : build) {
    bool matched = false;
    for (auto const& row : probe) {
      if (!key || !row.key || *row.key != *key) { continue; }
      matched = true;
      rows.emplace_back(row.key, row.value, key);
    }
    if (!matched) { rows.emplace_back(std::nullopt, std::nullopt, key); }
  }
  std::ranges::sort(rows);
  return rows;
}

std::vector<probe_row> flatten(std::vector<std::vector<probe_row>> const& batches)
{
  std::vector<probe_row> rows;
  for (auto const& batch : batches) {
    rows.insert(rows.end(), batch.begin(), batch.end());
  }
  return rows;
}

void require_finished(right_join_harness& h)
{
  CHECK_FALSE(h.hash_join->get_next_task_hint().has_value());
  CHECK(h.hash_join->all_ports_empty());
  h.dest_pipeline->update_pipeline_status(false);
  CHECK(h.dest_pipeline->is_pipeline_finished());
}

std::vector<join_key> const k_build{1, 2, 2, 3, std::nullopt, std::nullopt, 5, 9, 9, 9};
std::vector<std::vector<probe_row>> const k_probe{
  {{2, 10}, {2, std::nullopt}, {3, std::nullopt}, {7, 11}, {std::nullopt, 12}},
  {{2, 13}, {9, 14}, {9, std::nullopt}, {42, 15}},
  {{1, std::nullopt}, {9, 16}, {std::nullopt, std::nullopt}, {2, 17}}};

/// Runs the join over one partition to its end and returns every output row, or nothing when the
/// injected failure was one that fails the query. Task number @p failing_task fails its
/// @p fail_at-th allocation once; @p ended reports how that task ended.
std::optional<collected> run_one_partition(std::optional<count_spec> const& counts,
                                           std::vector<join_key> const& build,
                                           std::vector<std::vector<probe_row>> const& probe,
                                           bool probe_finishes_first,
                                           std::optional<std::size_t> failing_task = std::nullopt,
                                           std::size_t fail_at                     = 0,
                                           task_end* ended                         = nullptr,
                                           bool standard                           = false)
{
  failing_allocator allocator;
  auto h      = make_harness(counts);
  auto& space = *gpu_space();
  if (standard) {
    size_as_standard(*h);
  } else {
    size_as_build_probe(*h, 1);
  }
  h->hash_join->push_data_batch_partitioned("build", make_batch({build}, space), 0);
  h->build_src_pipeline->finished = true;
  for (auto const& rows : probe) {
    h->hash_join->push_data_batch_partitioned("default", probe_batch(rows, space), 0);
  }
  h->probe_src_pipeline->finished = probe_finishes_first;

  collected out;
  std::size_t task_number = 0;
  auto const run_all      = [&] {
    for (auto tasks = create_tasks(*h); !tasks.empty(); tasks = create_tasks(*h)) {
      for (auto& task : tasks) {
        bool const fail_here = failing_task && *failing_task == task_number;
        auto [output, end] =
          run_task(*h, *task, &allocator, fail_here ? std::optional{fail_at} : std::nullopt);
        if (fail_here && ended != nullptr) { *ended = end; }
        if (end == task_end::failed) { return false; }
        ++task_number;
        out.add(*output, counts.has_value());
      }
    }
    return true;
  };
  if (!run_all()) { return std::nullopt; }
  if (!probe_finishes_first) {
    // The probe pipeline closes after the last probe task: its completion polls the join.
    h->probe_src_pipeline->finished = true;
    if (!run_all()) { return std::nullopt; }
  }
  require_finished(*h);
  std::ranges::sort(out.counts);
  std::ranges::sort(out.rows);
  return out;
}

}  // namespace

TEST_CASE(
  "hash_join streamed RIGHT: every probe row counts once and every build row comes out "
  "once",
  "[hash_join][streamed_right]")
{
  auto const spec = GENERATE(std::optional<count_spec>{count_spec{0, 1, 0}},
                             std::optional<count_spec>{count_spec{0, std::nullopt, 1}},
                             std::optional<count_spec>{});
  // Three probe batches; none (the build is never probed); batches without rows; an empty build.
  auto const [build, probe] =
    GENERATE(std::pair{k_build, k_probe},
             std::pair{k_build, std::vector<std::vector<probe_row>>{}},
             std::pair{k_build, std::vector<std::vector<probe_row>>{{}, {}}},
             std::pair{std::vector<join_key>{}, k_probe});
  // The probe pipeline closes before the last probe task ends, or after it.
  bool const probe_finishes_first = GENERATE(true, false);
  // BUILD_PROBE keeps the build's hash table; STANDARD pairs the build batch with the probe
  // batches (a counting join's build is one batch per partition) and emits in a last step.
  bool const standard = GENERATE(false, true);

  auto const out =
    run_one_partition(spec, build, probe, probe_finishes_first, std::nullopt, 0, nullptr, standard);
  REQUIRE(out.has_value());
  if (spec) {
    CHECK(out->counts == expected_counts(build, flatten(probe), *spec));
  } else {
    CHECK(out->rows == expected_rows(build, flatten(probe)));
  }
}

// One probe batch can reach the join in two tasks: both arms of a UNION ALL over one materialized
// CTE forward the same batch. Each task is a pair of the build, named by the id the executor
// gives the task, so the build's last step waits for both and is then issued. Named by the
// batch's id, the second task looked like a retry of the first and the last step never came.
TEST_CASE("hash_join streamed RIGHT: a probe batch delivered twice is two probe tasks",
          "[hash_join][streamed_right]")
{
  auto const spec =
    GENERATE(std::optional<count_spec>{count_spec{0, 1, 0}}, std::optional<count_spec>{});
  auto h      = make_harness(spec);
  auto& space = *gpu_space();
  size_as_build_probe(*h, 1);
  h->hash_join->push_data_batch_partitioned("build", make_batch({k_build}, space), 0);
  auto const probe = probe_batch(k_probe[0], space);
  h->hash_join->push_data_batch_partitioned("default", probe, 0);
  h->hash_join->push_data_batch_partitioned("default", probe, 0);
  h->build_src_pipeline->finished = true;
  h->probe_src_pipeline->finished = true;

  collected out;
  std::uint64_t task_id = 0;
  for (auto tasks = create_tasks(*h); !tasks.empty(); tasks = create_tasks(*h)) {
    for (auto& task : tasks) {
      task->set_delivery({.original_task_id = ++task_id, .retry_count = 0});
      out.add(*run_task(*h, *task, nullptr, std::nullopt).first, spec.has_value());
    }
  }
  // The build with the first delivery, the second delivery, the last step.
  CHECK(task_id == 3);
  require_finished(*h);
  auto const delivered = flatten({k_probe[0], k_probe[0]});
  if (spec) {
    std::ranges::sort(out.counts);
    CHECK(out.counts == expected_counts(k_build, delivered, *spec));
  } else {
    std::ranges::sort(out.rows);
    CHECK(out.rows == expected_rows(k_build, delivered));
  }
}

// A partition that received no build batch keeps no rows and is torn down once the build side
// has finished. With every partition torn down and the probe side still delivering, the join
// waits for the probe side, whose batches it drops, and is complete once that has finished.
TEST_CASE("hash_join streamed RIGHT: a join with no build batch waits for its probe side",
          "[hash_join][streamed_right]")
{
  auto h      = make_harness(std::nullopt);
  auto& space = *gpu_space();
  size_as_build_probe(*h, 1);
  h->build_src_pipeline->finished = true;

  auto const waiting = h->hash_join->get_next_task_hint();
  REQUIRE(waiting.has_value());
  CHECK(waiting->hint == TaskCreationHint::WAITING_FOR_INPUT_DATA);
  CHECK(waiting->producer == &h->probe_op);

  h->hash_join->push_data_batch_partitioned("default", probe_batch(k_probe[0], space), 0);
  CHECK(create_tasks(*h).empty());
  h->probe_src_pipeline->finished = true;
  require_finished(*h);
}

TEST_CASE("hash_join streamed RIGHT: the emit task waits for every probe task of its partition",
          "[hash_join][streamed_right]")
{
  auto const spec = count_spec{0, 1, 0};
  auto h          = make_harness(spec);
  auto& space     = *gpu_space();
  size_as_build_probe(*h, 1);
  h->hash_join->push_data_batch_partitioned("build", make_batch({k_build}, space), 0);
  for (auto const& rows : k_probe) {
    h->hash_join->push_data_batch_partitioned("default", probe_batch(rows, space), 0);
  }
  h->build_src_pipeline->finished = true;
  h->probe_src_pipeline->finished = true;

  collected out;
  auto const run = [&](std::unique_ptr<operator_data>& task) {
    out.add(*run_task(*h, *task, nullptr, std::nullopt).first, true);
  };
  auto build_task = create_tasks(*h);
  REQUIRE(build_task.size() == 1);
  // Nothing more while the build is in flight, then the two remaining probe batches.
  CHECK(create_tasks(*h).empty());
  run(build_task[0]);
  auto probe_tasks = create_tasks(*h);
  REQUIRE(probe_tasks.size() == 2);
  run(probe_tasks[0]);
  // The probe side is closed and drained, but one probe task has not counted yet.
  CHECK(create_tasks(*h).empty());
  CHECK(out.counts.empty());
  run(probe_tasks[1]);
  auto emit_task = create_tasks(*h);
  REQUIRE(emit_task.size() == 1);
  run(emit_task[0]);
  require_finished(*h);
  std::ranges::sort(out.counts);
  CHECK(out.counts == expected_counts(k_build, flatten(k_probe), spec));
}

TEST_CASE(
  "hash_join streamed RIGHT: a task that fails any one allocation and runs again changes "
  "nothing",
  "[hash_join][streamed_right]")
{
  // BUILD_PROBE tasks in order: the build with the first probe batch, two probe batches, the emit
  // task; or, with no probe batch, the emit task of a never-probed build. STANDARD: one pair task
  // with the three probe batches, then the build batch's last step; or one task for a build with
  // no probe batch.
  bool const standard     = GENERATE(false, true);
  bool const never_probed = GENERATE(false, true);
  auto const probe        = never_probed ? std::vector<std::vector<probe_row>>{} : k_probe;
  auto const tasks        = never_probed ? std::size_t{1} : (standard ? 2 : std::size_t{4});
  auto const spec         = GENERATE(std::optional<count_spec>{count_spec{0, 1, 0}},
                             std::optional<count_spec>{count_spec{0, std::nullopt, 1}},
                             std::optional<count_spec>{});

  for (std::size_t task = 0; task < tasks; ++task) {
    std::size_t retried = 0;
    for (std::size_t fail_at = 0;; ++fail_at) {
      auto ended = task_end::clean;
      auto const out =
        run_one_partition(spec, k_build, probe, true, task, fail_at, &ended, standard);
      INFO("standard " << standard << ", task " << task << ", allocation " << fail_at);
      // Every allocation failure of a task is one the executor retries: none ends the query.
      REQUIRE(ended != task_end::failed);
      REQUIRE(out.has_value());
      if (spec) {
        REQUIRE(out->counts == expected_counts(k_build, flatten(probe), *spec));
      } else {
        REQUIRE(out->rows == expected_rows(k_build, flatten(probe)));
      }
      // The task made fewer allocations than fail_at: every one of them has failed once.
      if (ended == task_end::clean) { break; }
      ++retried;
    }
    CHECK(retried > 0);
  }
}

TEST_CASE(
  "hash_join streamed RIGHT: a STANDARD counting join adds the counts of every pair task of its "
  "build batch",
  "[hash_join][streamed_right]")
{
  // Each probe batch arrives after the last pair task ran, so each one gets a pair task of its
  // own, and the build batch's counts collect all three before its last step.
  auto const spec = GENERATE(count_spec{0, 1, 0}, count_spec{0, std::nullopt, 1});
  auto h          = make_harness(spec);
  auto& space     = *gpu_space();
  size_as_standard(*h);
  h->hash_join->push_data_batch_partitioned("build", make_batch({k_build}, space), 0);
  h->build_src_pipeline->finished = true;

  collected out;
  std::size_t pair_tasks = 0;
  for (auto const& rows : k_probe) {
    h->hash_join->push_data_batch_partitioned("default", probe_batch(rows, space), 0);
    auto tasks = create_tasks(*h);
    REQUIRE(tasks.size() == 1);
    out.add(*run_task(*h, *tasks[0], nullptr, std::nullopt).first, true);
    ++pair_tasks;
    // A pair returns no row: the counts are not final before the probe side ends.
    CHECK(out.counts.empty());
  }
  CHECK(pair_tasks == k_probe.size());
  h->probe_src_pipeline->finished = true;
  auto last_step                  = create_tasks(*h);
  REQUIRE(last_step.size() == 1);
  out.add(*run_task(*h, *last_step[0], nullptr, std::nullopt).first, true);
  require_finished(*h);
  std::ranges::sort(out.counts);
  CHECK(out.counts == expected_counts(k_build, flatten(k_probe), spec));
}

TEST_CASE("hash_join streamed RIGHT: two partitions, each key counted in its own",
          "[hash_join][streamed_right]")
{
  auto const spec = GENERATE(count_spec{0, 1, 0}, count_spec{0, std::nullopt, 1});
  auto h          = make_harness(spec, {0, 7});
  auto& space     = *gpu_space();
  size_as_build_probe(*h, 2);

  // Odd keys in partition 0, even keys and NULLs in partition 1: a hash partition keeps equal
  // keys together.
  std::vector<join_key> const build0{1, 3, 3, 5};
  std::vector<join_key> const build1{2, 2, std::nullopt, 8};
  std::vector<probe_row> const probe0{{3, 1}, {3, std::nullopt}, {7, 2}};
  std::vector<probe_row> const probe1{{2, 3}, {std::nullopt, 4}, {6, 5}};

  collected out;
  auto const run = [&](std::unique_ptr<operator_data>& task) {
    out.add(*run_task(*h, *task, nullptr, std::nullopt).first, true);
  };

  h->hash_join->push_data_batch_partitioned("build", make_batch({build0}, space), 0);
  h->hash_join->push_data_batch_partitioned("build", make_batch({build1}, space), 1);
  h->build_src_pipeline->finished = true;
  h->hash_join->push_data_batch_partitioned("default", probe_batch(probe0, space), 0);

  // Partition 0's build task is created, and has not run when the probe side closes with a batch
  // for partition 1.
  auto first = create_tasks(*h);
  REQUIRE(first.size() == 1);
  h->hash_join->push_data_batch_partitioned("default", probe_batch(probe1, space), 1);
  h->probe_src_pipeline->finished = true;

  // The hint claims partition 1's build while partition 0's task is in flight, and that task
  // ends before the creator asks for input: partition 0 can emit by then.
  auto hint = h->hash_join->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::READY);
  run(first[0]);

  SECTION("a request that asks until the join has no input")
  {
    // The creator's worker: the claimed build of partition 1 comes out of this request. Partition
    // 0's record is closed by the next hint, which its last step follows.
    std::vector<std::unique_ptr<operator_data>> tasks;
    while (auto input = h->hash_join->get_next_task_input_data()) {
      tasks.push_back(std::move(input));
    }
    REQUIRE(tasks.size() == 1);
    for (auto& task : tasks) {
      run(task);
    }
    for (auto more = create_tasks(*h); !more.empty(); more = create_tasks(*h)) {
      for (auto& task : more) {
        run(task);
      }
    }
  }
  SECTION("a request that stops after one task")
  {
    // A lookahead request. Both inputs are closed and no task is in flight between two hints, so
    // a hint that waits for input would wait forever: the claimed build has to come out.
    while (hint) {
      REQUIRE(hint->hint == TaskCreationHint::READY);
      auto input = h->hash_join->get_next_task_input_data();
      REQUIRE(input != nullptr);
      run(input);
      hint = h->hash_join->get_next_task_hint();
    }
  }
  require_finished(*h);

  auto want        = expected_counts(build0, probe0, spec);
  auto const want1 = expected_counts(build1, probe1, spec);
  want.insert(want.end(), want1.begin(), want1.end());
  std::ranges::sort(want);
  std::ranges::sort(out.counts);
  CHECK(out.counts == want);
}

TEST_CASE("hash_join streamed RIGHT: a partition's build is claimed before another's emit task",
          "[hash_join][streamed_right]")
{
  auto const spec = GENERATE(count_spec{0, 1, 0}, count_spec{0, std::nullopt, 1});
  auto h          = make_harness(spec, {0, 7});
  auto& space     = *gpu_space();
  size_as_build_probe(*h, 2);

  std::vector<join_key> const build0{1, 3, 3, 5};
  std::vector<join_key> const build1{2, 2, std::nullopt, 8};
  std::vector<probe_row> const probe0{{3, 1}, {3, std::nullopt}, {7, 2}};
  std::vector<probe_row> const probe1{{2, 3}, {std::nullopt, 4}, {6, 5}};

  collected out;
  auto const run = [&](std::unique_ptr<operator_data>& task) {
    out.add(*run_task(*h, *task, nullptr, std::nullopt).first, true);
  };

  h->hash_join->push_data_batch_partitioned("build", make_batch({build0}, space), 0);
  h->hash_join->push_data_batch_partitioned("build", make_batch({build1}, space), 1);
  h->build_src_pipeline->finished = true;
  h->hash_join->push_data_batch_partitioned("default", probe_batch(probe0, space), 0);

  auto first = create_tasks(*h);
  REQUIRE(first.size() == 1);
  h->hash_join->push_data_batch_partitioned("default", probe_batch(probe1, space), 1);
  h->probe_src_pipeline->finished = true;

  // Partition 0's task ends before the join is asked again. Partition 0 can emit by then, and
  // partition 1 has its build still to start. Both inputs are closed and no task is in flight,
  // so nothing asks the join again after this request: a hint that reports the emit task without
  // claiming the build leaves partition 1 waiting forever.
  run(first[0]);
  auto const hint = h->hash_join->get_next_task_hint();
  REQUIRE(hint.has_value());
  REQUIRE(hint->hint == TaskCreationHint::READY);
  std::vector<std::unique_ptr<operator_data>> tasks;
  while (auto input = h->hash_join->get_next_task_input_data()) {
    tasks.push_back(std::move(input));
  }
  REQUIRE(tasks.size() == 2);
  for (auto& task : tasks) {
    run(task);
  }
  for (auto more = create_tasks(*h); !more.empty(); more = create_tasks(*h)) {
    for (auto& task : more) {
      run(task);
    }
  }
  require_finished(*h);

  auto want        = expected_counts(build0, probe0, spec);
  auto const want1 = expected_counts(build1, probe1, spec);
  want.insert(want.end(), want1.begin(), want1.end());
  std::ranges::sort(want);
  std::ranges::sort(out.counts);
  CHECK(out.counts == want);
}

TEST_CASE("hash_join streamed RIGHT: a build attempt that runs out of memory keeps no hash table",
          "[hash_join][streamed_right]")
{
  auto const spec =
    GENERATE(std::optional<count_spec>{count_spec{0, 1, 0}}, std::optional<count_spec>{});

  // The join keeps its table in the build space. Track that allocator as well as cuDF temporaries.
  failing_allocator allocator;
  auto manager = sirius::test::operator_utils::initialize_memory_manager(
    1, {.gpu_resource_factory = [&](int, std::size_t) {
      return ::cuda::mr::any_device_resource{allocator.resource};
    }});
  auto& space = *manager->get_memory_space(Tier::GPU, 0);

  // The device bytes the join still holds after the first attempt of its build task, and whether
  // that attempt ran to its end. The attempt fails its fail_at-th allocation, if it gets that far.
  auto const held_after = [&](std::optional<std::size_t> fail_at) {
    auto h = make_harness(spec);
    size_as_build_probe(*h, 1);
    h->hash_join->push_data_batch_partitioned("build", make_batch({k_build}, space), 0);
    h->hash_join->push_data_batch_partitioned("default", probe_batch(k_probe[0], space), 0);
    h->build_src_pipeline->finished = true;
    h->probe_src_pipeline->finished = true;

    auto tasks = create_tasks(*h);
    REQUIRE(tasks.size() == 1);
    auto const stream = default_stream();
    tasks[0]->prepare_for_processing(&space, stream);
    auto const before = allocator.resource.state->live;
    if (fail_at) { allocator.fail_next(*fail_at); }
    bool ended = true;
    try {
      (void)h->hash_join->execute(*tasks[0], stream);
    } catch (rmm::out_of_memory const&) {
      ended = false;
    }
    allocator.disarm();
    stream.sync();
    return std::pair{allocator.resource.state->live - before, ended};
  };

  // A finished build keeps its hash table and one count or flag per build row.
  auto const [built, built_ended] = held_after(std::nullopt);
  REQUIRE(built_ended);
  REQUIRE(built > 0);
  for (std::size_t fail_at = 0;; ++fail_at) {
    auto const [held, ended] = held_after(fail_at);
    if (ended) { break; }
    INFO("allocation " << fail_at << ": " << held << " bytes held, " << built << " when built");
    // Nothing while the build has to run again, all of it once only the probe has to.
    CHECK((held == 0 || held == built));
  }
}

TEST_CASE("hash_join streamed RIGHT: a build that spilled before its emit task is created",
          "[hash_join][streamed_right]")
{
  auto const tier = GENERATE(Tier::HOST, Tier::DISK);
  auto const spec = GENERATE(std::optional<count_spec>{count_spec{0, std::nullopt, 1}},
                             std::optional<count_spec>{});
  // The id of a spill space names a NUMA node (-1: none known) or a disk, never a CUDA device.
  int const host_id = -1;
  int const disk_id = 5;
  sirius::test::scoped_temp_directory temporary;
  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(std::size_t{256} << 20)
    .set_per_numa_region_capacity(std::size_t{64} << 20)
    .use_gpu_id_as_host_id()
    .set_disk_mounting_point(disk_id, std::size_t{64} << 20, temporary.directory);
  auto configs = builder.build();
  for (auto& config : configs) {
    if (auto* host = std::get_if<host_memory_space_config>(&config)) { host->numa_id = host_id; }
  }
  sirius::memory::sirius_memory_reservation_manager manager(std::move(configs));
  sirius::test::operator_utils::ensure_converter_registry();
  auto* gpu  = manager.get_memory_space(Tier::GPU, 0);
  auto* host = manager.get_memory_space(Tier::HOST, host_id);
  REQUIRE(gpu != nullptr);
  REQUIRE(host != nullptr);

  // No probe batch arrives, so the build waits in the repository, where the downgrade executor
  // may spill it.
  auto build        = make_batch({k_build}, *gpu);
  auto const stream = default_stream();
  stream.sync();
  {
    auto& registry          = sirius::converter_registry::get();
    auto const spill_stream = gpu->acquire_stream();
    auto spilled            = build->to_mutable();
    spilled.convert_to<cucascade::host_data_representation>(registry, host, spill_stream);
    if (tier == Tier::DISK) {
      auto* disk = manager.get_memory_space(Tier::DISK, disk_id);
      REQUIRE(disk != nullptr);
      spilled.convert_to<cucascade::disk_data_representation>(registry, disk, spill_stream);
    }
  }
  REQUIRE(build->to_read_only().get_current_tier() == tier);

  auto h = make_harness(spec);
  size_as_build_probe(*h, 1);
  h->hash_join->push_data_batch_partitioned("build", std::move(build), 0);
  h->build_src_pipeline->finished = true;
  h->probe_src_pipeline->finished = true;

  auto tasks = create_tasks(*h);
  REQUIRE(tasks.size() == 1);
  tasks[0]->prepare_for_processing(gpu, stream);
  collected out;
  out.add(*h->hash_join->execute(*tasks[0], stream), spec.has_value());
  require_finished(*h);
  std::ranges::sort(out.counts);
  std::ranges::sort(out.rows);
  if (spec) {
    CHECK(out.counts == expected_counts(k_build, {}, *spec));
  } else {
    CHECK(out.rows == expected_rows(k_build, {}));
  }
}
