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

// EXCHANGE_SINK and EXCHANGE_SOURCE on every worker of one process, over a loopback fabric:
// hash, range, broadcast and gather routing, ordered gather, early arrivals, and failure.

#include "catch.hpp"
#include "creator/task_creator.hpp"
#include "data/data_repository_manager_registry.hpp"
#include "downgrade/downgrade_executor.hpp"
#include "exchange/all_gather.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/exchange_test_utils.hpp"
#include "exchange/local_channel_test_utils.hpp"
#include "exchange/local_exchange_runtime.hpp"
#include "exchange/loopback_workers.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "expression/ast/node.hpp"
#include "helper/type_conversions.hpp"
#include "op/partition/gpu_partition_impl.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "op/sirius_physical_gpu_values.hpp"
#include "op/sirius_physical_merge_sort.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_top_n_merge.hpp"
#include "op/sirius_physical_ungrouped_aggregate_merge.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "planner/distributed_plan.hpp"
#include "planner/query.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius/exception.hpp"
#include "utils/handoff_batch.hpp"
#include "utils/telemetry_utils.hpp"
#include "utils/test_physical_operator.hpp"

#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>

#include <rmm/device_buffer.hpp>

#include <cucascade/data/data_repository.hpp>
#include <duckdb.hpp>
#include <utils/parquet_fixture_utils.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace sirius::test::exchange_utils;
using sirius::exchange::exchange_service;
using sirius::exchange::stream_id;
using sirius::op::exchange_spec;
using sirius::op::pipelineable_operator_data;
using sirius::op::sirius_physical_exchange_sink;
using sirius::op::sirius_physical_exchange_source;
using mode = exchange_spec::mode;

constexpr int rows_per_batch = 2'000;

struct workers : loopback_workers {
  explicit workers(worker_t world,
                   loopback_hub::options opts                          = {},
                   cucascade::memory::memory_space* host               = env().host,
                   sirius::exchange::transport::options transport_opts = {})
    : loopback_workers(world, *env().gpu, host, opts, transport_opts)
  {
  }
};

duckdb::vector<sirius::logical_type> key_value_types()
{
  return sirius::from_duckdb_vec(
    duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::BIGINT, duckdb::LogicalType::INTEGER});
}

/// Worker @p worker's batch @p i: keys worker * 1e6 + i * rows_per_batch + [0, rows), value =
/// worker.
std::shared_ptr<cucascade::data_batch> key_value_batch(worker_t worker,
                                                       int i,
                                                       int count = rows_per_batch)
{
  std::vector<std::int64_t> keys(count);
  std::vector<std::int32_t> values(count, static_cast<std::int32_t>(worker));
  for (int k = 0; k < count; ++k) {
    keys[k] = std::int64_t{worker} * 1'000'000 + i * rows_per_batch + k;
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys));
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT32}, values));
  return gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
}

std::vector<std::int64_t> keys_of(cucascade::data_batch& batch)
{
  auto ro = batch.to_read_only();
  REQUIRE(ro.get_current_tier() == Tier::GPU);
  if (cudaEvent_t writer = ro.get_writer_event()) { cudaEventSynchronize(writer); }
  return utils::copy_column_to_host<std::int64_t>(sirius::get_cudf_table_view(ro).column(0));
}

/// Sinks @p batch as one task's output, at @p position when given.
void sink_batch(sirius_physical_exchange_sink& sink,
                std::shared_ptr<cucascade::data_batch> batch,
                std::optional<std::size_t> position = std::nullopt)
{
  pipelineable_operator_data data{std::vector<std::shared_ptr<cucascade::data_batch>>{batch},
                                  position};
  auto const routed = sink.execute(data, utils::default_stream());
  sink.sink(*routed, utils::default_stream());
}

/// Drains @p source until its stream ends; @return each task's keys, in task order.
std::vector<std::vector<std::int64_t>> drain(sirius_physical_exchange_source& source)
{
  std::vector<std::vector<std::int64_t>> tasks;
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{60};
  while (!source.all_ports_empty()) {
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    auto data = source.get_next_task_input_data();
    if (!data) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
      continue;
    }
    std::vector<std::int64_t> keys;
    for (auto const& batch : dynamic_cast<pipelineable_operator_data&>(*data).get_data_batches()) {
      auto k = keys_of(*batch);
      keys.insert(keys.end(), k.begin(), k.end());
    }
    tasks.push_back(std::move(keys));
  }
  return tasks;
}

std::vector<std::int64_t> flat(std::vector<std::vector<std::int64_t>> const& tasks)
{
  std::vector<std::int64_t> out;
  for (auto const& t : tasks) {
    out.insert(out.end(), t.begin(), t.end());
  }
  return out;
}

/// Every worker sinks @p batches batches through an EXCHANGE_SINK of @p spec on @p stream, then
/// ends; returns each worker's source, built first unless @p sources_late. With @p ordered, each
/// source returns its senders' batches in worker order instead of arrival order.
std::vector<std::unique_ptr<sirius_physical_exchange_source>> exchange_all(
  workers& c, stream_id stream, exchange_spec spec, int batches, bool ordered, bool sources_late)
{
  auto const world = c.world();
  std::vector<std::unique_ptr<sirius_physical_exchange_source>> sources(world);
  auto const make_sources = [&] {
    for (worker_t r = 0; r < world; ++r) {
      std::set<worker_t> senders;
      if (spec.routing != mode::gather || r == spec.target) {
        for (worker_t s = 0; s < world; ++s) {
          senders.insert(s);
        }
      }
      sources[r] = std::make_unique<sirius_physical_exchange_source>(
        key_value_types(), 0, c.all[r].service, stream, senders, ordered);
    }
  };
  if (!sources_late) { make_sources(); }
  // Highest worker first, so arrival order is not worker order.
  for (worker_t r = world; r-- > 0;) {
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[r].service, stream, spec);
    if (spec.routing == mode::range) {
      // Boundaries 1.5e6 and 2e6 + 100: worker 1 holds [1.5e6, 2e6 + 100), so worker 2's first 100
      // keys land on worker 1, and the boundary key itself on the higher worker.
      std::vector<std::unique_ptr<cudf::column>> cols;
      cols.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64},
                                    std::vector<std::int64_t>{1'500'000, 2'000'100}));
      auto layout = std::make_shared<sirius::op::sort_range_layout>();
      layout->set_exchange_boundaries(std::make_shared<cudf::table>(std::move(cols)));
      sink.set_range_layout(std::move(layout));
    }
    for (int i = 0; i < batches; ++i) {
      sink_batch(sink, key_value_batch(r, i));
    }
    sink.finalize_operator();
  }
  if (sources_late) { make_sources(); }
  return sources;
}

std::vector<std::int64_t> all_keys(worker_t world, int batches)
{
  std::vector<std::int64_t> keys;
  for (worker_t r = 0; r < world; ++r) {
    for (int i = 0; i < batches; ++i) {
      for (int k = 0; k < rows_per_batch; ++k) {
        keys.push_back(std::int64_t{r} * 1'000'000 + i * rows_per_batch + k);
      }
    }
  }
  return keys;
}

using key_value_rows = std::vector<std::pair<std::int64_t, std::int32_t>>;

/// DuckDB's rows for @p sql, which selects a BIGINT and an INTEGER.
key_value_rows duckdb_rows(duckdb::Connection& con, std::string const& sql)
{
  auto result = con.Query(sql);
  INFO(sql);
  REQUIRE_FALSE(result->HasError());
  key_value_rows rows;
  while (auto chunk = result->Fetch()) {
    if (chunk->size() == 0) { break; }
    for (duckdb::idx_t i = 0; i < chunk->size(); ++i) {
      rows.emplace_back(chunk->GetValue(0, i).GetValue<std::int64_t>(),
                        chunk->GetValue(1, i).GetValue<std::int32_t>());
    }
  }
  return rows;
}

/// @p rows on the GPU, sorted by key there, as a worker's sort leaves one of its partitions.
std::shared_ptr<cucascade::data_batch> sorted_batch(key_value_rows const& rows)
{
  std::vector<std::int64_t> keys;
  std::vector<std::int32_t> values;
  keys.reserve(rows.size());
  values.reserve(rows.size());
  for (auto const& [key, value] : rows) {
    keys.push_back(key);
    values.push_back(value);
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys));
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT32}, values));
  cudf::table const unsorted(std::move(columns));
  auto stream = utils::default_stream();
  auto sorted = cudf::sort_by_key(unsorted.view(),
                                  cudf::table_view({unsorted.view().column(0)}),
                                  {cudf::order::ASCENDING},
                                  {cudf::null_order::AFTER},
                                  stream,
                                  utils::get_resource_ref(*env().gpu));
  stream.sync();
  return gpu_batch(std::move(sorted));
}

/// The rows of @p batch, which is on the GPU.
key_value_rows rows_of(cucascade::data_batch& batch)
{
  auto ro = batch.to_read_only();
  REQUIRE(ro.get_current_tier() == Tier::GPU);
  if (cudaEvent_t writer = ro.get_writer_event()) { cudaEventSynchronize(writer); }
  auto const view   = sirius::get_cudf_table_view(ro);
  auto const keys   = utils::copy_column_to_host<std::int64_t>(view.column(0));
  auto const values = utils::copy_column_to_host<std::int32_t>(view.column(1));
  key_value_rows rows;
  rows.reserve(keys.size());
  for (std::size_t i = 0; i < keys.size(); ++i) {
    rows.emplace_back(keys[i], values[i]);
  }
  return rows;
}

struct stub_operator : sirius::op::sirius_physical_operator {
  using sirius_physical_operator::sirius_physical_operator;
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }
};

/// A task creator that only counts how often a source asks to be scheduled.
struct counting_creator final : sirius::creator::task_creator {
  using task_creator::task_creator;
  void schedule(sirius::op::sirius_physical_operator*) override { ++wakes; }
  std::atomic<int> wakes{0};
};

}  // namespace

TEST_CASE("hash exchange sends each row to the worker its hash names", "[exchange][operators]")
{
  workers c(3);
  int const batches = 2;
  exchange_spec spec;
  spec.key_columns = {0};
  auto sources     = exchange_all(c, 1, spec, batches, /*ordered=*/false, /*sources_late=*/false);

  // The same rows hashed by the same kernel and seed, in one process: the expected split.
  for (worker_t r = 0; r < c.world(); ++r) {
    auto got = flat(drain(*sources[r]));
    std::vector<std::int64_t> want;
    for (worker_t from = 0; from < c.world(); ++from) {
      for (int i = 0; i < batches; ++i) {
        auto batch = key_value_batch(from, i);
        auto parts = sirius::op::gpu_partition_impl::hash_partition(batch->to_read_only(),
                                                                    {0},
                                                                    {},
                                                                    static_cast<int>(c.world()),
                                                                    utils::default_stream(),
                                                                    *env().gpu,
                                                                    {},
                                                                    spec.hash_seed);
        auto k     = keys_of(*parts[r]);
        want.insert(want.end(), k.begin(), k.end());
      }
    }
    std::sort(got.begin(), got.end());
    std::sort(want.begin(), want.end());
    CHECK(!got.empty());
    CHECK(got == want);
  }
}

TEST_CASE("range exchange sends each row to the worker whose range holds it",
          "[exchange][operators]")
{
  workers c(3);
  exchange_spec spec;
  spec.routing         = mode::range;
  spec.key_columns     = {0};
  spec.column_order    = {cudf::order::ASCENDING};
  spec.null_precedence = {cudf::null_order::BEFORE};
  auto sources         = exchange_all(c, 2, spec, 2, false, false);
  std::vector<std::int64_t> const lo{0, 1'500'000, 2'000'100};
  std::vector<std::int64_t> const hi{1'500'000, 2'000'100, 3'000'000};
  std::vector<std::int64_t> all;
  for (worker_t r = 0; r < c.world(); ++r) {
    auto got = flat(drain(*sources[r]));
    for (auto const k : got) {
      CHECK((k >= lo[r] && k < hi[r]));
    }
    all.insert(all.end(), got.begin(), got.end());
  }
  std::sort(all.begin(), all.end());
  CHECK(all == all_keys(3, 2));
}

TEST_CASE("broadcast exchange sends every row to every worker, sources attached before or after",
          "[exchange][operators]")
{
  // Attached after: what arrived before a source existed is kept for it.
  bool const sources_late = GENERATE(false, true);
  workers c(3);
  exchange_spec spec;
  spec.routing = mode::broadcast;
  auto sources = exchange_all(c, 3, spec, 2, false, sources_late);
  auto want    = all_keys(3, 2);
  for (worker_t r = 0; r < c.world(); ++r) {
    auto got = flat(drain(*sources[r]));
    std::sort(got.begin(), got.end());
    CHECK(got == want);
  }
}

TEST_CASE("Exchange rejects sparse inputs before routing and omits empty hash destinations",
          "[exchange][exchange_producer][operators]")
{
  workers c(3);
  auto stream = env().gpu->acquire_stream();
  exchange_spec spec{.routing = mode::hash};
  spec.key_columns = {1};  // All rows of a batch have the same worker ID.
  sirius_physical_exchange_sink sink(key_value_types(), rows_per_batch, c.all[0].service, 31, spec);
  auto a = key_value_batch(0, 0), b = key_value_batch(1, 0);
  pipelineable_operator_data sparse{{a, nullptr, b}};
  std::vector<std::size_t> indices;
  sparse.visit_readers([&](std::size_t index, auto const&) {
    indices.push_back(index);
    return true;
  });
  CHECK(indices == std::vector<std::size_t>{0, 2});
  CHECK_THROWS_AS(sink.execute(sparse, stream), sirius::internal_exception);
  CHECK_FALSE(sink.empty_like_input());
  CHECK(a->get_read_only_count() == 0);
  CHECK(b->get_read_only_count() == 0);
  auto result = sink.execute(pipelineable_operator_data{{a}}, stream);
  stream.sync();
  auto const& batches = dynamic_cast<pipelineable_operator_data const&>(*result).get_data_batches();
  REQUIRE(batches.size() == 1);
  CHECK(keys_of(*batches.front()).size() == rows_per_batch);
}

TEST_CASE("Exchange seals borrowed projections once and preserves owned self delivery",
          "[exchange][exchange_producer][operators]")
{
  auto routing        = GENERATE(mode::gather, mode::broadcast, mode::hash);
  auto const count    = GENERATE(1, 2);
  auto const borrowed = GENERATE(true, false);
  auto const prepared = GENERATE(false, true);
  CAPTURE(routing, count, borrowed, prepared);
  workers c(count);
  auto stream = env().gpu->acquire_stream();
  exchange_spec spec{.routing = routing};
  if (routing == mode::hash) spec.key_columns = {0};
  spec.ordered = routing == mode::gather;
  sirius_physical_exchange_sink sink(key_value_types(), rows_per_batch, c.all[0].service, 32, spec);
  auto source         = key_value_batch(0, 0);
  auto const id       = source->get_batch_id();
  auto const* address = sirius::get_cudf_table_view(*source).column(0).head<void>();
  std::atomic<bool> illegal{};
  auto input        = borrowed
                        ? sirius::test::make_thread_bound_view_batch(source, *env().gpu, stream, illegal)
                        : source;
  bool const splits = routing == mode::hash && count > 1;
  std::unique_ptr<sirius::op::operator_data> routed;
  {
    pipelineable_operator_data data{{input},
                                    spec.ordered ? std::optional<std::size_t>{8} : std::nullopt};
    if (prepared) data.prepare_for_processing(env().gpu, stream);
    routed = sink.execute(data, stream);
    stream.sync();
  }
  input.reset();
  CHECK_FALSE(illegal.load());
  CHECK(source->get_read_only_count() == 0);
  auto const& result = dynamic_cast<sirius::op::routed_operator_data const&>(*routed);
  CHECK(result.get_position() == (spec.ordered ? std::optional<std::size_t>{8} : std::nullopt));
  auto const& batches = result.get_data_batches();
  REQUIRE(batches.size() == (routing == mode::gather ? 1 : count));
  // A broadcast repeats the same handle. Metadata inspection must visit it one reader at a time.
  CHECK(result.get_origin_tiers() == "GPU");
  CHECK(result.get_estimated_size_in_bytes() > 0);
  std::size_t rows = 0;
  for (auto const& batch : batches) {
    auto ro = batch->to_read_only();
    REQUIRE(ro.get_data()->cast<cucascade::gpu_table_representation>().owns_table());
    CHECK((batch == source) == (!borrowed && !splits));
    if (!borrowed && !splits) {
      CHECK(batch->get_batch_id() == id);
      CHECK(sirius::get_cudf_table_view(ro).column(0).head<void>() == address);
    }
    if (routing == mode::broadcast) CHECK(batch == batches.front());
    rows += sirius::get_cudf_table_view(ro).num_rows();
  }
  CHECK(rows == rows_per_batch * (routing == mode::broadcast ? count : 1));
  sirius::exchange::local_exchange_runtime runtime;
  auto handle  = runtime.register_attempt({66, 1}).handle;
  auto channel = runtime.open_local(handle, handle.stream(1, 0, 0));
  auto owner   = batches.front();
  CHECK(channel->try_send(owner) == sirius::exchange::ingress_result::accepted);
  CHECK_FALSE(owner);
  runtime.shutdown();
}

TEST_CASE("A saturated local exchange defers projection and routing before taking a source lock",
          "[exchange][exchange_producer][local_channel][operators]")
{
  using namespace sirius::exchange;
  sirius::exchange::testing::saturated_background capacity;
  local_exchange_runtime runtime(capacity.opts);
  auto reg    = runtime.register_attempt({295, 2});
  auto key    = reg.handle.stream(1, 0, 0);
  auto sender = runtime.open_local(reg.handle, key);
  auto stream = env().gpu->acquire_stream();
  workers c(1);
  duckdb::vector<std::unique_ptr<sirius::ast::node>> refs;
  auto types = key_value_types();
  for (unsigned i : {0u, 1u})
    refs.push_back(std::make_unique<sirius::ast::node>(sirius::ast::reference{i, types[i]}));
  sirius::op::sirius_physical_projection project(
    key_value_types(), std::move(refs), rows_per_batch);
  exchange_spec spec{.routing = mode::gather};
  spec.ordered = true;
  sirius_physical_exchange_sink sink(key_value_types(), rows_per_batch, c.all[0].service, 3, spec);
  auto source   = key_value_batch(3, 1);
  auto expected = keys_of(*source);
  auto calls    = 0;
  auto produce  = [&] {
    ++calls;
    auto projection = project.execute(pipelineable_operator_data{{source}, 42}, stream);
    REQUIRE(source->get_read_only_count() > 0);
    auto output = sink.execute(*projection, stream);
    stream.sync();
    auto& routed = dynamic_cast<sirius::op::routed_operator_data&>(*output);
    REQUIRE(routed.get_position() == 42);
    REQUIRE(routed.get_data_batches().size() == 1);
    return prepare_local_handoff(routed.get_data_batches().front());
  };
  REQUIRE(sender->try_send_from(produce, 42) == ingress_result::would_block);
  CHECK(calls == 0);
  CHECK(source->get_read_only_count() == 0);
  CHECK(runtime.stats().inboxes == 0);
  capacity.occupied.release();
  REQUIRE(sender->try_send_from(produce, 42) == ingress_result::accepted);
  REQUIRE(calls == 1);
  CHECK(source->get_read_only_count() == 0);
  std::weak_ptr<cucascade::data_batch> original = source;
  source.reset();
  CHECK(original.expired());
  auto rec     = std::make_shared<sirius::exchange::testing::event_recorder>();
  auto binding = runtime.attach(reg.handle, key.inbox(), {key.sender}, rec);
  auto event   = rec->pop_expected(sirius::exchange::testing::event_kind::batch);
  CHECK(event.sequence == 42);
  REQUIRE(event.data);
  CHECK(keys_of(*event.data) == expected);
  CHECK(runtime.stats().resident_gpu_bytes == 0);
}

TEST_CASE("a broadcast of a sliced batch sends just its rows to every worker",
          "[exchange][operators]")
{
  workers c(2);
  stream_id const stream = sirius::exchange::make_stream_id(4, 1);
  std::vector<std::unique_ptr<sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < c.world(); ++r) {
    sources.push_back(std::make_unique<sirius_physical_exchange_source>(
      key_value_types(), 0, c.all[r].service, stream, std::set<worker_t>{0}, false));
  }
  auto whole  = key_value_batch(0, 0);
  auto parent = std::make_shared<cudf::table>(sirius::get_cudf_table_view(whole->to_read_only()),
                                              utils::default_stream());
  auto const rows = cudf::slice(parent->view(), {100, 350}).front();
  auto sliced     = sirius::make_data_batch_from_view(rows,
                                                  parent,
                                                  0,
                                                  *env().gpu,
                                                  utils::default_stream(),
                                                  sirius::telemetry::batch_telemetry_info{});
  exchange_spec spec;
  spec.routing = mode::broadcast;
  {
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[0].service, stream, spec);
    sink_batch(sink, sliced);
    sink.finalize_operator();
  }
  std::vector<std::int64_t> want(250);
  std::iota(want.begin(), want.end(), 100);
  for (auto& source : sources) {
    CHECK(flat(drain(*source)) == want);
  }
}

TEST_CASE("an ordered gather hands worker 0 everything at once, by worker then batch",
          "[exchange][operators]")
{
  workers c(3);
  exchange_spec spec;
  spec.routing = mode::gather;
  spec.target  = 0;
  auto sources = exchange_all(c, 4, spec, 3, /*ordered=*/true, false);
  auto tasks   = drain(*sources[0]);
  REQUIRE(tasks.size() == 1);
  // Keys rise with the sender's worker and its batch number: worker, then send order.
  CHECK(tasks[0] == all_keys(3, 3));
  // The other workers expect no sender: their streams are over from the start.
  CHECK(drain(*sources[1]).empty());
  CHECK(drain(*sources[2]).empty());
}

TEST_CASE("an ordered gather releases each worker's batches by position, not by send order",
          "[exchange][operators]")
{
  // Each worker's keys rise by partition. Empty ranges leave gaps in its positions.
  auto const world = GENERATE(worker_t{2}, worker_t{4});
  workers c(world);
  int const partitions = 12;
  exchange_spec spec;
  spec.routing           = mode::gather;
  spec.target            = 0;
  spec.ordered           = true;
  stream_id const stream = sirius::exchange::make_stream_id(20, 1);
  std::set<worker_t> senders;
  for (worker_t r = 0; r < world; ++r) {
    senders.insert(r);
  }
  sirius_physical_exchange_source source(
    key_value_types(), 0, c.all[0].service, stream, senders, /*ordered=*/true);
  // Complete workers and their merge tasks in reverse order. The sink receives exactly what
  // MERGE_SORT produces, so losing the position at either operator changes the returned rows.
  for (worker_t r = world; r-- > 0;) {
    cucascade::data_repository ranges;
    sirius::op::sirius_physical_merge_sort merge(key_value_types(), {}, {}, 0);
    merge.add_port("default",
                   std::make_unique<sirius::op::sirius_physical_operator::port>(
                     sirius::op::MemoryBarrierType::FULL, &ranges, nullptr, nullptr));
    for (int i = 0; i < partitions; ++i) {
      ranges.add_data_batch(key_value_batch(r, i), 3 * i + 1);
    }
    std::vector<std::unique_ptr<sirius::op::operator_data>> inputs;
    while (auto input = merge.get_next_task_input_data()) {
      inputs.push_back(std::move(input));
    }
    REQUIRE(inputs.size() == partitions);
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[r].service, stream, spec);
    auto const cuda_stream = utils::default_stream();
    while (!inputs.empty()) {
      auto merged = merge.execute(*inputs.back(), cuda_stream);
      inputs.pop_back();
      auto routed = sink.execute(*merged, cuda_stream);
      sink.sink(*routed, cuda_stream);
    }
    sink.finalize_operator();
  }
  auto tasks = drain(source);
  REQUIRE(tasks.size() == 1);
  CHECK(tasks[0] == all_keys(world, partitions));
}

TEST_CASE("an ordered gather refuses positions it cannot order by", "[exchange][operators]")
{
  workers c(2);
  exchange_spec spec;
  spec.routing = mode::gather;
  spec.target  = 0;
  spec.ordered = true;

  SECTION("two batches at one position")
  {
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[1].service, 22, spec);
    pipelineable_operator_data data{std::vector<std::shared_ptr<cucascade::data_batch>>{
                                      key_value_batch(1, 0), key_value_batch(1, 1)},
                                    std::size_t{0}};
    CHECK_THROWS_WITH(sink.execute(data, utils::default_stream()),
                      Catch::Matchers::ContainsSubstring("2 batches at position 0"));
  }
  SECTION("batches with and without a position")
  {
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[1].service, 23, spec);
    auto const first_positioned = GENERATE(false, true);
    std::optional<std::size_t> const position{0};
    sink_batch(sink, key_value_batch(1, 0), first_positioned ? position : std::nullopt);
    CHECK_THROWS_WITH(
      sink_batch(sink, key_value_batch(1, 1), first_positioned ? std::nullopt : position),
      Catch::Matchers::ContainsSubstring("with and without a position"));
    sink.finalize_operator();
  }
}

TEST_CASE("an ordered gather refuses a position sent twice, and the exchange goes on",
          "[exchange][operators]")
{
  // From worker 1 the batch crosses the transport: a number worker 0 is still receiving a batch
  // under would fail that transport, and every later query with it.
  auto const sender = GENERATE(worker_t{0}, worker_t{1});
  workers c(2);
  exchange_spec spec;
  spec.routing = mode::gather;
  spec.target  = 0;
  spec.ordered = true;
  {
    sirius_physical_exchange_source source(
      key_value_types(), 0, c.all[0].service, 27, {sender}, true);
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[sender].service, 27, spec);
    auto const original = key_value_batch(sender, 0);
    auto const expected = keys_of(*original);
    sink_batch(sink, original, std::size_t{5});
    CHECK_THROWS_WITH(sink_batch(sink, key_value_batch(sender, 1), std::size_t{5}),
                      Catch::Matchers::ContainsSubstring("Duplicate batch position 5"));
    sink.finalize_operator();
    auto const tasks = drain(source);
    REQUIRE(tasks.size() == 1);
    CHECK(tasks.front() == expected);
  }
  // The transports still work: a later stream between the same workers arrives whole.
  sirius_physical_exchange_source source(
    key_value_types(), 0, c.all[0].service, 28, std::set<worker_t>{sender}, true);
  sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[sender].service, 28, spec);
  sink_batch(sink, key_value_batch(sender, 1), std::size_t{1});
  sink_batch(sink, key_value_batch(sender, 0), std::size_t{0});
  sink.finalize_operator();
  auto tasks = drain(source);
  REQUIRE(tasks.size() == 1);
  std::vector<std::int64_t> want(2 * rows_per_batch);
  std::iota(want.begin(), want.end(), std::int64_t{sender} * 1'000'000);
  CHECK(tasks[0] == want);
}

TEST_CASE("an ordered gather of batches without positions keeps each worker's send order",
          "[exchange][operators]")
{
  workers c(3);
  exchange_spec spec;
  spec.routing = mode::gather;
  spec.target  = 0;
  spec.ordered = true;
  auto sources = exchange_all(c, 25, spec, 3, /*ordered=*/true, false);
  auto tasks   = drain(*sources[0]);
  REQUIRE(tasks.size() == 1);
  CHECK(tasks[0] == all_keys(3, 3));
}

TEST_CASE("an unordered gather sends positioned batches like any other", "[exchange][operators]")
{
  // Positions matter to an ordered gather alone: elsewhere two batches may share one.
  workers c(2);
  exchange_spec spec;
  spec.routing = mode::gather;
  spec.target  = 0;
  sirius_physical_exchange_source source(
    key_value_types(), 0, c.all[0].service, 26, std::set<worker_t>{0, 1}, false);
  for (worker_t r = 0; r < 2; ++r) {
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[r].service, 26, spec);
    for (int i = 0; i < 3; ++i) {
      sink_batch(sink, key_value_batch(r, i), std::size_t{0});
    }
    sink.finalize_operator();
  }
  auto got = flat(drain(source));
  std::sort(got.begin(), got.end());
  CHECK(got == all_keys(2, 3));
}

TEST_CASE("an unordered gather delivers every row to its target", "[exchange][operators]")
{
  workers c(2);
  exchange_spec spec;
  spec.routing = mode::gather;
  spec.target  = 1;
  auto sources = exchange_all(c, 5, spec, 3, false, false);
  auto got     = flat(drain(*sources[1]));
  std::sort(got.begin(), got.end());
  CHECK(got == all_keys(2, 3));
  CHECK(drain(*sources[0]).empty());
}

TEST_CASE("a paired exchange starts only from the producer", "[exchange][operators][plan_ends]")
{
  workers c(1);
  auto values = duckdb::make_uniq<sirius::op::sirius_physical_gpu_values>(
    key_value_types(), 1, /*produce_single_row=*/true);
  auto sink = duckdb::make_uniq<sirius_physical_exchange_sink>(
    key_value_types(), 0, c.all[0].service, 7, exchange_spec{.routing = mode::gather});
  sirius_physical_exchange_source source(key_value_types(), 0, c.all[0].service, 7, {0}, false);
  values->operator_id = 0;
  sink->operator_id   = 1;
  source.operator_id  = 2;

  sirius::pipeline::pipeline_build_context ctx{nullptr};
  sirius::pipeline::sirius_pipeline_build_state build;
  auto producer = std::make_shared<sirius::pipeline::sirius_pipeline>(ctx);
  build.add_pipeline_operator(*producer, *sink);
  build.add_pipeline_operator(*producer, *values);
  producer->is_ready();
  auto receiver = std::make_shared<sirius::pipeline::sirius_pipeline>(ctx);
  receiver->set_pipeline_id(1);
  build.add_pipeline_operator(*receiver, source);
  receiver->is_ready();
  sink->children.push_back(std::move(values));
  source.children.push_back(std::move(sink));
  sirius::planner::sirius_physical_plan_generator::set_parent_ops(source, nullptr);

  auto telemetry = sirius::test::make_test_telemetry_context();
  auto const id  = sirius::make_query_id(1);
  sirius::planner::query query(
    {producer, receiver},
    telemetry->context(),
    id,
    sirius::telemetry::query_telemetry_info{quent::now_v7(), telemetry->worker_id().raw(), id});
  auto const scans = query.get_scan_operators();
  REQUIRE(scans.size() == 1);
  CHECK(scans.front() == producer->get_source().get());
}

TEST_CASE("an exchange sink takes a partial aggregate's batches while its producer still runs",
          "[exchange][operators]")
{
  using sirius::op::MemoryBarrierType;
  using sirius::op::SiriusPhysicalOperatorType;
  using sirius::op::TaskCreationHint;
  struct producer_pipeline : sirius::pipeline::sirius_pipeline {
    using sirius_pipeline::sirius_pipeline;
    bool is_pipeline_finished() const override { return false; }
  };
  workers c(1);
  sirius::op::test_physical_operator partial{
    SiriusPhysicalOperatorType::HASH_GROUP_BY, key_value_types(), 0};
  sirius::op::test_physical_operator projection{
    SiriusPhysicalOperatorType::PROJECTION, key_value_types(), 0};
  stub_operator scan{SiriusPhysicalOperatorType::TABLE_SCAN, key_value_types(), 0};
  auto producer =
    std::make_shared<producer_pipeline>(sirius::pipeline::pipeline_build_context{nullptr, true});
  sirius::pipeline::sirius_pipeline_build_state{}.add_pipeline_operator(*producer, scan);
  // The hint of a sink behind @p child with one batch waiting and its producer not finished.
  auto const hint_behind = [&](sirius::op::sirius_physical_operator const& child) {
    sirius_physical_exchange_sink sink(
      key_value_types(), 0, c.all[0].service, 7, exchange_spec{.routing = mode::broadcast});
    cucascade::shared_data_repository repo;
    repo.add_data_batch(key_value_batch(0, 0));
    auto port          = std::make_unique<sirius::op::sirius_physical_operator::port>();
    port->type         = sink.input_barrier_for(child);
    port->repo         = &repo;
    port->src_pipeline = producer;
    sink.add_port("default", std::move(port));
    auto const hint = sink.get_next_task_hint();
    REQUIRE(hint.has_value());
    if (child.type == SiriusPhysicalOperatorType::HASH_GROUP_BY) {
      // Consume two separate arrivals before the upstream pipeline finishes.
      // The first arrival must be visible without waiting for the second or EOS.
      sirius_physical_exchange_source source(
        key_value_types(), 0, c.all[0].service, 7, std::set<worker_t>{0}, false);
      for (int i = 0; i < 2; ++i) {
        if (i != 0) repo.add_data_batch(key_value_batch(0, i));
        auto input = sink.get_next_task_input_data();
        REQUIRE(input);
        auto& prepared    = dynamic_cast<pipelineable_operator_data&>(*input);
        auto const& owner = prepared.get_data_batches().at(0);
        input->prepare_for_processing(env().gpu, utils::default_stream());
        auto output = sink.execute(*input, utils::default_stream());
        sink.sink(*output, utils::default_stream());
        utils::default_stream().sync();
        prepared.remove_read_only_lock();
        auto delivered = source.get_next_task_input_data();
        REQUIRE(delivered);
        auto const& batches =
          dynamic_cast<pipelineable_operator_data&>(*delivered).get_data_batches();
        REQUIRE(batches.size() == 1);
        CHECK(batches.front() == owner);
        CHECK_FALSE(source.get_next_task_input_data());
        CHECK_FALSE(source.all_ports_empty());
      }
      sink.finalize_operator();
      CHECK(source.all_ports_empty());
    }
    return hint->hint;
  };
  CHECK(hint_behind(partial) == TaskCreationHint::READY);
  CHECK(hint_behind(projection) == TaskCreationHint::WAITING_FOR_INPUT_DATA);

  // PIPELINE, not PARTIAL: the spill order ranks a PARTIAL input with its unfinished producer
  // until its consumer has created a task, and these batches are ready to send.
  sirius_physical_exchange_sink sink(
    key_value_types(), 0, c.all[0].service, 7, exchange_spec{.routing = mode::broadcast});
  CHECK(sink.input_barrier_for(partial) == MemoryBarrierType::PIPELINE);
  CHECK(sink.input_barrier_for(projection) == MemoryBarrierType::FULL);
}

TEST_CASE("an exchange source hints READY with data, waits while open, ends when done",
          "[exchange][operators]")
{
  workers c(1);
  sirius_physical_exchange_source source(key_value_types(), 0, c.all[0].service, 7, {0}, false);
  sirius_physical_exchange_sink sink(
    key_value_types(), 0, c.all[0].service, 7, exchange_spec{.routing = mode::broadcast});
  auto hint = source.get_next_task_hint();
  REQUIRE(hint.has_value());
  CHECK(hint->hint == sirius::op::TaskCreationHint::WAITING_FOR_INPUT_DATA);
  CHECK(hint->producer == nullptr);

  sink_batch(sink, key_value_batch(0, 0));
  hint = source.get_next_task_hint();
  REQUIRE(hint.has_value());
  CHECK(hint->hint == sirius::op::TaskCreationHint::READY);
  REQUIRE(source.get_next_task_input_data() != nullptr);
  CHECK_FALSE(source.all_ports_empty());

  sink.finalize_operator();
  CHECK(source.all_ports_empty());
  CHECK_FALSE(source.get_next_task_hint().has_value());
}

TEST_CASE("an exchange source held by a gate keeps what arrives until the gate opens",
          "[exchange][operators]")
{
  auto const query  = sirius::make_query_id(5);
  auto const stream = sirius::exchange::make_stream_id(5, 1);
  sirius::exec::query_lifecycle_registry lifecycle;
  lifecycle.open_query(query);
  counting_creator creator(lifecycle, {}, *env().mgr);
  cucascade::shared_data_repository repo;
  bool open = false;
  workers c(1);
  sirius_physical_exchange_source source(
    key_value_types(), 0, c.all[0].service, stream, {0}, false);
  sirius_physical_exchange_sink sink(
    key_value_types(), 0, c.all[0].service, stream, exchange_spec{.routing = mode::broadcast});
  source.hold_until([&open] { return open; });
  source.set_query_lifecycle(lifecycle);
  auto pipeline = std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{nullptr});
  pipeline->set_query_id(query);
  pipeline->set_task_creator(&creator);
  sirius::pipeline::sirius_pipeline_build_state build;
  build.set_pipeline_source(*pipeline, source);
  // A query wires the port before it sets the pipeline, and setting the pipeline binds the
  // repository. A port wired after that is bound at the task creator's next call.
  auto const port_wired_first = GENERATE(true, false);
  CAPTURE(port_wired_first);
  auto const wire_port = [&] {
    source.add_port("default",
                    std::make_unique<sirius::op::sirius_physical_operator::port>(
                      sirius::op::MemoryBarrierType::PIPELINE, &repo, nullptr, nullptr));
  };
  if (port_wired_first) { wire_port(); }
  source.set_pipeline(pipeline);
  if (!port_wired_first) { wire_port(); }
  sink_batch(sink, key_value_batch(0, 0));
  if (port_wired_first) {
    // The arrival is in the repository already, and the closed gate keeps it from waking the
    // creator.
    CHECK(creator.wakes.load() == 0);
  } else {
    // The arrival waits outside the repository, so it wakes the creator to bind one.
    REQUIRE(creator.wakes.exchange(0) == 1);
    REQUIRE(source.get_next_task_hint().has_value());
  }
  CHECK(repo.total_size() == 1);

  sink_batch(sink, key_value_batch(0, 1));
  CHECK(repo.total_size() == 2);
  CHECK(creator.wakes.load() == 0);
  CHECK(source.get_next_task_input_data() == nullptr);

  SECTION("the last end wakes the source even while both batches are held")
  {
    sink.finalize_operator();
    CHECK(creator.wakes.load() == 1);
    CHECK_FALSE(source.get_next_task_hint().has_value());
    CHECK_FALSE(source.all_ports_empty());
    open      = true;
    auto hint = source.get_next_task_hint();
    REQUIRE(hint.has_value());
    CHECK(hint->hint == sirius::op::TaskCreationHint::READY);
    REQUIRE(source.get_next_task_input_data() != nullptr);
    REQUIRE(source.get_next_task_input_data() != nullptr);
    CHECK(source.all_ports_empty());
  }

  SECTION("after the gate opens the source drains held batches and later arrivals wake it")
  {
    open      = true;
    auto hint = source.get_next_task_hint();
    REQUIRE(hint.has_value());
    REQUIRE(hint->hint == sirius::op::TaskCreationHint::READY);
    REQUIRE(source.get_next_task_input_data() != nullptr);
    REQUIRE(source.get_next_task_input_data() != nullptr);
    sink_batch(sink, key_value_batch(0, 2));
    CHECK(creator.wakes.load() == 1);
    REQUIRE(source.get_next_task_input_data() != nullptr);
  }

  SECTION("an error wakes the gated source immediately")
  {
    c.all[0].service->abort(sirius::exchange::query_of(stream), "injected failure");
    CHECK(creator.wakes.load() == 1);
    auto hint = source.get_next_task_hint();
    REQUIRE(hint.has_value());
    CHECK(hint->hint == sirius::op::TaskCreationHint::READY);
    CHECK_THROWS_WITH(source.get_next_task_input_data(),
                      Catch::Matchers::ContainsSubstring("injected failure"));
  }
}

TEST_CASE("a stream that brings nothing hands on one empty batch, unless nothing is sent to it",
          "[exchange][operators]")
{
  workers c(1);
  sirius_physical_exchange_source source(key_value_types(), 0, c.all[0].service, 9, {0}, false);
  source.set_memory_space(*env().gpu);
  sirius_physical_exchange_source untargeted(key_value_types(), 0, c.all[0].service, 10, {}, false);
  untargeted.set_memory_space(*env().gpu);
  sirius_physical_exchange_sink sink(
    key_value_types(), 0, c.all[0].service, 9, exchange_spec{.routing = mode::broadcast});
  sink.finalize_operator();

  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
  while (source.all_ports_empty() || !source.get_next_task_hint()) {
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  CHECK(source.get_next_task_hint().value().hint == sirius::op::TaskCreationHint::READY);
  auto data = source.get_next_task_input_data();
  REQUIRE(data != nullptr);
  auto const& batches = dynamic_cast<pipelineable_operator_data&>(*data).get_data_batches();
  REQUIRE(batches.size() == 1);
  auto const view = sirius::get_cudf_table_view(batches[0]->to_read_only());
  CHECK(view.num_rows() == 0);
  CHECK(view.num_columns() == 2);
  CHECK(source.all_ports_empty());
  CHECK(source.get_next_task_input_data() == nullptr);

  CHECK(untargeted.all_ports_empty());
  CHECK(untargeted.get_next_task_input_data() == nullptr);
}

TEST_CASE("an exchange source ends its pipeline under a merge of partial results",
          "[exchange][operators]")
{
  workers c(1);
  stream_id next    = 8;
  auto const source = [&] {
    return duckdb::make_uniq<sirius_physical_exchange_source>(
      key_value_types(), 0, c.all[0].service, next++, std::set<worker_t>{0}, false);
  };
  using sirius::planner::sirius_physical_plan_generator;

  auto alone = source();
  sirius_physical_plan_generator::set_parent_ops(*alone, nullptr);
  CHECK_FALSE(alone->is_sink());

  // Pipelined behind the source instead, a merge would run once per arriving batch.
  sirius::op::sirius_physical_ungrouped_aggregate_merge aggregate(key_value_types(), {}, 0);
  aggregate.children.push_back(source());
  sirius_physical_plan_generator::set_parent_ops(aggregate, nullptr);
  CHECK(aggregate.children[0]->is_sink());

  sirius::op::sirius_physical_top_n_merge top_n(key_value_types(), {}, 1, 0, nullptr, 0);
  top_n.children.push_back(source());
  sirius_physical_plan_generator::set_parent_ops(top_n, nullptr);
  CHECK(top_n.children[0]->is_sink());
}

TEST_CASE("an exchange source queues arrivals where they can be spilled, while its query is open",
          "[exchange][operators]")
{
  workers c(1);
  auto const query = sirius::make_query_id(41);
  sirius::exec::query_lifecycle_registry lifecycle;
  lifecycle.open_query(query);
  sirius_physical_exchange_source source(key_value_types(), 0, c.all[0].service, 9, {0}, false);
  sirius_physical_exchange_sink sink(
    key_value_types(), 0, c.all[0].service, 9, exchange_spec{.routing = mode::broadcast});
  source.set_query_lifecycle(lifecycle);
  auto pipeline = std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{nullptr, true});
  pipeline->set_query_id(query);
  source.set_pipeline(pipeline);

  // Before the port is wired, an arrival waits outside any repository.
  sink_batch(sink, key_value_batch(0, 0));
  cucascade::shared_data_repository repo;
  auto port  = std::make_unique<sirius::op::sirius_physical_operator::port>();
  port->type = sirius::op::MemoryBarrierType::PIPELINE;
  port->repo = &repo;
  source.add_port("default", std::move(port));
  REQUIRE(source.get_next_task_hint().has_value());
  CHECK(repo.total_size() == 1);

  sink_batch(sink, key_value_batch(1, 1));
  CHECK(repo.total_size() == 2);
  REQUIRE(source.get_next_task_input_data() != nullptr);
  CHECK(repo.total_size() == 1);

  // A query that is ending takes no more work: a late arrival is dropped, not queued.
  lifecycle.quiesce(query);
  sink_batch(sink, key_value_batch(2, 2));
  CHECK(repo.total_size() == 1);
  REQUIRE(source.get_next_task_input_data() != nullptr);
  sink.finalize_operator();
  CHECK(source.all_ports_empty());
}

TEST_CASE("an ordered gather's batches spill while they wait, and come out in DuckDB's order",
          "[exchange][operators]")
{
  constexpr worker_t world = 3;
  constexpr int partitions = 4;
  // 24,000 distinct keys in [0, 30011), far from table order.
  constexpr std::int64_t key_domain = 30'011;
  key_value_rows table;
  key_value_rows want;
  {
    sirius::test::scoped_sirius_disable disable_sirius;
    duckdb::DuckDB db(nullptr);
    duckdb::Connection con(db);
    REQUIRE_FALSE(con
                    .Query("CREATE TABLE t AS SELECT (range * 7919) % 30011 AS k, "
                           "range::INTEGER AS v FROM range(24000)")
                    ->HasError());
    table = duckdb_rows(con, "SELECT k, v FROM t");
    want  = duckdb_rows(con, "SELECT k, v FROM t ORDER BY k");
  }
  REQUIRE(want.size() == 24'000);

  // What the range exchange and each worker's sort leave: worker i holds the i-th range of the
  // keys, cut into partitions that are each sorted.
  auto const worker_width    = (key_domain + world - 1) / world;
  auto const partition_width = (worker_width + partitions - 1) / partitions;
  std::vector<std::vector<key_value_rows>> ranges(world, std::vector<key_value_rows>(partitions));
  for (auto const& row : table) {
    auto const worker    = static_cast<std::size_t>(row.first / worker_width);
    auto const partition = static_cast<std::size_t>((row.first % worker_width) / partition_width);
    ranges[worker][partition].push_back(row);
  }

  auto const query = sirius::make_query_id(43);
  sirius::exec::query_lifecycle_registry lifecycle;
  lifecycle.open_query(query);
  // The query's repositories, which a downgrade executor spills from.
  sirius::data::data_repository_manager_registry repositories;
  auto const manager = repositories.create_for_query(query);
  manager->add_new_repository(0, "default", std::make_unique<cucascade::shared_data_repository>());
  auto* const repo = manager->get_repository(0, "default").get();

  workers c(world);
  stream_id const stream = sirius::exchange::make_stream_id(29, 1);
  sirius_physical_exchange_source source(
    key_value_types(), 0, c.all[0].service, stream, {0, 1, 2}, /*ordered=*/true);
  source.set_query_lifecycle(lifecycle);
  auto pipeline = std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{nullptr, true});
  pipeline->set_query_id(query);

  exchange_spec spec;
  spec.routing = mode::gather;
  spec.target  = 0;
  spec.ordered = true;
  std::vector<std::unique_ptr<sirius_physical_exchange_sink>> sinks;
  for (worker_t r = 0; r < world; ++r) {
    sinks.push_back(std::make_unique<sirius_physical_exchange_sink>(
      key_value_types(), 0, c.all[r].service, stream, spec));
  }
  // A round sends one partition of every worker, highest worker first, and each worker goes
  // through its partitions in an order of its own: neither arrival nor send order is the sort
  // order. Positions have gaps, as empty ranges leave them.
  std::array<int, partitions> const send_order{2, 0, 3, 1};
  auto const partition_sent = [&](int round, worker_t r) {
    return send_order[(static_cast<std::size_t>(round) + r) % partitions];
  };
  auto const position_of = [](int partition) {
    return static_cast<std::size_t>(3 * partition + 1);
  };
  auto const send_round = [&](int round) {
    for (worker_t r = world; r-- > 0;) {
      auto const partition = partition_sent(round, r);
      sink_batch(*sinks[r],
                 sorted_batch(ranges[r][static_cast<std::size_t>(partition)]),
                 position_of(partition));
    }
  };
  auto const wait_for = [](auto const& done) {
    auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{60};
    while (!done()) {
      REQUIRE(std::chrono::steady_clock::now() < deadline);
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
  };

  // In a query's order: a round arrives once the plan is built, then the port is wired, then the
  // pipeline is set. Setting it moves worker 0's own batch, already here, to the repository, and
  // later arrivals go straight there. Nothing asks the source for a task until after the spill.
  send_round(0);
  auto port  = std::make_unique<sirius::op::sirius_physical_operator::port>();
  port->type = sirius::op::MemoryBarrierType::PIPELINE;
  port->repo = repo;
  source.add_port("default", std::move(port));
  source.set_pipeline(pipeline);
  REQUIRE(repo->get_positions(0) == std::vector<std::size_t>{position_of(partition_sent(0, 0))});
  send_round(1);
  send_round(2);
  wait_for([&] { return repo->total_size() == 3 * world; });

  // Each batch waits under its sender and its position, on the GPU.
  std::map<std::pair<worker_t, std::size_t>, std::uint64_t> waiting;
  for (worker_t r = 0; r < world; ++r) {
    std::vector<std::size_t> positions;
    for (int round = 0; round < 3; ++round) {
      positions.push_back(position_of(partition_sent(round, r)));
    }
    std::sort(positions.begin(), positions.end());
    REQUIRE(repo->get_positions(r) == positions);
    for (auto const position : positions) {
      auto const batch = repo->get_data_batch_by_position(position, r);
      REQUIRE(batch->to_read_only().get_current_tier() == Tier::GPU);
      waiting[{r, position}] = batch->get_batch_id();
    }
  }

  // Memory pressure. A batch another thread holds for a moment is skipped, so ask until all moved.
  auto const on_host = [&] {
    return std::count_if(waiting.begin(), waiting.end(), [&](auto const& entry) {
      auto const batch = repo->get_data_batch_by_position(entry.first.second, entry.first.first);
      return batch && batch->to_read_only().get_current_tier() == Tier::HOST;
    });
  };
  sirius::parallel::downgrade_executor executor(
    lifecycle,
    sirius::exec::downgrade_executor_config{
      .thread_pool    = {.num_threads = 1, .thread_name_prefix = "downgrade"},
      .monitor_period = std::chrono::milliseconds{0}},
    repositories,
    cucascade::memory::memory_space_id(Tier::GPU, 0),
    env().gpu,
    *env().mgr);
  executor.start();
  std::size_t freed = 0;
  wait_for([&] {
    freed += executor.request_free_memory_and_wait(std::size_t{1} << 30);
    return on_host() == static_cast<std::ptrdiff_t>(waiting.size());
  });
  executor.stop();
  CHECK(freed > 0);
  // The spill moved each batch in place: the same batch is at the same sender and position.
  for (auto const& [key, id] : waiting) {
    auto const batch = repo->get_data_batch_by_position(key.second, key.first);
    REQUIRE(batch != nullptr);
    CHECK(batch->get_batch_id() == id);
  }
  // The repository refuses a second batch at a taken position, spilled or not, and keeps the
  // first. The source's own duplicate check rests on that rule. No arrival reaches the check: the
  // sender's transport refuses to send a number twice.
  {
    auto const [key, id] = *waiting.begin();
    CHECK_THROWS_AS(repo->add_data_batch_at_position(key_value_batch(0, 0), key.second, key.first),
                    cucascade::repository_duplicate_error);
    CHECK(repo->total_size() == waiting.size());
    auto const kept = repo->get_data_batch_by_position(key.second, key.first);
    REQUIRE(kept != nullptr);
    CHECK(kept->get_batch_id() == id);
  }
  // Senders are still open, so nothing is released, spilled or not.
  CHECK(source.get_next_task_input_data() == nullptr);

  // The last round joins the spilled batches from the GPU.
  send_round(3);
  wait_for([&] { return repo->total_size() == partitions * world; });
  for (auto& sink : sinks) {
    sink->finalize_operator();
  }
  wait_for([&] {
    auto const hint = source.get_next_task_hint();
    return hint && hint->hint == sirius::op::TaskCreationHint::READY;
  });

  auto data = source.get_next_task_input_data();
  REQUIRE(data != nullptr);
  auto& input = dynamic_cast<pipelineable_operator_data&>(*data);
  REQUIRE(input.get_data_batches().size() == partitions * world);
  CHECK(repo->total_size() == 0);
  CHECK(source.all_ports_empty());
  // The release hands the spilled batches on as they are, on host.
  auto const released_on_host = std::count_if(
    input.get_data_batches().begin(), input.get_data_batches().end(), [](auto const& batch) {
      return batch->to_read_only().get_current_tier() == Tier::HOST;
    });
  CHECK(released_on_host == static_cast<std::ptrdiff_t>(waiting.size()));
  // A task prepares its input on its GPU before it runs: that brings them back.
  auto cuda_stream = utils::default_stream();
  input.prepare_for_processing(env().gpu, cuda_stream);
  cuda_stream.sync();
  key_value_rows got;
  for (auto const& batch : input.get_data_batches()) {
    auto const rows = rows_of(*batch);
    got.insert(got.end(), rows.begin(), rows.end());
  }

  // Row for row what DuckDB returns, so every row came out once and in the global order.
  REQUIRE(got.size() == want.size());
  auto const first_difference =
    std::mismatch(got.begin(), got.end(), want.begin()).first - got.begin();
  CHECK(first_difference == static_cast<std::ptrdiff_t>(want.size()));
}

TEST_CASE("an ordered gather whose port is wired late moves the batches it kept to the repository",
          "[exchange][operators]")
{
  auto const query  = sirius::make_query_id(44);
  auto const stream = sirius::exchange::make_stream_id(44, 1);
  sirius::exec::query_lifecycle_registry lifecycle;
  lifecycle.open_query(query);
  counting_creator creator(lifecycle, {}, *env().mgr);
  cucascade::shared_data_repository repo;
  workers c(1);
  sirius_physical_exchange_source source(
    key_value_types(), 0, c.all[0].service, stream, {0}, /*ordered=*/true);
  exchange_spec spec;
  spec.routing = mode::gather;
  spec.target  = 0;
  spec.ordered = true;
  sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[0].service, stream, spec);
  source.set_query_lifecycle(lifecycle);
  auto pipeline = std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{nullptr});
  pipeline->set_query_id(query);
  pipeline->set_task_creator(&creator);
  sirius::pipeline::sirius_pipeline_build_state build;
  build.set_pipeline_source(*pipeline, source);
  source.set_pipeline(pipeline);

  // No port yet: the batch is kept outside any repository, and wakes the creator so that its next
  // call can bind one.
  sink_batch(sink, key_value_batch(0, 1), std::size_t{4});
  CHECK(creator.wakes.exchange(0) == 1);
  source.add_port("default",
                  std::make_unique<sirius::op::sirius_physical_operator::port>(
                    sirius::op::MemoryBarrierType::PIPELINE, &repo, nullptr, nullptr));
  auto const hint = source.get_next_task_hint();
  REQUIRE(hint.has_value());
  CHECK(hint->hint == sirius::op::TaskCreationHint::WAITING_FOR_INPUT_DATA);
  CHECK(repo.get_positions(0) == std::vector<std::size_t>{4});

  // Bound: a later arrival goes straight to the repository, and nothing wakes the creator until
  // the last sender ends.
  sink_batch(sink, key_value_batch(0, 0), std::size_t{1});
  CHECK(repo.get_positions(0) == std::vector<std::size_t>{1, 4});
  CHECK(creator.wakes.load() == 0);
  CHECK(source.get_next_task_input_data() == nullptr);

  sink.finalize_operator();
  CHECK(creator.wakes.load() == 1);
  auto const tasks = drain(source);
  REQUIRE(tasks.size() == 1);
  // By position, whichever of the two places a batch first waited in.
  std::vector<std::int64_t> want(2 * rows_per_batch);
  std::iota(want.begin(), want.end(), std::int64_t{0});
  CHECK(tasks[0] == want);
}

TEST_CASE("an aborted query fails its streams on every worker, and only its streams",
          "[exchange][operators]")
{
  workers c(2);
  stream_id const aborted = sirius::exchange::make_stream_id(5, 1);
  stream_id const other   = sirius::exchange::make_stream_id(6, 1);
  sirius_physical_exchange_source here(
    key_value_types(), 0, c.all[0].service, aborted, {0, 1}, false);
  sirius_physical_exchange_source there(
    key_value_types(), 0, c.all[1].service, aborted, {0, 1}, false);
  sirius_physical_exchange_source unrelated(
    key_value_types(), 0, c.all[1].service, other, {0, 1}, false);

  c.all[0].service->abort(sirius::exchange::query_of(aborted), "injected failure");

  CHECK_THROWS(here.get_next_task_input_data());
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
  while (there.get_next_task_hint().value().hint != sirius::op::TaskCreationHint::READY) {
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  CHECK_THROWS(there.get_next_task_input_data());
  auto const untouched = unrelated.get_next_task_hint();
  REQUIRE(untouched.has_value());
  CHECK(untouched->hint == sirius::op::TaskCreationHint::WAITING_FOR_INPUT_DATA);

  // The peer stops sending for the query, and still closes its streams.
  auto& service = *c.all[1].service;
  CHECK_THROWS_WITH(service.send(aborted, 0, key_value_batch(1, 0)),
                    Catch::Matchers::ContainsSubstring("failed on worker 0: injected failure"));
  CHECK_THROWS_WITH(service.send(aborted + 1, 1, key_value_batch(1, 1)),
                    Catch::Matchers::ContainsSubstring("failed on worker 0: injected failure"));
  CHECK_NOTHROW(service.close(aborted, 0));
  CHECK_NOTHROW(service.close(aborted, 1));

  // A stream of the query attached after the abort fails at once.
  sirius_physical_exchange_source late(
    key_value_types(), 0, c.all[1].service, aborted + 1, {0, 1}, false);
  CHECK_THROWS(late.get_next_task_input_data());
}

TEST_CASE("a peer's abort wakes a sender waiting for room, which fails with the abort",
          "[exchange][operators]")
{
  // About 1.2 MB a batch against a 64 KiB cap and a receiver with no room: worker 0's second send
  // waits for room that the first never frees.
  workers c(2, loopback_hub::options{}, /*host=*/nullptr, {.max_queued_bytes = 64 * KiB});
  stream_id const stream = sirius::exchange::make_stream_id(5, 1);
  auto& service          = *c.all[0].service;
  auto first             = gpu_batch(sample_table(30'000));
  auto second            = gpu_batch(sample_table(30'001));
  auto const hold        = hold_gpu();
  service.send(stream, 1, std::move(first));
  auto blocked =
    std::async(std::launch::async, [&] { service.send(stream, 1, std::move(second)); });
  CHECK(blocked.wait_for(std::chrono::milliseconds{500}) == std::future_status::timeout);

  c.all[1].service->abort(sirius::exchange::query_of(stream), "injected failure");

  REQUIRE(blocked.wait_for(std::chrono::seconds{30}) == std::future_status::ready);
  CHECK_THROWS_WITH(blocked.get(),
                    Catch::Matchers::ContainsSubstring("failed on worker 1: injected failure"));
}

TEST_CASE("an all-gather goes on while a sender of its worker waits for room",
          "[exchange][operators]")
{
  // As above: worker 0's first batch stays queued over the cap and its second send waits for room.
  workers c(2, loopback_hub::options{}, /*host=*/nullptr, {.max_queued_bytes = 64 * KiB});
  stream_id const stream = sirius::exchange::make_stream_id(5, 1);
  stream_id const gather = sirius::exchange::make_stream_id(5, 2);
  auto& service          = *c.all[0].service;
  auto first             = gpu_batch(sample_table(30'000));
  auto second            = gpu_batch(sample_table(30'001));
  auto mine              = gpu_batch(sample_table(1'000));
  // Worker 1 gathers nothing, so worker 0 needs only worker 1's end, which takes no room.
  sirius::exchange::leave_all_gather(*c.all[1].service, gather);
  // Declared before the hold: whatever still waits for room is joined once the hold is released.
  std::future<void> blocked;
  std::future<std::vector<std::shared_ptr<cucascade::data_batch>>> gathered;
  {
    auto const hold = hold_gpu();
    service.send(stream, 1, std::move(first));
    blocked = std::async(std::launch::async, [&] { service.send(stream, 1, std::move(second)); });
    CHECK(blocked.wait_for(std::chrono::milliseconds{500}) == std::future_status::timeout);
    gathered = std::async(std::launch::async, [&] {
      return sirius::exchange::all_gather(
        service, gather, mine, *env().gpu, utils::default_stream(), std::chrono::seconds{30});
    });
    CHECK(gathered.wait_for(std::chrono::seconds{10}) == std::future_status::ready);
    CHECK(blocked.wait_for(std::chrono::milliseconds{0}) == std::future_status::timeout);
  }
  REQUIRE(gathered.wait_for(std::chrono::seconds{60}) == std::future_status::ready);
  auto const got = gathered.get();
  REQUIRE(got.size() == 2);
  CHECK(got[0] != nullptr);
  CHECK(got[1] == nullptr);
  REQUIRE(blocked.wait_for(std::chrono::seconds{30}) == std::future_status::ready);
  blocked.get();
}

TEST_CASE("a receiver that throws aborts its query on every worker, and the next query runs",
          "[exchange][operators]")
{
  struct throwing : sirius::exchange::inbound {
    void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override
    {
      throw std::runtime_error("receiver failed");
    }
    void on_end(worker_t) override {}
    void on_error(std::exception_ptr) override {}
  };
  workers c(2);
  stream_id const failing = sirius::exchange::make_stream_id(1, 1);
  stream_id const next    = sirius::exchange::make_stream_id(2, 1);
  c.all[1].service->attach(failing, std::make_shared<throwing>());
  sirius_physical_exchange_source here(
    key_value_types(), 0, c.all[0].service, failing + 1, {0, 1}, false);
  c.all[0].service->send(failing, 1, key_value_batch(0, 0));
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
  while (here.get_next_task_hint().value().hint != sirius::op::TaskCreationHint::READY) {
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  CHECK_THROWS_WITH(here.get_next_task_input_data(),
                    Catch::Matchers::ContainsSubstring("failed on worker 1: receiver failed"));

  sirius_physical_exchange_source source(key_value_types(), 0, c.all[1].service, next, {0}, false);
  c.all[0].service->send(next, 1, key_value_batch(0, 1));
  c.all[0].service->close(next, 1);
  CHECK(flat(drain(source)).size() == rows_per_batch);
}

TEST_CASE("a failed exchange fails its sources' next task and tells a later query to restart",
          "[exchange][operators]")
{
  workers c(2, {.fail_after_writes = 0});
  exchange_spec spec;
  spec.routing = mode::broadcast;
  sirius_physical_exchange_source failed(key_value_types(), 0, c.all[1].service, 8, {0, 1}, false);
  sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[0].service, 8, spec);
  sink_batch(sink, key_value_batch(0, 0));
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
  while (failed.get_next_task_hint().value().hint != sirius::op::TaskCreationHint::READY) {
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  CHECK_THROWS(failed.get_next_task_input_data());
  CHECK_FALSE(failed.all_ports_empty());

  // Streams 8 and the failed one are query 0; fail-stop must also refuse another query.
  stream_id const next_query = sirius::exchange::make_stream_id(1, 1);
  sirius_physical_exchange_source later(
    key_value_types(), 0, c.all[1].service, next_query, {0, 1}, false);
  CHECK_THROWS_WITH(later.get_next_task_input_data(),
                    Catch::Matchers::ContainsSubstring("restart every worker"));
  CHECK_THROWS_WITH(c.all[0].service->send(next_query, 1, key_value_batch(0, 1)),
                    Catch::Matchers::ContainsSubstring("restart every worker"));
}

TEST_CASE("a retired query's late arrivals are dropped, a later query's still kept",
          "[exchange][operators]")
{
  workers c(2);
  stream_id const retired = sirius::exchange::make_stream_id(1, 1);
  stream_id const later   = sirius::exchange::make_stream_id(2, 1);
  {
    sirius_physical_exchange_source gone(
      key_value_types(), 0, c.all[1].service, retired, {0}, false);
  }
  c.all[1].service->forget(1);
  auto& sender = *c.all[0].service;
  sender.send(retired, 1, key_value_batch(0, 0));
  sender.close(retired, 1);
  sender.send(later, 1, key_value_batch(0, 1));
  sender.close(later, 1);
  // Attached late, so its batch was kept; one sender's batches land in order, so the retired
  // query's arrived first.
  sirius_physical_exchange_source kept(key_value_types(), 0, c.all[1].service, later, {0}, false);
  CHECK(flat(drain(kept)).size() == rows_per_batch);
  sirius_physical_exchange_source fresh(
    key_value_types(), 0, c.all[1].service, retired, {0}, false);
  CHECK(fresh.get_next_task_hint().value().hint != sirius::op::TaskCreationHint::READY);
  CHECK_FALSE(fresh.all_ports_empty());
}

TEST_CASE("a stream detached before its peer sends drops what arrives for it",
          "[exchange][operators]")
{
  workers c(2);
  stream_id const detached = sirius::exchange::make_stream_id(1, 1);
  stream_id const later    = sirius::exchange::make_stream_id(1, 2);
  {
    // Its query is not retired: the source goes with its plan, which detaches it.
    sirius_physical_exchange_source gone(
      key_value_types(), 0, c.all[1].service, detached, {0}, false);
  }
  auto& sender = *c.all[0].service;
  sender.send(detached, 1, key_value_batch(0, 0));
  sender.close(detached, 1);
  sender.send(later, 1, key_value_batch(0, 1));
  sender.close(later, 1);
  // One sender's batches land in order: once the later stream's has, the detached one's had.
  sirius_physical_exchange_source kept(key_value_types(), 0, c.all[1].service, later, {0}, false);
  CHECK(flat(drain(kept)).size() == rows_per_batch);
  sirius_physical_exchange_source fresh(
    key_value_types(), 0, c.all[1].service, detached, {0}, false);
  CHECK(fresh.get_next_task_hint().value().hint != sirius::op::TaskCreationHint::READY);
  CHECK_FALSE(fresh.all_ports_empty());
}

TEST_CASE("a stream takes a second receiver only once its first has detached",
          "[exchange][operators]")
{
  struct ignoring : sirius::exchange::inbound {
    void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override {}
    void on_end(worker_t) override {}
    void on_error(std::exception_ptr) override {}
  };
  workers c(1);
  auto& service          = *c.all[0].service;
  stream_id const stream = sirius::exchange::make_stream_id(1, 1);
  {
    sirius_physical_exchange_source first(
      key_value_types(), 0, c.all[0].service, stream, {0}, false);
    CHECK_THROWS_AS(service.attach(stream, std::make_shared<ignoring>()),
                    sirius::invalid_input_exception);
    // The first receiver keeps the stream.
    service.send(stream, 0, key_value_batch(0, 0));
    service.close(stream, 0);
    CHECK(flat(drain(first)).size() == rows_per_batch);
  }
  CHECK_NOTHROW(service.attach(stream, std::make_shared<ignoring>()));
}

TEST_CASE("a receiver that throws while its held arrivals are replayed is not left attached",
          "[exchange][operators]")
{
  struct throwing : sirius::exchange::inbound {
    void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override
    {
      throw std::runtime_error("replay failed");
    }
    void on_end(worker_t) override {}
    void on_error(std::exception_ptr) override {}
  };
  struct counting : sirius::exchange::inbound {
    int events{0};
    void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override
    {
      ++events;
    }
    void on_end(worker_t) override { ++events; }
    void on_error(std::exception_ptr) override { ++events; }
  };
  workers c(1);
  auto& service          = *c.all[0].service;
  stream_id const stream = sirius::exchange::make_stream_id(1, 1);
  // Held: nobody is attached yet.
  service.send(stream, 0, key_value_batch(0, 0));
  CHECK_THROWS_WITH(service.attach(stream, std::make_shared<throwing>()),
                    Catch::Matchers::ContainsSubstring("replay failed"));
  // Like a detached stream, it drops what arrives next.
  service.send(stream, 0, key_value_batch(0, 1));
  // It takes a receiver again, which gets neither that nor what was held for the failed one.
  auto second = std::make_shared<counting>();
  CHECK_NOTHROW(service.attach(stream, second));
  CHECK(second->events == 0);
}

TEST_CASE("queries retiring out of order are each forgotten", "[exchange][operators]")
{
  workers c(2);
  auto& service = *c.all[1].service;
  // Query 2 retires before query 1 (planned first, run later).
  service.forget(2);
  stream_id const first = sirius::exchange::make_stream_id(1, 1);
  c.all[0].service->send(first, 1, key_value_batch(0, 0));
  c.all[0].service->close(first, 1);
  sirius_physical_exchange_source source(key_value_types(), 0, c.all[1].service, first, {0}, false);
  CHECK(flat(drain(source)).size() == rows_per_batch);
}

TEST_CASE("a retired range of queries drops their late arrivals, the next query's still kept",
          "[exchange][operators]")
{
  workers c(2);
  auto& service = *c.all[1].service;
  // A gateway skipped queries 2 to 2^40 on this worker; 1 retired alone, out of order.
  service.forget_range(2, std::uint64_t{1} << 40);
  service.forget(1);
  // A range overlapping one already retired, and an empty one, change nothing.
  service.forget_range(5, 10);
  service.forget_range(10, 5);
  auto& sender = *c.all[0].service;
  for (std::uint64_t query : {std::uint64_t{1}, std::uint64_t{3}, std::uint64_t{1} << 40}) {
    sender.send(sirius::exchange::make_stream_id(query, 1), 1, key_value_batch(0, 0));
    sender.close(sirius::exchange::make_stream_id(query, 1), 1);
  }
  stream_id const next = sirius::exchange::make_stream_id((std::uint64_t{1} << 40) + 1, 1);
  sender.send(next, 1, key_value_batch(0, 1));
  sender.close(next, 1);
  // One sender's batches land in order: once the next query's has, the retired ones' had.
  sirius_physical_exchange_source kept(key_value_types(), 0, c.all[1].service, next, {0}, false);
  CHECK(flat(drain(kept)).size() == rows_per_batch);
  for (std::uint64_t query : {std::uint64_t{1}, std::uint64_t{3}, std::uint64_t{1} << 40}) {
    sirius_physical_exchange_source fresh(key_value_types(),
                                          0,
                                          c.all[1].service,
                                          sirius::exchange::make_stream_id(query, 1),
                                          {0},
                                          false);
    CHECK(fresh.get_next_task_hint().value().hint != sirius::op::TaskCreationHint::READY);
    CHECK_FALSE(fresh.all_ports_empty());
  }
}

TEST_CASE("a stream id keeps every bit of its query's number", "[exchange][operators]")
{
  auto const last = sirius::exchange::distributed_query_limit - 1;
  CHECK(sirius::exchange::query_of(sirius::exchange::make_stream_id(last, 7)) == last);
  CHECK_THROWS_AS(sirius::exchange::make_stream_id(last + 1, 7), sirius::invalid_input_exception);
}

TEST_CASE("a shut-down exchange service stops its transport and refuses later sends",
          "[exchange][operators]")
{
  workers c(2);
  stream_id const stream = sirius::exchange::make_stream_id(3, 1);
  // Worker 1 holds what arrives for a stream nobody attached; shutting down frees it.
  c.all[0].service->send(stream, 1, key_value_batch(0, 0));
  c.all[0].service->close(stream, 1);
  REQUIRE(c.all[0].service->wait_sent(3, std::chrono::seconds{30}));
  auto& service = *c.all[1].service;
  service.shutdown();
  CHECK(service.worker() == 1);
  CHECK(service.world_size() == 2);
  CHECK(service.wait_sent(3, std::chrono::milliseconds{0}));
  CHECK_THROWS_WITH(service.send(stream + 1, 0, key_value_batch(1, 0)),
                    Catch::Matchers::ContainsSubstring("shut down"));
  CHECK_THROWS_WITH(service.close(stream + 1, 0), Catch::Matchers::ContainsSubstring("shut down"));
  service.abort(3, "after shutdown");
}

TEST_CASE("a batch that arrives while the exchange service shuts down is not kept",
          "[exchange][operators]")
{
  /// Counts what it is given; its first batch waits for release().
  struct gated : sirius::exchange::inbound {
    std::mutex mutex;
    std::condition_variable changed;
    bool entered{false};
    bool released{false};
    int batches{0};
    void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override
    {
      std::unique_lock lock{mutex};
      ++batches;
      entered = true;
      changed.notify_all();
      changed.wait(lock, [&] { return released; });
    }
    void on_end(worker_t) override {}
    void on_error(std::exception_ptr) override {}
    void release()
    {
      std::lock_guard lock{mutex};
      released = true;
      changed.notify_all();
    }
  };
  // Notifications arrive together, so both batches below are copied out before the first is
  // delivered, and the second is delivered in the same pass of the engine thread.
  workers c(2, {.deliver_every = 50});
  stream_id const attached   = sirius::exchange::make_stream_id(3, 1);
  stream_id const unattached = sirius::exchange::make_stream_id(3, 2);
  auto& service              = *c.all[1].service;
  auto first                 = std::make_shared<gated>();
  service.attach(attached, first);
  c.all[0].service->send(attached, 1, key_value_batch(0, 0));
  c.all[0].service->send(unattached, 1, key_value_batch(0, 1));
  {
    std::unique_lock lock{first->mutex};
    REQUIRE(
      first->changed.wait_for(lock, std::chrono::seconds{30}, [&] { return first->entered; }));
  }
  // The engine thread is inside the first delivery. shutdown() clears what the service holds and
  // then waits to join it; the second batch is delivered after that clear.
  std::thread stopping([&] { service.shutdown(); });
  std::this_thread::sleep_for(std::chrono::milliseconds{200});
  first->release();
  stopping.join();

  auto late = std::make_shared<gated>();
  late->release();
  service.attach(unattached, late);
  CHECK(late->batches == 0);
}

TEST_CASE(
  "a hash exchange with null keys to every worker sends rows with a NULL key to every worker",
  "[exchange][operators]")
{
  workers c(3);
  exchange_spec spec;
  spec.key_columns               = {0};
  spec.null_keys_to_every_worker = true;
  constexpr stream_id stream     = 10;
  std::vector<std::unique_ptr<sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < c.world(); ++r) {
    sources.push_back(std::make_unique<sirius_physical_exchange_source>(
      key_value_types(), 0, c.all[r].service, stream, std::set<worker_t>{0, 1, 2}, false));
  }
  cudf::size_type nulls_per_batch = 0;
  for (worker_t r = c.world(); r-- > 0;) {
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[r].service, stream, spec);
    auto table = std::make_unique<cudf::table>(
      sirius::get_cudf_table_view(key_value_batch(r, 0)->to_read_only()), utils::default_stream());
    auto columns = table->release();
    null_every_seventh(*columns[0], utils::default_stream());
    nulls_per_batch = columns[0]->null_count();
    sink_batch(sink, gpu_batch(std::make_unique<cudf::table>(std::move(columns))));
    sink.finalize_operator();
  }

  cudf::size_type keyed_total = 0;
  for (worker_t r = 0; r < c.world(); ++r) {
    cudf::size_type nulls = 0;
    auto const deadline   = std::chrono::steady_clock::now() + std::chrono::seconds{60};
    while (!sources[r]->all_ports_empty()) {
      REQUIRE(std::chrono::steady_clock::now() < deadline);
      auto data = sources[r]->get_next_task_input_data();
      if (!data) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
        continue;
      }
      for (auto const& batch :
           dynamic_cast<pipelineable_operator_data&>(*data).get_data_batches()) {
        auto const keys = sirius::get_cudf_table_view(batch->to_read_only()).column(0);
        nulls += keys.null_count();
        keyed_total += keys.size() - keys.null_count();
      }
    }
    // Row 0 has a NULL key, and each sender sends its first row to every worker as well.
    CHECK(nulls == (nulls_per_batch + 1) * static_cast<cudf::size_type>(c.world()));
  }
  CHECK(keyed_total ==
        (rows_per_batch - nulls_per_batch) * static_cast<cudf::size_type>(c.world()));
}

TEST_CASE("a VALUES source keeps its rows on worker 0 alone", "[exchange][operators]")
{
  workers c(2);
  auto const query = sirius::make_query_id(42);
  sirius::exec::query_lifecycle_registry lifecycle;
  lifecycle.open_query(query);
  std::vector<cudf::size_type> rows(c.world(), -1);
  std::vector<std::string> errors(c.world());
  std::vector<std::thread> threads;
  for (worker_t r = 0; r < c.world(); ++r) {
    threads.emplace_back([&, r] {
      try {
        duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan =
          duckdb::make_uniq<sirius::op::sirius_physical_gpu_values>(
            key_value_types(), 1, /*produce_single_row=*/true);
        sirius::planner::distribute_plan(plan, c.all[r].service, *env().gpu, 3, lifecycle);
        auto& values = plan->Cast<sirius::op::sirius_physical_gpu_values>();
        auto input   = values.get_next_task_input_data();
        input->prepare_for_processing(env().gpu, utils::default_stream());
        auto out            = values.execute(*input, utils::default_stream());
        auto const& batches = dynamic_cast<pipelineable_operator_data&>(*out).get_data_batches();
        rows[r]             = sirius::get_cudf_table_view(batches.at(0)->to_read_only()).num_rows();
      } catch (std::exception const& e) {
        errors[r] = e.what();
        // Otherwise a peer waits in distribute_plan's all-gather until it times out.
        c.all[r].service->abort(3, e.what());
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  CHECK(errors == std::vector<std::string>(c.world()));
  CHECK(rows[0] == 1);
  CHECK(rows[1] == 0);
}

namespace {

/// Sets @p column's rows NULL where @p is_null(row) holds.
template <typename Pred>
void null_rows(cudf::column& column, Pred is_null)
{
  auto const rows = column.size();
  std::vector<std::uint32_t> words(cudf::num_bitmask_words(rows), 0);
  cudf::size_type nulls = 0;
  for (cudf::size_type i = 0; i < rows; ++i) {
    if (is_null(i)) {
      ++nulls;
    } else {
      words[static_cast<std::size_t>(i) / 32] |= 1u << (i % 32);
    }
  }
  auto stream = utils::default_stream();
  auto mask   = cudf::create_null_mask(
    rows, cudf::mask_state::UNINITIALIZED, stream, utils::get_resource_ref(*env().gpu));
  RMM_CUDA_TRY(cudaMemcpyAsync(mask.data(),
                               words.data(),
                               words.size() * sizeof(std::uint32_t),
                               cudaMemcpyHostToDevice,
                               stream.get()));
  stream.sync();
  column.set_null_mask(std::move(mask), nulls);
}

}  // namespace

TEST_CASE("a NULL in any of several keys sends the row to every worker", "[exchange][operators]")
{
  workers c(3);
  exchange_spec spec;
  spec.key_columns               = {0, 1};
  spec.null_keys_to_every_worker = true;
  constexpr stream_id stream     = 11;
  constexpr int all_null_rows    = 50;
  std::vector<std::unique_ptr<sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < c.world(); ++r) {
    sources.push_back(std::make_unique<sirius_physical_exchange_source>(
      key_value_types(), 0, c.all[r].service, stream, std::set<worker_t>{0, 1, 2}, false));
  }
  // NULLs fall in different key columns: column 0 every 7th row, column 1 every 5th from row 1.
  auto const null_key0 = [](cudf::size_type i) { return i % 7 == 0; };
  auto const null_key1 = [](cudf::size_type i) { return i % 5 == 1; };
  int any_null         = 0;
  for (int i = 0; i < rows_per_batch; ++i) {
    any_null += null_key0(i) || null_key1(i) ? 1 : 0;
  }
  for (worker_t r = c.world(); r-- > 0;) {
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[r].service, stream, spec);
    auto table = std::make_unique<cudf::table>(
      sirius::get_cudf_table_view(key_value_batch(r, 0)->to_read_only()), utils::default_stream());
    auto columns = table->release();
    null_rows(*columns[0], null_key0);
    null_rows(*columns[1], null_key1);
    sink_batch(sink, gpu_batch(std::make_unique<cudf::table>(std::move(columns))));
    if (r == 0) {
      // Every row's key NULL: nothing is left to route by hash.
      auto none = std::make_unique<cudf::table>(
        cudf::slice(sirius::get_cudf_table_view(key_value_batch(0, 1)->to_read_only()),
                    {0, all_null_rows})
          .front(),
        utils::default_stream());
      auto none_columns = none->release();
      null_rows(*none_columns[0], [](cudf::size_type) { return true; });
      sink_batch(sink, gpu_batch(std::make_unique<cudf::table>(std::move(none_columns))));
    }
    sink.finalize_operator();
  }

  cudf::size_type keyed_total = 0;
  for (worker_t r = 0; r < c.world(); ++r) {
    cudf::size_type null_keyed = 0;
    auto const deadline        = std::chrono::steady_clock::now() + std::chrono::seconds{60};
    while (!sources[r]->all_ports_empty()) {
      REQUIRE(std::chrono::steady_clock::now() < deadline);
      auto data = sources[r]->get_next_task_input_data();
      if (!data) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
        continue;
      }
      for (auto const& batch :
           dynamic_cast<pipelineable_operator_data&>(*data).get_data_batches()) {
        auto const view  = sirius::get_cudf_table_view(batch->to_read_only());
        auto const keyed = cudf::drop_nulls(view, {0, 1}, utils::default_stream())->num_rows();
        null_keyed += view.num_rows() - keyed;
        keyed_total += keyed;
      }
    }
    // Row 0's first key is NULL, and each sender sends its first row to every worker as well.
    CHECK(null_keyed == (any_null + 1) * static_cast<cudf::size_type>(c.world()) + all_null_rows);
  }
  CHECK(keyed_total == (rows_per_batch - any_null) * static_cast<cudf::size_type>(c.world()));
}

TEST_CASE("an exchange sink rejects a spec that does not fit", "[exchange][operators]")
{
  workers c(2);
  auto const reject = [&](exchange_spec spec) {
    CHECK_THROWS_AS(
      sirius_physical_exchange_sink(key_value_types(), 0, c.all[0].service, 12, std::move(spec)),
      sirius::invalid_input_exception);
  };
  CHECK_THROWS_AS(sirius_physical_exchange_sink(
                    key_value_types(), 0, nullptr, 12, exchange_spec{.routing = mode::broadcast}),
                  sirius::invalid_input_exception);
  reject({.routing = mode::hash});
  reject({.routing = mode::range});
  reject({.routing = mode::broadcast, .key_columns = {0}});
  reject({.routing = mode::gather, .key_columns = {0}});
  reject({.routing = mode::hash, .key_columns = {2}});
  reject({.routing = mode::hash, .key_columns = {-1}});
  reject({.routing        = mode::hash,
          .key_columns    = {0},
          .key_cast_types = {cudf::data_type{cudf::type_id::INT64},
                             cudf::data_type{cudf::type_id::INT64}}});
  reject({.routing = mode::range, .key_columns = {0}});
  reject({.routing                   = mode::range,
          .key_columns               = {0},
          .null_keys_to_every_worker = true,
          .column_order              = {cudf::order::ASCENDING},
          .null_precedence           = {cudf::null_order::BEFORE}});
  reject({.routing = mode::broadcast, .null_keys_to_every_worker = true});
  reject({.routing = mode::gather, .target = 2});
  reject({.routing = mode::broadcast, .ordered = true});
  reject({.routing = mode::hash, .key_columns = {0}, .ordered = true});

  exchange_spec range{.routing         = mode::range,
                      .key_columns     = {0},
                      .column_order    = {cudf::order::ASCENDING},
                      .null_precedence = {cudf::null_order::BEFORE}};
  auto const boundaries = [](std::vector<std::int64_t> keys, int columns) {
    std::vector<std::unique_ptr<cudf::column>> cols;
    for (int i = 0; i < columns; ++i) {
      cols.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys));
    }
    return std::make_shared<cudf::table const>(std::move(cols));
  };
  // A range sink reads its layout's exchange boundaries when it routes a batch. Routes only:
  // nothing is sent.
  auto const route = [&](std::shared_ptr<sirius::op::sort_range_layout> layout) {
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[0].service, 12, range);
    sink.set_range_layout(std::move(layout));
    pipelineable_operator_data data{
      std::vector<std::shared_ptr<cucascade::data_batch>>{key_value_batch(0, 0)}};
    static_cast<void>(sink.execute(data, utils::default_stream()));
  };
  auto const route_by = [&](std::shared_ptr<cudf::table const> rows,
                            std::vector<double> fractions = {}) {
    auto layout = std::make_shared<sirius::op::sort_range_layout>();
    layout->set_exchange_boundaries(std::move(rows), std::move(fractions));
    route(std::move(layout));
  };
  CHECK_THROWS_AS(route_by(boundaries({1, 2}, 1)), sirius::invalid_input_exception);
  CHECK_THROWS_AS(route_by(boundaries({1}, 2)), sirius::invalid_input_exception);
  CHECK_NOTHROW(route_by(boundaries({1}, 1)));
  // Equal-key fractions: one for each boundary, in [0, 1).
  CHECK_THROWS_AS(route_by(boundaries({1}, 1), {0.5, 0.5}), sirius::invalid_input_exception);
  CHECK_THROWS_AS(route_by(boundaries({1}, 1), {1.0}), sirius::invalid_input_exception);
  CHECK_THROWS_AS(route_by(boundaries({1}, 1), {-0.5}), sirius::invalid_input_exception);
  CHECK_NOTHROW(route_by(boundaries({1}, 1), {0.5}));

  // Without its boundaries, a range sink would send every row to one worker: with no layout, and
  // with a layout whose boundaries are not set.
  CHECK_THROWS_WITH(route(nullptr),
                    Catch::Matchers::ContainsSubstring("before its boundaries are set"));
  CHECK_THROWS_WITH(route(std::make_shared<sirius::op::sort_range_layout>()),
                    Catch::Matchers::ContainsSubstring("before its boundaries are set"));
}

TEST_CASE("a waiting exchange source walks on to this worker's unfinished producer",
          "[exchange][operators]")
{
  struct producer_pipeline : sirius::pipeline::sirius_pipeline {
    using sirius_pipeline::sirius_pipeline;
    bool finished = false;
    bool is_pipeline_finished() const override { return finished; }
  };
  workers c(1);
  constexpr stream_id stream = 13;
  sirius_physical_exchange_source source(
    key_value_types(), 0, c.all[0].service, stream, {0}, false);
  stub_operator scan{sirius::op::SiriusPhysicalOperatorType::TABLE_SCAN, key_value_types(), 0};
  auto producer =
    std::make_shared<producer_pipeline>(sirius::pipeline::pipeline_build_context{nullptr, true});
  sirius::pipeline::sirius_pipeline_build_state{}.add_pipeline_operator(*producer, scan);
  cucascade::shared_data_repository repo;
  auto port          = std::make_unique<sirius::op::sirius_physical_operator::port>();
  port->type         = sirius::op::MemoryBarrierType::PIPELINE;
  port->repo         = &repo;
  port->src_pipeline = producer;
  source.add_port("default", std::move(port));

  auto hint = source.get_next_task_hint();
  REQUIRE(hint.has_value());
  CHECK(hint->hint == sirius::op::TaskCreationHint::WAITING_FOR_INPUT_DATA);
  CHECK(hint->producer == &scan);

  // Every sender has ended, but this worker's producer still runs: keep walking to it.
  c.all[0].service->close(stream, 0);
  hint = source.get_next_task_hint();
  REQUIRE(hint.has_value());
  CHECK(hint->producer == &scan);

  producer->finished = true;
  CHECK_FALSE(source.get_next_task_hint().has_value());
}

TEST_CASE("an exchange source shapes its owed empty batch like its sink's input",
          "[exchange][operators]")
{
  workers c(1);
  constexpr stream_id stream = 14;
  auto source                = duckdb::make_uniq<sirius_physical_exchange_source>(
    key_value_types(), 0, c.all[0].service, stream, std::set<worker_t>{0}, false);
  source->set_memory_space(*env().gpu);
  source->children.push_back(duckdb::make_uniq<sirius_physical_exchange_sink>(
    key_value_types(), 0, c.all[0].service, stream, exchange_spec{.routing = mode::broadcast}));
  auto& sink = source->children[0]->Cast<sirius_physical_exchange_sink>();

  // Declared BIGINT, given INT32: a producer's batches can differ from its declared types.
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(
    numeric_column(cudf::data_type{cudf::type_id::INT32}, std::vector<std::int32_t>{}));
  columns.push_back(
    numeric_column(cudf::data_type{cudf::type_id::INT32}, std::vector<std::int32_t>{}));
  sink_batch(sink, gpu_batch(std::make_unique<cudf::table>(std::move(columns))));
  sink.finalize_operator();

  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
  std::unique_ptr<sirius::op::operator_data> data;
  while (!(data = source->get_next_task_input_data())) {
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
  auto const& batches = dynamic_cast<pipelineable_operator_data&>(*data).get_data_batches();
  REQUIRE(batches.size() == 1);
  auto const view = sirius::get_cudf_table_view(batches[0]->to_read_only());
  CHECK(view.num_rows() == 0);
  CHECK(view.column(0).type().id() == cudf::type_id::INT32);
}

TEST_CASE("a MARK build exchange leaves no worker empty when any worker has rows",
          "[exchange][operators]")
{
  workers c(3);
  exchange_spec spec;
  spec.key_columns               = {0};
  spec.null_keys_to_every_worker = true;
  constexpr stream_id stream     = 15;
  std::vector<std::unique_ptr<sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < c.world(); ++r) {
    sources.push_back(std::make_unique<sirius_physical_exchange_source>(
      key_value_types(), 0, c.all[r].service, stream, std::set<worker_t>{0, 1, 2}, false));
    sources.back()->set_memory_space(*env().gpu);
  }

  SECTION("one worker has build rows")
  {
    auto const rows = GENERATE(1, rows_per_batch);
    for (worker_t r = c.world(); r-- > 0;) {
      sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[r].service, stream, spec);
      if (r == 0) {
        auto batch = key_value_batch(0, 0, rows);
        if (rows == 1) {
          // Discard the first route as a pre-publication retry would. Only
          // one worker hashes this row locally. All still need the build marker.
          pipelineable_operator_data input{{batch}};
          auto abandoned = sink.execute(input, utils::default_stream());
          utils::default_stream().sync();
        }
        sink_batch(sink, batch);
      }
      sink.finalize_operator();
    }
    std::size_t total = 0;
    for (worker_t r = 0; r < c.world(); ++r) {
      auto const got = flat(drain(*sources[r]));
      CHECK_FALSE(got.empty());
      total += got.size();
    }
    CHECK(total == rows + c.world());
  }

  SECTION("no worker has build rows")
  {
    for (worker_t r = c.world(); r-- > 0;) {
      sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[r].service, stream, spec);
      sink.finalize_operator();
    }
    for (worker_t r = 0; r < c.world(); ++r) {
      auto const tasks = drain(*sources[r]);
      REQUIRE(tasks.size() == 1);
      CHECK(tasks[0].empty());
    }
  }
}

TEST_CASE("a source's last end leaves finishing its pipeline to the task creator",
          "[exchange][operators]")
{
  workers c(1);
  constexpr stream_id stream = 16;
  sirius_physical_exchange_source source(
    key_value_types(), 0, c.all[0].service, stream, {0}, false);
  stub_operator next{sirius::op::SiriusPhysicalOperatorType::PROJECTION, key_value_types(), 0};
  auto pipeline = std::make_shared<sirius::pipeline::sirius_pipeline>(
    sirius::pipeline::pipeline_build_context{nullptr, true});
  sirius::pipeline::sirius_pipeline_build_state build;
  build.set_pipeline_source(*pipeline, source);
  build.add_pipeline_operator(*pipeline, next);
  source.set_pipeline(pipeline);

  // This worker's own end runs on_end() inline, so it is over once close() returns. A peer's runs
  // on the transport's engine thread, where finishing a pipeline would stall every stream.
  c.all[0].service->close(stream, 0);
  REQUIRE(source.all_ports_empty());
  CHECK_FALSE(pipeline->is_pipeline_finished());
  // What the task creator does on its own thread once the source has nothing left to run.
  pipeline->update_pipeline_status(false);
  CHECK(pipeline->is_pipeline_finished());
}

TEST_CASE("range exchange cuts the rows equal to a boundary by its fraction",
          "[exchange][operators]")
{
  workers c(2);
  stream_id const stream = 14;
  exchange_spec spec;
  spec.routing         = mode::range;
  spec.key_columns     = {0};
  spec.column_order    = {cudf::order::ASCENDING};
  spec.null_precedence = {cudf::null_order::BEFORE};
  std::vector<std::unique_ptr<sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < c.world(); ++r) {
    sources.push_back(std::make_unique<sirius_physical_exchange_source>(
      key_value_types(), 0, c.all[r].service, stream, std::set<worker_t>{0, 1}, false));
  }
  // Each worker's sorted batch: 500 keys below 7, 1,000 rows of key 7, 500 keys above it.
  static constexpr std::int64_t boundary = 7;
  auto const batch_of                    = [](worker_t worker) {
    std::vector<std::int64_t> keys;
    for (std::int64_t k = 0; k < 500; ++k) {
      keys.push_back(k - 1'000);
    }
    keys.insert(keys.end(), 1'000, boundary);
    for (std::int64_t k = 0; k < 500; ++k) {
      keys.push_back(boundary + 1 + k);
    }
    std::vector<std::int32_t> values(keys.size(), static_cast<std::int32_t>(worker));
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys));
    columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT32}, values));
    return gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
  };
  for (worker_t r = c.world(); r-- > 0;) {
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[r].service, stream, spec);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(
      numeric_column(cudf::data_type{cudf::type_id::INT64}, std::vector<std::int64_t>{boundary}));
    // A quarter of the rows equal to the boundary go to worker 0, the rest to worker 1.
    auto layout = std::make_shared<sirius::op::sort_range_layout>();
    layout->set_exchange_boundaries(std::make_shared<cudf::table>(std::move(cols)), {0.25});
    sink.set_range_layout(std::move(layout));
    sink_batch(sink, batch_of(r));
    sink.finalize_operator();
  }

  auto const low   = flat(drain(*sources[0]));
  auto const high  = flat(drain(*sources[1]));
  auto const count = [](std::vector<std::int64_t> const& keys, auto pred) {
    return static_cast<std::size_t>(std::count_if(keys.begin(), keys.end(), pred));
  };
  auto const below = [](std::int64_t k) { return k < boundary; };
  auto const equal = [](std::int64_t k) { return k == boundary; };
  auto const above = [](std::int64_t k) { return k > boundary; };
  // 250 of each batch's 1,000 equal rows go below the cut, whatever the batch's rounding offset.
  CHECK(count(low, below) == 1'000);
  CHECK(count(low, equal) == 500);
  CHECK(count(low, above) == 0);
  CHECK(count(high, below) == 0);
  CHECK(count(high, equal) == 1'500);
  CHECK(count(high, above) == 1'000);
}

TEST_CASE("range exchange cuts the NULLs equal to a NULL boundary by its fraction",
          "[exchange][operators]")
{
  workers c(2);
  stream_id const stream = 15;
  // DESC NULLS LAST: cuDF's NULL order is relative to the column's, so BEFORE on a descending key.
  exchange_spec spec;
  spec.routing         = mode::range;
  spec.key_columns     = {0};
  spec.column_order    = {cudf::order::DESCENDING};
  spec.null_precedence = {cudf::null_order::BEFORE};
  std::vector<std::unique_ptr<sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < c.world(); ++r) {
    sources.push_back(std::make_unique<sirius_physical_exchange_source>(
      key_value_types(), 0, c.all[r].service, stream, std::set<worker_t>{0, 1}, false));
  }
  // Each worker's sorted batch: 500 descending keys, then 1,000 NULLs.
  static constexpr cudf::size_type valid_rows = 500;
  static constexpr cudf::size_type null_keys  = 1'000;
  auto const batch_of                         = [](worker_t worker) {
    std::vector<std::int64_t> keys(valid_rows + null_keys, 0);
    for (cudf::size_type k = 0; k < valid_rows; ++k) {
      keys[k] = valid_rows - k;
    }
    std::vector<std::int32_t> values(keys.size(), static_cast<std::int32_t>(worker));
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys));
    columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT32}, values));
    null_rows(*columns[0], [](cudf::size_type i) { return i >= valid_rows; });
    return gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
  };
  for (worker_t r = c.world(); r-- > 0;) {
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[r].service, stream, spec);
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(
      numeric_column(cudf::data_type{cudf::type_id::INT64}, std::vector<std::int64_t>{0}));
    null_rows(*cols[0], [](cudf::size_type) { return true; });
    // A quarter of the NULLs go to worker 0, after every key, and the rest to worker 1.
    auto layout = std::make_shared<sirius::op::sort_range_layout>();
    layout->set_exchange_boundaries(std::make_shared<cudf::table>(std::move(cols)), {0.25});
    sink.set_range_layout(std::move(layout));
    sink_batch(sink, batch_of(r));
    sink.finalize_operator();
  }

  for (worker_t r = 0; r < c.world(); ++r) {
    CAPTURE(r);
    cudf::size_type keyed = 0;
    cudf::size_type nulls = 0;
    auto const deadline   = std::chrono::steady_clock::now() + std::chrono::seconds{60};
    while (!sources[r]->all_ports_empty()) {
      REQUIRE(std::chrono::steady_clock::now() < deadline);
      auto data = sources[r]->get_next_task_input_data();
      if (!data) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
        continue;
      }
      for (auto const& batch :
           dynamic_cast<pipelineable_operator_data&>(*data).get_data_batches()) {
        auto const keys = sirius::get_cudf_table_view(batch->to_read_only()).column(0);
        nulls += keys.null_count();
        keyed += keys.size() - keys.null_count();
      }
    }
    // 250 of each batch's 1,000 NULLs go below the cut, whatever the batch's rounding offset.
    CHECK(keyed == (r == 0 ? 2 * valid_rows : 0));
    CHECK(nulls == (r == 0 ? 2 * null_keys / 4 : 2 * null_keys * 3 / 4));
  }
}
