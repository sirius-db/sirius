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
// hash, range, broadcast, gather and ghost routing, ordered gather, early arrivals, and failure.

#include "catch.hpp"
#include "exchange/all_gather.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/exchange_test_utils.hpp"
#include "exchange/loopback_fabric.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "helper/type_conversions.hpp"
#include "op/partition/gpu_partition_impl.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "op/sirius_physical_gpu_values.hpp"
#include "op/sirius_physical_merge_sort.hpp"
#include "op/sirius_physical_top_n_merge.hpp"
#include "op/sirius_physical_ungrouped_aggregate_merge.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "planner/distributed_plan.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "sirius/exception.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/rolling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/table/table.hpp>

#include <rmm/device_buffer.hpp>

#include <cucascade/data/data_repository.hpp>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <future>
#include <limits>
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

/// Workers in one process, each with an exchange service over the loopback fabric.
struct workers {
  struct one {
    std::unique_ptr<frame_ring> send;
    std::unique_ptr<frame_ring> recv;
    std::unique_ptr<fabric> fab;
    std::shared_ptr<exchange_service> service;
  };
  loopback_hub hub;
  std::vector<one> all;

  workers(worker_t world,
          loopback_hub::options opts,
          cucascade::memory::memory_space* host               = env().host,
          sirius::exchange::transport::options transport_opts = {})
    : hub(world, opts), all(world)
  {
    for (worker_t r = 0; r < world; ++r) {
      auto& o   = all[r];
      o.send    = std::make_unique<frame_ring>(4, 64 * KiB);
      o.recv    = std::make_unique<frame_ring>(8, 64 * KiB);
      o.fab     = hub.attach(r, *o.send, *o.recv);
      o.service = std::make_shared<exchange_service>(
        *o.fab, *o.send, *o.recv, *env().gpu, host, transport_opts);
    }
  }
  explicit workers(worker_t world) : workers(world, loopback_hub::options{}) {}
  ~workers()
  {
    for (auto& o : all) {
      o.service.reset();
    }
  }
  [[nodiscard]] worker_t world() const { return static_cast<worker_t>(all.size()); }
};

duckdb::vector<sirius::logical_type> key_value_types()
{
  return sirius::from_duckdb_vec(
    duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::BIGINT, duckdb::LogicalType::INTEGER});
}

/// Worker @p worker's batch @p i: keys worker * 1e6 + i * rows_per_batch + [0, rows), value =
/// worker.
std::shared_ptr<cucascade::data_batch> key_value_batch(worker_t worker, int i)
{
  std::vector<std::int64_t> keys(rows_per_batch);
  std::vector<std::int32_t> values(rows_per_batch, static_cast<std::int32_t>(worker));
  for (int k = 0; k < rows_per_batch; ++k) {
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
      sink.set_range_boundaries(std::make_shared<cudf::table>(std::move(cols)));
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

struct stub_operator : sirius::op::sirius_physical_operator {
  using sirius_physical_operator::sirius_physical_operator;
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }
};

/// What a stream brought one worker: each sender's batches by their number, which is their send
/// order whatever order they arrive in, and the senders that have ended.
struct received : sirius::exchange::inbound {
  std::mutex mutex;
  std::map<worker_t, std::map<std::uint64_t, std::shared_ptr<cucascade::data_batch>>> batches;
  std::set<worker_t> ended;

  void on_batch(worker_t from,
                std::uint64_t number,
                std::shared_ptr<cucascade::data_batch> data) override
  {
    std::lock_guard lock{mutex};
    batches[from].emplace(number, std::move(data));
  }
  void on_end(worker_t from) override
  {
    std::lock_guard lock{mutex};
    ended.insert(from);
  }
  void on_error(std::exception_ptr) override {}
};

std::vector<std::shared_ptr<received>> receive_on_every_worker(workers& c, stream_id stream)
{
  std::vector<std::shared_ptr<received>> all;
  for (auto& worker : c.all) {
    all.push_back(std::make_shared<received>());
    worker.service->attach(stream, all.back());
  }
  return all;
}

/// Returns once every worker has ended its stream to @p here; nothing arrives after that.
void wait_for_every_end(received& here, worker_t world)
{
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{60};
  for (;;) {
    {
      std::lock_guard lock{here.mutex};
      if (here.ended.size() == world) { return; }
    }
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
}

cudf::table_view view_of(cucascade::data_batch& batch)
{
  auto ro = batch.to_read_only();
  REQUIRE(ro.get_current_tier() == Tier::GPU);
  if (cudaEvent_t writer = ro.get_writer_event()) { cudaEventSynchronize(writer); }
  return sirius::get_cudf_table_view(ro);
}

/// Rows of (key BIGINT, value INTEGER).
std::unique_ptr<cudf::table> key_value_table(std::vector<std::int64_t> const& keys,
                                             std::vector<std::int32_t> const& values)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys));
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT32}, values));
  return std::make_unique<cudf::table>(std::move(columns));
}

std::shared_ptr<cudf::table const> boundary_table(std::vector<std::int64_t> const& keys)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys));
  return std::make_shared<cudf::table const>(std::move(columns));
}

struct rows_with_ghosts {
  std::unique_ptr<cudf::table> rows;
  cudf::size_type first_own;  ///< Where the worker's own rows start in `rows`.
};

/// pre_ghost ++ own ++ post_ghost for worker @p r: the ghost rows lower workers sent it, in worker
/// order, then its own rows, then the ghost rows higher workers sent it.
rows_with_ghosts add_ghosts(received& ghosts, worker_t r, worker_t world, cudf::table_view own)
{
  std::vector<cudf::table_view> parts;
  cudf::size_type first_own = 0;
  for (worker_t from = 0; from < world; ++from) {
    if (from == r) {
      parts.push_back(own);
      continue;
    }
    for (auto const& [number, batch] : ghosts.batches[from]) {
      parts.push_back(view_of(*batch));
      if (from < r) { first_own += parts.back().num_rows(); }
    }
  }
  return {cudf::concatenate(parts), first_own};
}

/// cuDF's `SUM(value) OVER (ORDER BY key RANGE BETWEEN preceding PRECEDING AND following
/// FOLLOWING)` over @p rows of (key, value), sorted on key.
std::vector<std::int64_t> range_frame_sums(cudf::table_view rows,
                                           std::int64_t preceding,
                                           std::int64_t following)
{
  cudf::numeric_scalar<std::int64_t> const before{preceding};
  cudf::numeric_scalar<std::int64_t> const after{following};
  std::vector<cudf::rolling_request> requests;
  requests.push_back({rows.column(1), 1, cudf::make_sum_aggregation<cudf::rolling_aggregation>()});
  auto const sums = cudf::grouped_range_rolling_window(cudf::table_view{},
                                                       rows.column(0),
                                                       cudf::order::ASCENDING,
                                                       cudf::null_order::BEFORE,
                                                       cudf::bounded_closed{before},
                                                       cudf::bounded_closed{after},
                                                       requests);
  return utils::copy_column_to_host<std::int64_t>(sums->view().column(0));
}

/// cuDF's `SUM(value) OVER (ROWS BETWEEN preceding PRECEDING AND following FOLLOWING)` over
/// @p rows of (key, value).
std::vector<std::int64_t> rows_frame_sums(cudf::table_view rows,
                                          cudf::size_type preceding,
                                          cudf::size_type following)
{
  // cuDF counts the current row in its preceding window.
  auto const sums = cudf::rolling_window(rows.column(1),
                                         preceding + 1,
                                         following,
                                         1,
                                         *cudf::make_sum_aggregation<cudf::rolling_aggregation>());
  return utils::copy_column_to_host<std::int64_t>(sums->view());
}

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

TEST_CASE("ghost exchange sends each worker the rows its RANGE frames reach, and no others",
          "[exchange][operators]")
{
  // Worker r holds the keys r * 1e6 + [0, 4000) in two batches, between the boundaries 1e6, 2e6
  // and 3e6. The narrow frame reaches the nearest rows of a neighbour. The wide one reaches every
  // row below a worker, and above it past its neighbour's whole range.
  auto const [preceding, following] =
    GENERATE(table<std::int64_t, std::int64_t>({{998'500, 300}, {3'000'000, 1'001'000}}));
  workers c(4);
  int const batches = 2;
  std::vector<std::int64_t> const boundaries{1'000'000, 2'000'000, 3'000'000};
  exchange_spec spec{.routing         = mode::ghost,
                     .key_columns     = {0},
                     .column_order    = {cudf::order::ASCENDING},
                     .null_precedence = {cudf::null_order::BEFORE},
                     .preceding       = preceding,
                     .following       = following};
  auto const ghosts = receive_on_every_worker(c, 40);
  for (worker_t r = 0; r < c.world(); ++r) {
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[r].service, 40, spec);
    sink.set_range_boundaries(boundary_table(boundaries));
    for (int i = 0; i < batches; ++i) {
      sink_batch(sink, key_value_batch(r, i));
    }
    sink.finalize_operator();
  }

  for (worker_t to = 0; to < c.world(); ++to) {
    // The end of every worker's stream arrives, its own included.
    wait_for_every_end(*ghosts[to], c.world());
    for (worker_t from = 0; from < c.world(); ++from) {
      // Worker `to` owns the keys from boundary to - 1 to boundary to. Its frames start
      // `preceding` below the first and end `following` above the last.
      std::vector<std::int64_t> want;
      std::size_t want_batches = 0;
      for (int i = 0; i < batches && from != to; ++i) {
        auto const before = want.size();
        for (auto const k : keys_of(*key_value_batch(from, i))) {
          if (from < to ? k >= boundaries[to - 1] - preceding : k < boundaries[to] + following) {
            want.push_back(k);
          }
        }
        if (want.size() > before) { ++want_batches; }
      }
      std::vector<std::int64_t> got;
      for (auto const& [number, batch] : ghosts[to]->batches[from]) {
        auto k = keys_of(*batch);
        got.insert(got.end(), k.begin(), k.end());
      }
      CHECK(got == want);
      // A batch with no row in reach sends nothing, and neither does a worker to itself.
      CHECK(ghosts[to]->batches[from].size() == want_batches);
    }
  }
  if (preceding < 1'000'000) {
    // Worker 1 gets worker 0's keys from 1500 on, and worker 0 the first 300 of worker 1.
    CHECK(ghosts[1]->batches[0].size() == 2);
    CHECK(ghosts[0]->batches[1].size() == 1);
    // Out of reach: workers 2 and 3 get nothing from worker 0, and worker 0 nothing from them.
    for (worker_t far : {worker_t{2}, worker_t{3}}) {
      CHECK(ghosts[far]->batches[0].empty());
      CHECK(ghosts[0]->batches[far].empty());
    }
  } else {
    // Worker 3 gets every row of the three workers below it.
    CHECK(ghosts[3]->batches[0].size() == 2);
    // Worker 0 gets all of worker 1 and, past it, worker 2's first 1000 keys.
    CHECK(ghosts[0]->batches[1].size() == 2);
    CHECK(ghosts[0]->batches[2].size() == 1);
  }
}

TEST_CASE("workers evaluate a RANGE frame over their own rows and their ghost rows",
          "[exchange][operators]")
{
  struct frame {
    std::vector<std::int64_t> boundaries;
    std::int64_t preceding;
    std::int64_t following;
  };
  auto const f = GENERATE(
    // Equal keys at each boundary, and the keys 7 and 12 at a boundary moved by an offset.
    frame{{10, 20, 40}, 3, 2},
    // Worker 1's range, from 20 to 20, is empty: workers 0 and 2 reach each other past it.
    frame{{20, 20, 40}, 3, 2},
    // Wider than worker 1's whole range, from 10 to 20.
    frame{{10, 20, 40}, 15, 12});
  std::vector<std::int64_t> const keys{1,  3,  3,  7,  9,  10, 10, 10, 12, 15, 18, 19, 20, 20, 20,
                                       21, 22, 22, 25, 26, 30, 30, 31, 35, 38, 40, 40, 41, 47, 50};
  std::vector<std::int32_t> values(keys.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<std::int32_t>((i + 1) * (i + 1));
  }
  auto const whole = key_value_table(keys, values);
  // Each worker's range of the sorted rows, cut as the range exchange cuts them: a key equal to a
  // boundary goes to the higher worker.
  std::vector<cudf::size_type> cut{0};
  for (auto const boundary : f.boundaries) {
    cut.push_back(static_cast<cudf::size_type>(
      std::lower_bound(keys.begin(), keys.end(), boundary) - keys.begin()));
  }
  cut.push_back(whole->num_rows());

  workers c(4);
  exchange_spec spec{.routing         = mode::ghost,
                     .key_columns     = {0},
                     .column_order    = {cudf::order::ASCENDING},
                     .null_precedence = {cudf::null_order::BEFORE},
                     .preceding       = f.preceding,
                     .following       = f.following};
  auto const ghosts = receive_on_every_worker(c, 41);
  std::vector<std::shared_ptr<cucascade::data_batch>> own;
  for (worker_t r = 0; r < c.world(); ++r) {
    auto const range = cudf::slice(whole->view(), {cut[r], cut[r + 1]}).front();
    own.push_back(gpu_batch(std::make_unique<cudf::table>(range)));
    sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[r].service, 41, spec);
    sink.set_range_boundaries(boundary_table(f.boundaries));
    sink_batch(sink, own[r]);
    sink.finalize_operator();
  }

  std::vector<std::int64_t> got;
  for (worker_t r = 0; r < c.world(); ++r) {
    wait_for_every_end(*ghosts[r], c.world());
    auto const mine              = view_of(*own[r]);
    auto const [rows, first_own] = add_ghosts(*ghosts[r], r, c.world(), mine);
    auto const sums              = range_frame_sums(rows->view(), f.preceding, f.following);
    // Only its own rows' results are complete, and only they are kept.
    got.insert(got.end(), sums.begin() + first_own, sums.begin() + first_own + mine.num_rows());
  }
  CHECK(got == range_frame_sums(whole->view(), f.preceding, f.following));
  // The first row with key 10, under 3 PRECEDING and 2 FOLLOWING: the six rows with keys 7 to 12.
  if (f.preceding == 3) { CHECK(got[5] == 16 + 25 + 36 + 49 + 64 + 81); }
}

TEST_CASE("a ghost exchange in a world of one sends nothing", "[exchange][operators]")
{
  workers c(1);
  auto const ghosts = receive_on_every_worker(c, 42);
  sirius_physical_exchange_sink sink(key_value_types(),
                                     0,
                                     c.all[0].service,
                                     42,
                                     exchange_spec{.routing         = mode::ghost,
                                                   .key_columns     = {0},
                                                   .column_order    = {cudf::order::ASCENDING},
                                                   .null_precedence = {cudf::null_order::BEFORE},
                                                   .preceding       = 3,
                                                   .following       = 2});
  // As after a sort on one worker, which sets no boundaries.
  sink_batch(sink, key_value_batch(0, 0));
  sink.finalize_operator();
  wait_for_every_end(*ghosts[0], 1);
  CHECK(ghosts[0]->batches[0].empty());
}

TEST_CASE("senders work out the ghost rows of a ROWS frame from all-gathered row counts",
          "[exchange][operators]")
{
  // ROWS BETWEEN 3 PRECEDING AND 2 FOLLOWING over 12 sorted rows, of which the workers hold 6, 1,
  // 0 and 5. A sort's boundaries do not say how many rows a worker holds, so the workers
  // all-gather their row counts first. Each sender then knows what the others need of it:
  // worker 3's three preceding rows are worker 1's one row and the last two of worker 0.
  constexpr cudf::size_type preceding = 3;
  constexpr cudf::size_type following = 2;
  std::vector<cudf::size_type> const cut{0, 6, 7, 7, 12};
  std::vector<std::int64_t> keys(cut.back());
  std::iota(keys.begin(), keys.end(), 0);
  std::vector<std::int32_t> values(keys.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<std::int32_t>((i + 1) * (i + 1));
  }
  auto const whole = key_value_table(keys, values);

  workers c(4);
  auto const ghosts = receive_on_every_worker(c, 44);
  std::vector<cudf::table_view> own;
  for (worker_t r = 0; r < c.world(); ++r) {
    own.push_back(cudf::slice(whole->view(), {cut[r], cut[r + 1]}).front());
  }
  std::vector<std::future<void>> senders;
  for (worker_t self = 0; self < c.world(); ++self) {
    senders.push_back(std::async(std::launch::async, [&, self] {
      auto& service   = *c.all[self].service;
      auto const mine = own[self];
      std::vector<std::unique_ptr<cudf::column>> count;
      count.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64},
                                     std::vector<std::int64_t>{mine.num_rows()}));
      auto const gathered =
        sirius::exchange::all_gather(service,
                                     43,
                                     gpu_batch(std::make_unique<cudf::table>(std::move(count))),
                                     *env().gpu,
                                     utils::default_stream(),
                                     std::chrono::seconds{30});
      std::vector<cudf::size_type> held;
      for (auto const& one : gathered) {
        auto const column = sirius::get_cudf_table_view(one->to_read_only()).column(0);
        held.push_back(static_cast<cudf::size_type>(
          utils::copy_column_to_host<std::int64_t>(column, utils::default_stream()).front()));
      }
      for (worker_t to = 0; to < c.world(); ++to) {
        if (to != self && held[to] > 0) {
          // The rows of the workers between the two are nearer to `to` and fill its frames
          // first; this worker sends what is still missing, from its end that faces `to`.
          auto const between = std::accumulate(
            held.begin() + std::min(self, to) + 1, held.begin() + std::max(self, to), 0);
          auto const reach =
            std::min(mine.num_rows(), (self < to ? preceding : following) - between);
          if (reach > 0) {
            auto const end   = self < to ? mine.num_rows() : reach;
            auto const slice = cudf::slice(mine, {end - reach, end}).front();
            service.send(44, to, gpu_batch(std::make_unique<cudf::table>(slice)));
          }
        }
        service.close(44, to);
      }
    }));
  }
  for (auto& sender : senders) {
    sender.get();
  }

  std::vector<std::int64_t> got;
  for (worker_t r = 0; r < c.world(); ++r) {
    wait_for_every_end(*ghosts[r], c.world());
    auto const [rows, first_own] = add_ghosts(*ghosts[r], r, c.world(), own[r]);
    auto const sums              = rows_frame_sums(rows->view(), preceding, following);
    got.insert(got.end(), sums.begin() + first_own, sums.begin() + first_own + own[r].num_rows());
  }
  CHECK(got == rows_frame_sums(whole->view(), preceding, following));
  // No worker is sent more than its frames need. Worker 3's three preceding rows are worker 1's
  // one and two of worker 0; worker 0's two following rows are worker 1's one and one of
  // worker 3. The empty worker 2 is sent nothing.
  auto const sent = [&](worker_t from, worker_t to) {
    cudf::size_type rows = 0;
    for (auto const& [number, batch] : ghosts[to]->batches[from]) {
      rows += view_of(*batch).num_rows();
    }
    return rows;
  };
  CHECK(sent(0, 3) == 2);
  CHECK(sent(1, 3) == 1);
  CHECK(sent(1, 0) == 1);
  CHECK(sent(3, 0) == 1);
  for (worker_t from = 0; from < c.world(); ++from) {
    CHECK(sent(from, 2) == 0);
  }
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
  sirius::op::sirius_physical_ungrouped_aggregate_merge aggregate(
    key_value_types(), {}, 0, duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES);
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
  sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[0].service, 12, range);
  auto const boundaries = [](std::vector<std::int64_t> keys, int columns) {
    std::vector<std::unique_ptr<cudf::column>> cols;
    for (int i = 0; i < columns; ++i) {
      cols.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys));
    }
    return std::make_shared<cudf::table const>(std::move(cols));
  };
  CHECK_THROWS_AS(sink.set_range_boundaries(nullptr), sirius::invalid_input_exception);
  CHECK_THROWS_AS(sink.set_range_boundaries(boundaries({1, 2}, 1)),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(sink.set_range_boundaries(boundaries({1}, 2)), sirius::invalid_input_exception);
  CHECK_NOTHROW(sink.set_range_boundaries(boundaries({1}, 1)));

  // Without its boundaries, a range sink would send every row to one worker.
  sirius_physical_exchange_sink unbounded(key_value_types(), 0, c.all[0].service, 13, range);
  CHECK_THROWS_WITH(sink_batch(unbounded, key_value_batch(0, 0)),
                    Catch::Matchers::ContainsSubstring("before its boundaries are set"));

  // Ghost routing takes one ascending BIGINT key and offsets of 0 or more.
  exchange_spec const ghost{.routing         = mode::ghost,
                            .key_columns     = {0},
                            .column_order    = {cudf::order::ASCENDING},
                            .null_precedence = {cudf::null_order::BEFORE},
                            .preceding       = 3,
                            .following       = 2};
  reject({.routing = mode::ghost});
  reject({.routing = mode::ghost, .key_columns = {0}});
  reject({.routing         = mode::ghost,
          .key_columns     = {0, 0},
          .column_order    = {cudf::order::ASCENDING, cudf::order::ASCENDING},
          .null_precedence = {cudf::null_order::BEFORE, cudf::null_order::BEFORE}});
  auto bad        = ghost;
  bad.key_columns = {1};  // an INTEGER column
  reject(bad);
  bad              = ghost;
  bad.column_order = {cudf::order::DESCENDING};
  reject(bad);
  bad           = ghost;
  bad.preceding = -1;
  reject(bad);
  bad           = ghost;
  bad.following = -1;
  reject(bad);

  // Worker 0 sends up from the boundary less `preceding`, worker 1 down to the boundary plus
  // `following`: neither may pass the limits of the key's type.
  for (worker_t r = 0; r < c.world(); ++r) {
    sirius_physical_exchange_sink ghost_sink(key_value_types(), 0, c.all[r].service, 14, ghost);
    CHECK_NOTHROW(ghost_sink.set_range_boundaries(boundary_table({100})));
    auto const limit = r == 0 ? std::numeric_limits<std::int64_t>::min() + 2
                              : std::numeric_limits<std::int64_t>::max() - 1;
    CHECK_THROWS_WITH(ghost_sink.set_range_boundaries(boundary_table({limit})),
                      Catch::Matchers::ContainsSubstring("past the limits of BIGINT"));
  }
  sirius_physical_exchange_sink ghost_sink(key_value_types(), 0, c.all[0].service, 14, ghost);
  std::vector<std::unique_ptr<cudf::column>> null_key;
  null_key.push_back(
    numeric_column(cudf::data_type{cudf::type_id::INT64}, std::vector<std::int64_t>{100}));
  null_every_seventh(*null_key.back(), utils::default_stream());
  CHECK_THROWS_WITH(
    ghost_sink.set_range_boundaries(std::make_shared<cudf::table const>(std::move(null_key))),
    Catch::Matchers::ContainsSubstring("without NULLs"));
  ghost_sink.set_range_boundaries(boundary_table({100}));
  auto null_keys = key_value_table({1, 2, 3}, {1, 2, 3});
  null_every_seventh(null_keys->get_column(0), utils::default_stream());
  CHECK_THROWS_WITH(sink_batch(ghost_sink, gpu_batch(std::move(null_keys))),
                    Catch::Matchers::ContainsSubstring("no NULL keys"));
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
    for (worker_t r = c.world(); r-- > 0;) {
      sirius_physical_exchange_sink sink(key_value_types(), 0, c.all[r].service, stream, spec);
      if (r == 0) { sink_batch(sink, key_value_batch(0, 0)); }
      sink.finalize_operator();
    }
    std::size_t total = 0;
    for (worker_t r = 0; r < c.world(); ++r) {
      auto const got = flat(drain(*sources[r]));
      CHECK_FALSE(got.empty());
      total += got.size();
    }
    CHECK(total == rows_per_batch + c.world());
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
