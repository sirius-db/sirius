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

// Collectives over the exchange, every worker in one process on a loopback fabric: all-gather,
// SORT_SAMPLE computing the same range boundaries on every worker for a distributed sort, and Bloom
// filters accumulated from multi-partition builds merged across workers.

#include "catch.hpp"
#include "data/spill_io_stats.hpp"
#include "exchange/all_gather.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/exchange_test_utils.hpp"
#include "exchange/loopback_fabric.hpp"
#include "helper/type_conversions.hpp"
#include "log/sink.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/distributed/bloom_all_gather_merge.hpp"
#include "op/distributed/sample_all_gather_boundaries.hpp"
#include "op/distributed/sort_range_sizing.hpp"
#include "op/dynamic_filter/complete_build_inventory.hpp"
#include "op/dynamic_filter/dynamic_filter_publisher.hpp"
#include "op/dynamic_filter/sirius_dynamic_filter.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "op/sirius_physical_sort_partition.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "operator/partitioned_join_test_utils.hpp"
#include "operator/sort_range_test_utils.hpp"
#include "planner/distributed_plan.hpp"
#include "sirius/exception.hpp"

#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <duckdb/planner/expression/bound_reference_expression.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace sirius::test::exchange_utils;
using sirius::exchange::exchange_service;
using sirius::op::exchange_spec;
using sirius::op::pipelineable_operator_data;
using sirius::op::sirius_physical_sort_sample;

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

  explicit workers(worker_t world, sirius::exchange::transport::options const& opts = {})
    : hub(world), all(world)
  {
    for (worker_t r = 0; r < world; ++r) {
      auto& o = all[r];
      o.send  = std::make_unique<frame_ring>(4, 64 * KiB);
      o.recv  = std::make_unique<frame_ring>(8, 64 * KiB);
      o.fab   = hub.attach(r, *o.send, *o.recv);
      o.service =
        std::make_shared<exchange_service>(*o.fab, *o.send, *o.recv, *env().gpu, env().host, opts);
    }
  }
  ~workers()
  {
    for (auto& o : all) {
      o.service.reset();
    }
  }
};

/// Runs @p work(worker) on one thread per worker, all at once; rethrows the first failure.
template <typename Work>
void on_every_worker(worker_t world, Work work)
{
  std::vector<std::exception_ptr> errors(world);
  std::vector<std::thread> threads;
  for (worker_t r = 0; r < world; ++r) {
    threads.emplace_back([&, r] {
      try {
        work(r);
      } catch (...) {
        errors[r] = std::current_exception();
      }
    });
  }
  for (auto& t : threads) {
    t.join();
  }
  for (auto const& e : errors) {
    if (e) { std::rethrow_exception(e); }
  }
}

/// A sorted INT64 column: @p rows keys from @p first, @p step apart.
std::unique_ptr<cudf::table> keys_table(std::int64_t first, std::int64_t step, int rows)
{
  std::vector<std::int64_t> keys(rows);
  for (int i = 0; i < rows; ++i) {
    keys[i] = first + step * i;
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys));
  return std::make_unique<cudf::table>(std::move(columns));
}

std::shared_ptr<cucascade::data_batch> keys_batch(std::int64_t first, std::int64_t step, int rows)
{
  return gpu_batch(keys_table(first, step, rows));
}

/// An INT64 batch of @p keys, which the caller gives sorted.
std::shared_ptr<cucascade::data_batch> batch_of(std::vector<std::int64_t> const& keys)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys));
  return gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
}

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

std::vector<std::int64_t> keys_of(cucascade::data_batch& batch)
{
  auto ro = batch.to_read_only();
  REQUIRE(ro.get_current_tier() == Tier::GPU);
  if (cudaEvent_t writer = ro.get_writer_event()) { cudaEventSynchronize(writer); }
  return utils::copy_column_to_host<std::int64_t>(sirius::get_cudf_table_view(ro).column(0));
}

std::vector<std::int64_t> keys_of(cudf::table const& table)
{
  cudaDeviceSynchronize();
  return utils::copy_column_to_host<std::int64_t>(table.view().column(0));
}

/// Largest merge when the receiver's sample keys are [0, past) and size_below gives the
/// cumulative rows or bytes at a cut's fractional rank.
std::uint64_t largest_merge_size(sirius::op::sort_boundaries const& cuts, int past, auto size_below)
{
  REQUIRE(cuts.table);
  auto const keys        = keys_of(*cuts.table);
  std::uint64_t previous = 0, largest = 0;
  for (std::size_t i = 0; i + 1 < cuts.num_partitions; ++i) {
    auto const key          = keys[cuts.rows.empty() ? i : cuts.rows[i]];
    auto const fraction     = cuts.equal_key_fractions.empty() ? 0.0 : cuts.equal_key_fractions[i];
    std::uint64_t const end = size_below(key + fraction);
    largest                 = std::max(largest, end - previous);
    previous                = end;
  }
  std::uint64_t const total = size_below(past);
  return std::max(largest, total - previous);
}

duckdb::vector<sirius::logical_type> key_types()
{
  return sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::BIGINT});
}

/// What a SORT_SAMPLE's sample_all_gather_boundaries is built from, besides the sort order.
struct distributed_sampling {
  std::shared_ptr<exchange_service> service;
  sirius::exchange::stream_id stream{0};
  cucascade::memory::memory_space* gpu{nullptr};
  sirius::op::sample_all_gather_boundaries::set_exchange_boundaries_fn set_exchange_boundaries;
};

/// A SORT_SAMPLE on column 0, ascending unless told otherwise, with partitions small enough that
/// a worker keeps several.
std::unique_ptr<sirius_physical_sort_sample> make_local_sample(
  duckdb::OrderType order            = duckdb::OrderType::ASCENDING,
  duckdb::OrderByNullType nulls      = duckdb::OrderByNullType::NULLS_FIRST,
  sirius::op::split_equal_keys split = sirius::op::split_equal_keys::no)
{
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.emplace_back(order,
                      nulls,
                      duckdb::make_uniq<duckdb::BoundReferenceExpression>(
                        duckdb::LogicalType::BIGINT, duckdb::idx_t{0}));
  return std::make_unique<sirius_physical_sort_sample>(key_types(),
                                                       std::move(orders),
                                                       /*estimated_cardinality=*/60'000,
                                                       split,
                                                       /*sort_sample_bytes=*/1 << 20,
                                                       /*max_partition_bytes=*/64 * KiB);
}

/// make_local_sample(), ascending, with the given split of rows equal to a boundary.
std::unique_ptr<sirius_physical_sort_sample> make_local_sample(sirius::op::split_equal_keys split)
{
  return make_local_sample(
    duckdb::OrderType::ASCENDING, duckdb::OrderByNullType::NULLS_FIRST, split);
}

/// make_local_sample(), taking its boundaries from every worker's sample.
std::unique_ptr<sirius_physical_sort_sample> make_sample(
  distributed_sampling sampling,
  duckdb::OrderType order       = duckdb::OrderType::ASCENDING,
  duckdb::OrderByNullType nulls = duckdb::OrderByNullType::NULLS_FIRST)
{
  auto sample = make_local_sample(order, nulls);
  sample->set_cross_worker_boundaries(std::make_shared<sirius::op::sample_all_gather_boundaries>(
    std::move(sampling.service),
    sampling.stream,
    *sampling.gpu,
    std::vector<cudf::order>{sirius::op::to_cudf_order(order)},
    std::vector<cudf::null_order>{sirius::op::to_cudf_null_order(order, nulls)},
    std::move(sampling.set_exchange_boundaries)));
  return sample;
}

/// The hook make_sample() set on @p sample.
sirius::op::sample_all_gather_boundaries const& gathering(sirius_physical_sort_sample const& sample)
{
  return dynamic_cast<sirius::op::sample_all_gather_boundaries const&>(
    *sample.cross_worker_boundaries());
}

/// As a worker's SORT_KEY_SAMPLE does: keeps the key rows of each sorted batch of @p input for
/// @p sample.
void hand_over(sirius_physical_sort_sample& sample,
               cucascade::shared_data_repository& repo,
               std::vector<std::shared_ptr<cucascade::data_batch>> const& input)
{
  sirius::test::sort_range::keep_key_rows(sample, input, utils::default_stream());
  for (auto const& batch : input) {
    repo.add_data_batch(batch);
  }
  sirius::test::sort_range::attach_finished_input(sample, repo);
}

/// Runs one of @p sample's two boundary tasks, which take no batch: the first gives this worker's
/// sample, the second makes the boundaries from every worker's.
void run_boundary_task(sirius_physical_sort_sample& sample)
{
  auto task =
    sirius::test::sort_range::claim_boundary_task(sample, *env().gpu, utils::default_stream());
  static_cast<void>(sample.execute(*task, utils::default_stream()));
}

/// Waits, as the task creator does without a thread, until @p ready holds.
template <typename Ready>
void wait_until(Ready ready)
{
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
  while (!ready()) {
    if (std::chrono::steady_clock::now() > deadline) {
      throw std::runtime_error("not ready within 30 s");
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
  }
}

/// Both boundary tasks of @p sample: the second once every worker's sample is in.
void make_boundaries(sirius_physical_sort_sample& sample)
{
  run_boundary_task(sample);
  wait_until([&] { return sample.cross_worker_boundaries()->ready(); });
  run_boundary_task(sample);
}

using sirius::op::dynamic_filter_publish_plan;

/// A join's filter plan on INT64 key column 0, publishing to @p channel.
dynamic_filter_publish_plan filter_plan(
  std::shared_ptr<sirius::op::sirius_dynamic_filter_set> channel, std::uint64_t cap)
{
  cudf::data_type const int64{cudf::type_id::INT64};
  return dynamic_filter_publish_plan{
    {{.build_key_ordinal = 0, .storage_type = int64}},
    {{std::move(channel), sirius::op::dynamic_filter_route_class::scan, false, {{0, 0, int64}}}},
    {sirius::op::dynamic_filter_replica_space{*env().gpu, *env().host}},
    {.enable_multi_partition = true, .max_bloom_bytes_per_gpu = cap}};
}

/// The merge of every worker's filters for @p plan's keys, the same on every worker.
std::shared_ptr<sirius::op::bloom_all_gather_merge> merge_over(
  std::shared_ptr<exchange_service> service,
  dynamic_filter_publish_plan const& plan,
  std::size_t max_keys              = sirius::op::merged_bloom_max_keys,
  std::chrono::milliseconds timeout = std::chrono::seconds{30})
{
  return std::make_shared<sirius::op::bloom_all_gather_merge>(
    std::move(service), 41, plan.admitted_keys().size(), *env().gpu, max_keys, timeout);
}

/// Merges @p plan's filters across workers. Each worker sizes its Bloom from its rows times the
/// workers, at least @p min_keys and at most @p max_keys.
void merge_across_workers(dynamic_filter_publish_plan& plan,
                          std::shared_ptr<exchange_service> service,
                          std::size_t min_keys,
                          std::size_t max_keys              = std::size_t{1} << 30,
                          std::chrono::milliseconds timeout = std::chrono::seconds{30})
{
  auto const workers = service->world_size();
  auto merge         = merge_over(std::move(service), plan, max_keys, timeout);
  plan.set_cross_worker_merge(
    std::move(merge), sirius::op::merged_bloom_policy(plan.policy(), workers, min_keys, max_keys));
}

/// The Bloom published to @p channel, or null.
sirius::op::sirius_dynamic_bloom_filter const* published_bloom(
  sirius::op::sirius_dynamic_filter_set const& channel)
{
  auto const snapshot = channel.snapshot();
  if (snapshot.entries().empty()) { return nullptr; }
  // The channel keeps the filter alive after the snapshot goes.
  return dynamic_cast<sirius::op::sirius_dynamic_bloom_filter const*>(
    snapshot.entries().front().filter.get());
}

/// One worker's join publishing a Bloom on INT64 key column 0, merged with the other workers'
/// Blooms.
struct accumulating_join {
  std::shared_ptr<sirius::op::sirius_dynamic_filter_set> channel =
    std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  sirius::op::dynamic_filter_stats stats;
  std::unique_ptr<sirius::op::dynamic_filter_publication_session> session;

  accumulating_join(std::shared_ptr<exchange_service> service,
                    std::size_t min_keys,
                    std::uint64_t cap,
                    std::size_t max_keys = std::size_t{1} << 30)
  {
    auto plan = filter_plan(channel, cap);
    merge_across_workers(plan, std::move(service), min_keys, max_keys);
    session =
      std::make_unique<sirius::op::dynamic_filter_publication_session>(std::move(plan), &stats);
  }

  /// Accumulates @p batches as the whole build, publishing on the last; @p close_first ends the
  /// input before any is added.
  void build(std::vector<std::shared_ptr<cucascade::data_batch>> const& batches,
             bool close_first = false)
  {
    sirius::op::build_arrival_ledger ledger;
    for (auto const& b : batches) {
      ledger.record(*b);
    }
    REQUIRE(
      session->try_begin_accumulation(ledger.certify({.repository_batches = batches.size()})));
    if (close_first) {
      session->finalize_input();
      return;
    }
    auto const stream = utils::default_stream();
    for (auto const& b : batches) {
      session->contribute(b->get_batch_id(), b->to_read_only(), stream);
      stream.sync();
      session->publish_if_final(b->get_batch_id(), *env().gpu, stream);
      if (&b != &batches.back()) { REQUIRE(channel->filter_count() == 0); }
    }
  }

  [[nodiscard]] sirius::op::sirius_dynamic_bloom_filter const* bloom() const
  {
    return published_bloom(*channel);
  }
};

/// One worker's whole-build publication on INT64 key column 0, merged with the other workers'.
struct whole_build_join {
  std::shared_ptr<sirius::op::sirius_dynamic_filter_set> channel =
    std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  dynamic_filter_publish_plan plan;

  explicit whole_build_join(std::shared_ptr<exchange_service> service,
                            std::size_t min_keys = 4096,
                            std::uint64_t cap    = 64 * KiB,
                            std::size_t max_keys = std::size_t{1} << 30)
    : plan(filter_plan(channel, cap))
  {
    merge_across_workers(plan, std::move(service), min_keys, max_keys);
  }

  sirius::op::dynamic_filter_publication_outcome publish(cudf::table_view build)
  {
    std::vector<sirius::op::sirius_dynamic_filter_set::producer> producers;
    producers.push_back(channel->register_producer({0}));
    channel->freeze_registration();
    auto const stream  = utils::default_stream();
    auto const outcome = sirius::op::publish_dynamic_filters(plan, build, stream, producers);
    stream.sync();
    producers.front().finish(outcome.filters_pushed != 0
                               ? sirius::op::sirius_dynamic_filter_set::completion::PUBLISHED
                               : sirius::op::sirius_dynamic_filter_set::completion::SKIPPED);
    return outcome;
  }
};

/// How many of @p keys @p bloom may hold.
std::size_t members(sirius::op::sirius_dynamic_bloom_filter const& bloom,
                    std::vector<std::int64_t> const& keys)
{
  auto const stream = utils::default_stream();
  auto const probe  = numeric_column(cudf::data_type{cudf::type_id::INT64}, keys);
  auto const mask   = bloom.compute_mask(
    probe->view(), env().gpu->get_device_id(), stream, env().gpu->get_default_allocator());
  REQUIRE(mask != nullptr);
  std::vector<std::uint8_t> kept(keys.size());
  REQUIRE(
    cudaMemcpyAsync(
      kept.data(), mask->view().data<bool>(), kept.size(), cudaMemcpyDeviceToHost, stream.get()) ==
    cudaSuccess);
  stream.sync();
  return static_cast<std::size_t>(std::count(kept.begin(), kept.end(), std::uint8_t{1}));
}

std::vector<std::int64_t> sequence(std::int64_t first, std::int64_t step, int count)
{
  std::vector<std::int64_t> keys(count);
  for (int i = 0; i < count; ++i) {
    keys[i] = first + step * i;
  }
  return keys;
}

/// What two workers' merges leave of the Blooms they are handed: worker r's is sized for
/// @p capacity[r] keys and holds @p rows keys, the even ones on worker 0 and the odd ones on
/// worker 1. No join with one cap sizes its Blooms apart like this (scaled_bloom_keys).
std::vector<std::shared_ptr<sirius::op::sirius_dynamic_filter>> merge_blooms_sized(
  std::array<std::size_t, 2> capacity, int rows)
{
  workers c(2);
  auto const plan =
    filter_plan(std::make_shared<sirius::op::sirius_dynamic_filter_set>(), 64 * KiB);
  auto const stream = utils::default_stream();
  std::vector<std::shared_ptr<sirius::op::sirius_dynamic_filter>> filters;
  for (worker_t r = 0; r < 2; ++r) {
    auto const keys = numeric_column(cudf::data_type{cudf::type_id::INT64}, sequence(r, 2, rows));
    auto bloom      = std::make_shared<sirius::op::sirius_dynamic_bloom_filter>(
      keys->view(), capacity[r], stream, env().gpu->get_default_allocator());
    stream.sync();
    REQUIRE(bloom->storage_bytes() == capacity[r] * 2);
    filters.push_back(std::move(bloom));
  }
  on_every_worker(
    2, [&](worker_t r) { merge_over(c.all[r].service, plan)->merge({&filters[r], 1}, stream); });
  return filters;
}

/// Hands @p take each task input of @p source until every sender has ended. Fails when that takes
/// more than 30 s, naming @p worker: a lost end would otherwise poll for ever.
template <typename Take>
void drain(sirius::op::sirius_physical_exchange_source& source, worker_t worker, Take take)
{
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds{30};
  while (!source.all_ports_empty()) {
    auto data = source.get_next_task_input_data();
    if (!data) {
      if (std::chrono::steady_clock::now() > deadline) {
        FAIL("worker " << worker << "'s exchange source has not ended within 30 s");
      }
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
      continue;
    }
    take(*data);
  }
}

/// What one SORT_PARTITION range was sent: its rows, and its least and greatest key.
struct sort_range_rows {
  std::size_t rows = 0;
  std::int64_t low = std::numeric_limits<std::int64_t>::max();
  std::int64_t top = std::numeric_limits<std::int64_t>::min();
};

/// As worker @p worker's SORT_PARTITION does: cuts every batch @p source receives at @p sample's
/// boundaries. Returns what each of the worker's ranges holds.
std::vector<sort_range_rows> partition_received(sirius_physical_sort_sample& sample,
                                                sirius::op::sirius_physical_exchange_source& source,
                                                worker_t worker)
{
  sirius::op::sirius_physical_sort_partition partition(
    key_types(), sirius::op::copy_orders(sample.orders), {}, 60'000);
  partition.set_range_layout(sample.range_layout());
  std::vector<sort_range_rows> ranges(sample.get_num_partitions());
  drain(source, worker, [&](auto& data) {
    auto cut            = partition.execute(data, utils::default_stream());
    auto const& slices  = dynamic_cast<sirius::op::sort_partition_output const&>(*cut);
    auto const& batches = slices.get_data_batches();
    REQUIRE(batches.size() == slices.partitions.size());
    for (std::size_t i = 0; i < batches.size(); ++i) {
      auto const keys = keys_of(*batches[i]);
      REQUIRE(!keys.empty());
      CHECK(std::is_sorted(keys.begin(), keys.end()));
      REQUIRE(slices.partitions[i] < ranges.size());
      auto& into = ranges[slices.partitions[i]];
      into.rows += keys.size();
      into.low = std::min(into.low, keys.front());
      into.top = std::max(into.top, keys.back());
    }
  });
  return ranges;
}

}  // namespace

TEST_CASE("a merged Bloom's largest size keeps every worker's copy within one GPU's Bloom budget",
          "[exchange][collectives]")
{
  using sirius::planner::merged_bloom_key_cap;
  constexpr std::size_t GiB = std::size_t{1} << 30;
  // 2 bytes per key. One key on 16 workers: a GPU holds 17 Blooms while it merges.
  CHECK(merged_bloom_key_cap(17 * GiB, 16, 1) == GiB / 2);
  // 34 Blooms in the same budget: with 33 workers, or with 2 keys on 16.
  CHECK(merged_bloom_key_cap(17 * GiB, 33, 1) == GiB / 4);
  CHECK(merged_bloom_key_cap(17 * GiB, 16, 2) == GiB / 4);
  // A budget with room to spare allows up to 2^30 keys.
  CHECK(merged_bloom_key_cap(64 * GiB, 8, 1) == GiB);
  CHECK(merged_bloom_key_cap(std::numeric_limits<std::uint64_t>::max(), 16, 1) == GiB);
  // 2 workers hold 3 Blooms of a key, 128 KiB each at 2^16 keys: 384 KiB hold them, 256 KiB do
  // not, and the join then merges nothing rather than take more than the budget.
  CHECK(merged_bloom_key_cap(384 << 10, 2, 1) == std::size_t{1} << 16);
  CHECK_FALSE(merged_bloom_key_cap(256 << 10, 2, 1).has_value());
  CHECK_FALSE(merged_bloom_key_cap(1024, 16, 1).has_value());
}

TEST_CASE("workers merge the Blooms they accumulate from multi-partition builds",
          "[exchange][collectives][dynamic_filter]")
{
  // A floor of 32Ki keys at 2 bytes each.
  workers c(2);
  std::vector<std::unique_ptr<accumulating_join>> joins;
  for (worker_t r = 0; r < 2; ++r) {
    joins.push_back(std::make_unique<accumulating_join>(c.all[r].service, 32 * KiB, 64 * KiB));
  }
  // Worker 0 holds the even keys, worker 1 the odd ones.
  on_every_worker(2, [&](worker_t r) { joins[r]->build({keys_batch(r, 2, 2000)}); });

  for (worker_t r = 0; r < 2; ++r) {
    auto const* bloom = joins[r]->bloom();
    REQUIRE(bloom != nullptr);
    CHECK(bloom->storage_bytes() == 64 * KiB);
    CHECK(members(*bloom, sequence(0, 1, 4000)) == 4000);
    // Keys no worker holds are mostly absent.
    CHECK(members(*bloom, sequence(1'000'000, 1, 4000)) < 100);
  }
}

TEST_CASE("workers that each accumulate several batches publish once, after their last",
          "[exchange][collectives][dynamic_filter]")
{
  workers c(2);
  std::vector<std::unique_ptr<accumulating_join>> joins;
  for (worker_t r = 0; r < 2; ++r) {
    joins.push_back(std::make_unique<accumulating_join>(c.all[r].service, 32 * KiB, 64 * KiB));
  }
  // Worker r's batch j holds the keys congruent to r + 2j mod 6: no key is in two batches, so each
  // later batch adds keys only it has. build() requires no publication before the last batch.
  on_every_worker(2, [&](worker_t r) {
    std::vector<std::shared_ptr<cucascade::data_batch>> batches;
    for (std::int64_t j = 0; j < 3; ++j) {
      batches.push_back(keys_batch(std::int64_t{r} + 2 * j, 6, 1000));
    }
    joins[r]->build(batches);
  });

  for (worker_t r = 0; r < 2; ++r) {
    auto const* bloom = joins[r]->bloom();
    REQUIRE(bloom != nullptr);
    CHECK(joins[r]->stats.snapshot().accumulation_publications_finished == 1);
    CHECK(joins[r]->channel->filter_count() == 1);
    CHECK(members(*bloom, sequence(0, 1, 6000)) == 6000);
    CHECK(members(*bloom, sequence(1'000'000, 1, 6000)) < 100);
  }
}

TEST_CASE("a worker that accumulates and one that publishes a whole build size their Blooms alike",
          "[exchange][collectives][dynamic_filter]")
{
  // A floor of 64Ki keys, 128 KiB: the per-GPU cap of 64 KiB does not cut a distributed Bloom.
  workers c(2);
  auto const planned = std::size_t{64} * KiB;
  accumulating_join accumulated(c.all[0].service, planned, 64 * KiB);
  whole_build_join whole(c.all[1].service, planned, 64 * KiB);
  on_every_worker(2, [&](worker_t r) {
    if (r == 0) {
      accumulated.build({keys_batch(0, 2, 2000)});
    } else {
      static_cast<void>(whole.publish(keys_table(1, 2, 2000)->view()));
    }
  });
  for (auto const* bloom : {accumulated.bloom(), published_bloom(*whole.channel)}) {
    REQUIRE(bloom != nullptr);
    CHECK(bloom->storage_bytes() == 128 * KiB);
    CHECK(members(*bloom, sequence(0, 1, 4000)) == 4000);
  }
}

TEST_CASE("a whole-build Bloom folds onto a smaller accumulated one",
          "[exchange][collectives][dynamic_filter]")
{
  // Worker 0 accumulates 2000 rows (4000 keys over 2 workers: 8 KiB). Worker 1 publishes a whole
  // build of 6000 rows (12000 keys: 32 KiB) and folds it onto 8 KiB.
  workers c(2);
  accumulating_join accumulated(c.all[0].service, 1024, std::uint64_t{64} << 20);
  whole_build_join whole(c.all[1].service, 1024, std::uint64_t{64} << 20);
  on_every_worker(2, [&](worker_t r) {
    if (r == 0) {
      accumulated.build({keys_batch(0, 2, 2000)});
    } else {
      static_cast<void>(whole.publish(keys_table(1, 2, 6000)->view()));
    }
  });
  std::vector<std::int64_t> all_keys = sequence(0, 2, 2000);
  auto const odd                     = sequence(1, 2, 6000);
  all_keys.insert(all_keys.end(), odd.begin(), odd.end());
  for (auto const* bloom : {accumulated.bloom(), published_bloom(*whole.channel)}) {
    REQUIRE(bloom != nullptr);
    CHECK(bloom->storage_bytes() == 8 * KiB);
    CHECK(members(*bloom, all_keys) == all_keys.size());
    // A fold that set more bits than the keys' would also find keys no build holds: 115 here.
    CHECK(members(*bloom, sequence(1'000'000, 1, 4000)) < 200);
  }
}

TEST_CASE("a worker whose accumulation ends without a filter does not hold up the others",
          "[exchange][collectives][dynamic_filter]")
{
  workers c(2);
  std::vector<std::unique_ptr<accumulating_join>> joins;
  for (worker_t r = 0; r < 2; ++r) {
    joins.push_back(std::make_unique<accumulating_join>(c.all[r].service, 4096, 64 * KiB));
  }
  auto const start = std::chrono::steady_clock::now();
  // Worker 1's input closes before its batch is added: it publishes nothing, and so does worker 0,
  // whose Bloom would miss worker 1's keys.
  on_every_worker(2, [&](worker_t r) { joins[r]->build({keys_batch(r, 2, 2000)}, r == 1); });
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds{10});
  CHECK(joins[0]->bloom() == nullptr);
  CHECK(joins[1]->bloom() == nullptr);
}

TEST_CASE("workers whose Blooms differ in size by a power of two fold them onto the smallest",
          "[exchange][collectives][dynamic_filter]")
{
  // Floors of 4096 and 8192 keys: 8 KiB and 16 KiB.
  workers c(2);
  std::vector<std::unique_ptr<accumulating_join>> joins;
  for (worker_t r = 0; r < 2; ++r) {
    joins.push_back(std::make_unique<accumulating_join>(
      c.all[r].service, std::size_t{4096} << r, std::uint64_t{64} << 20));
  }
  on_every_worker(2, [&](worker_t r) { joins[r]->build({keys_batch(r, 2, 2000)}); });
  for (worker_t r = 0; r < 2; ++r) {
    auto const* bloom = joins[r]->bloom();
    REQUIRE(bloom != nullptr);
    CHECK(bloom->storage_bytes() == 8 * KiB);
    CHECK(members(*bloom, sequence(0, 1, 4000)) == 4000);
    // A fold that set more bits than the keys' would also find keys no build holds: 6 here.
    CHECK(members(*bloom, sequence(1'000'000, 1, 4000)) < 20);
  }
}

TEST_CASE("Blooms a whole multiple apart fold onto the smallest, whatever its number of blocks",
          "[exchange][collectives][dynamic_filter]")
{
  // 192 blocks (6 KiB) on worker 0 and 2 or 3 times that on worker 1: none is a power of two.
  for (std::size_t factor : {2, 3}) {
    auto const filters = merge_blooms_sized({3072, 3072 * factor}, 1000);
    for (auto const& filter : filters) {
      auto const* bloom =
        dynamic_cast<sirius::op::sirius_dynamic_bloom_filter const*>(filter.get());
      REQUIRE(bloom != nullptr);
      CHECK(bloom->storage_bytes() == 6 * KiB);
      CHECK(members(*bloom, sequence(0, 1, 2000)) == 2000);
      // A fold that set more bits than the keys' would also find these.
      CHECK(members(*bloom, sequence(1'000'000, 1, 4000)) < 20);
    }
  }
}

TEST_CASE("workers whose Blooms are not a whole multiple apart publish nothing",
          "[exchange][collectives][dynamic_filter]")
{
  // 48 and 80 keys: 3 and 5 blocks.
  auto const filters = merge_blooms_sized({48, 80}, 20);
  CHECK(filters[0] == nullptr);
  CHECK(filters[1] == nullptr);
}

TEST_CASE("a contribution that does not match its header publishes nothing",
          "[exchange][collectives][dynamic_filter]")
{
  // Worker 0 merges a Bloom of 4096 keys, 8 KiB. Worker 1 answers the gather itself, with the
  // header of a Bloom like it and the wrong words after it.
  auto const stream = utils::default_stream();
  auto const keys   = numeric_column(cudf::data_type{cudf::type_id::INT64}, sequence(0, 1, 2000));
  auto const bloom  = [&](std::size_t capacity = 4096) {
    auto filter = std::make_shared<sirius::op::sirius_dynamic_bloom_filter>(
      keys->view(), capacity, stream, env().gpu->get_default_allocator());
    stream.sync();
    return filter;
  };
  auto const like = bloom();
  std::vector<std::uint32_t> const head{static_cast<std::uint32_t>(like->domain().rep),
                                        static_cast<std::uint32_t>(like->domain().family),
                                        static_cast<std::uint32_t>(like->domain().scale),
                                        static_cast<std::uint32_t>(like->storage_bytes()),
                                        1};
  auto const whole = like->storage_bytes() / sizeof(std::uint32_t);
  // The header, then @p count words of a Bloom with no bit set.
  auto const header_and = [&](std::size_t count) {
    auto words = head;
    words.resize(head.size() + count, 0);
    return numeric_column(cudf::data_type{cudf::type_id::UINT32}, words);
  };
  // What worker 0's merge leaves of its Bloom when worker 1 contributes @p theirs.
  auto const merged_with = [&](std::unique_ptr<cudf::column> theirs) {
    workers c(2);
    using filter_ptr = std::shared_ptr<sirius::op::sirius_dynamic_filter>;
    std::array<filter_ptr, 2> local{bloom(), bloom()};
    // A valid second contribution must still fold the next key to 4 KiB.
    filter_ptr next = bloom(2048);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::move(theirs));
    auto contribution = gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
    on_every_worker(2, [&](worker_t r) {
      if (r == 0) {
        sirius::op::bloom_all_gather_merge merge(
          c.all[0].service, 41, 2, *env().gpu, 4096, std::chrono::seconds{30});
        merge.merge(local, stream);
      } else {
        static_cast<void>(sirius::exchange::all_gather(*c.all[1].service,
                                                       41,
                                                       std::move(contribution),
                                                       *env().gpu,
                                                       stream,
                                                       std::chrono::seconds{30}));
        sirius::op::bloom_all_gather_merge merge(
          c.all[1].service, 42, 1, *env().gpu, 4096, std::chrono::seconds{30});
        merge.merge({&next, 1}, stream);
      }
    });
    auto const* folded = dynamic_cast<sirius::op::sirius_dynamic_bloom_filter*>(local[1].get());
    REQUIRE(folded != nullptr);
    CHECK(folded->storage_bytes() == 4 * KiB);
    return local[0];
  };

  // The whole contribution merges: the others differ from it only in their words.
  CHECK(merged_with(header_and(whole)) != nullptr);
  // Shorter than a header: its first four words.
  CHECK(merged_with(numeric_column(cudf::data_type{cudf::type_id::UINT32},
                                   std::vector<std::uint32_t>{head.begin(), head.begin() + 4})) ==
        nullptr);
  // Fewer words than the header declares, and more.
  CHECK(merged_with(header_and(whole - 8)) == nullptr);
  CHECK(merged_with(header_and(whole + 8)) == nullptr);
  // Even an empty build contributes a whole Bloom, never a zero-length payload.
  auto empty = head;
  empty[3]   = 0;
  empty[4]   = 0;
  CHECK(merged_with(numeric_column(cudf::data_type{cudf::type_id::UINT32}, empty)) == nullptr);
  // The declared size matches the payload and divides the local size, but is less than a block.
  auto partial = head;
  partial[3]   = sizeof(std::uint32_t);
  partial.push_back(0);
  CHECK(merged_with(numeric_column(cudf::data_type{cudf::type_id::UINT32}, partial)) == nullptr);
  // The whole contribution's bytes in an INT64 column of as many rows.
  std::vector<std::int64_t> wide(head.size() + whole, 0);
  std::memcpy(wide.data(), head.data(), head.size() * sizeof(std::uint32_t));
  CHECK(merged_with(numeric_column(cudf::data_type{cudf::type_id::INT64}, wide)) == nullptr);
}

TEST_CASE("each worker sizes its merged Bloom from its own build rows, not the plan",
          "[exchange][collectives][dynamic_filter]")
{
  // Worker 0 has 2000 rows (4000 keys over 2 workers: 256 blocks, 8 KiB), worker 1 has 6000 (12000
  // keys: 1024 blocks, 32 KiB). They fold to 8 KiB and keep every key.
  workers c(2);
  std::vector<std::unique_ptr<accumulating_join>> joins;
  for (worker_t r = 0; r < 2; ++r) {
    joins.push_back(
      std::make_unique<accumulating_join>(c.all[r].service, 1024, std::uint64_t{64} << 20));
  }
  on_every_worker(2,
                  [&](worker_t r) { joins[r]->build({keys_batch(r, 2, r == 0 ? 2000 : 6000)}); });
  std::vector<std::int64_t> all_keys = sequence(0, 2, 2000);
  auto const odd                     = sequence(1, 2, 6000);
  all_keys.insert(all_keys.end(), odd.begin(), odd.end());
  for (worker_t r = 0; r < 2; ++r) {
    auto const* bloom = joins[r]->bloom();
    REQUIRE(bloom != nullptr);
    CHECK(bloom->storage_bytes() == 8 * KiB);
    CHECK(members(*bloom, all_keys) == all_keys.size());
    // A fold that set more bits than the keys' would also find keys no build holds: 115 here.
    CHECK(members(*bloom, sequence(1'000'000, 1, 4000)) < 200);
  }
}

TEST_CASE("the smallest Bloom sets the fold size on whichever worker holds it",
          "[exchange][collectives][dynamic_filter]")
{
  // 4000, 1000 and 2000 rows over 3 workers: 12000, 3000 and 6000 keys, so 32, 8 and 16 KiB.
  // Worker 1 holds the smallest; workers 0 and 2 fold onto it.
  constexpr std::array<int, 3> rows{4000, 1000, 2000};
  workers c(3);
  std::vector<std::unique_ptr<accumulating_join>> joins;
  for (worker_t r = 0; r < 3; ++r) {
    joins.push_back(
      std::make_unique<accumulating_join>(c.all[r].service, 1024, std::uint64_t{64} << 20));
  }
  on_every_worker(3, [&](worker_t r) { joins[r]->build({keys_batch(r, 3, rows[r])}); });
  for (worker_t r = 0; r < 3; ++r) {
    auto const* bloom = joins[r]->bloom();
    REQUIRE(bloom != nullptr);
    CHECK(bloom->storage_bytes() == 8 * KiB);
    for (worker_t held = 0; held < 3; ++held) {
      CHECK(members(*bloom, sequence(held, 3, rows[held])) == static_cast<std::size_t>(rows[held]));
    }
    // A fold that set more bits than the keys' would also find keys no build holds: 65 here.
    CHECK(members(*bloom, sequence(1'000'000, 1, 4000)) < 130);
  }
}

TEST_CASE("workers with equal rows size alike, and the cap bounds the size",
          "[exchange][collectives][dynamic_filter]")
{
  // 20000 rows each over 2 workers: 40000 keys, 2500 blocks, on the step of 4096 (128 KiB). A cap
  // of 16384 keys gives 1024 blocks (32 KiB), and one of 12288 keys its 768 blocks (24 KiB), not
  // a power of two. Worker 1 accumulates like worker 0, or publishes a whole build.
  constexpr std::array<std::pair<std::size_t, std::size_t>, 3> caps{
    {{std::size_t{1} << 30, 128 * KiB}, {16384, 32 * KiB}, {12288, 24 * KiB}}};
  for (auto const& [max_keys, bytes] : caps) {
    for (bool const whole_build : {false, true}) {
      CAPTURE(max_keys, whole_build);
      workers c(2);
      accumulating_join worker0(c.all[0].service, 1024, std::uint64_t{64} << 20, max_keys);
      std::optional<accumulating_join> accumulated;
      std::optional<whole_build_join> whole;
      if (whole_build) {
        whole.emplace(c.all[1].service, 1024, std::uint64_t{64} << 20, max_keys);
      } else {
        accumulated.emplace(c.all[1].service, 1024, std::uint64_t{64} << 20, max_keys);
      }
      on_every_worker(2, [&](worker_t r) {
        if (r == 0) {
          worker0.build({keys_batch(0, 2, 20000)});
        } else if (whole_build) {
          static_cast<void>(whole->publish(keys_table(1, 2, 20000)->view()));
        } else {
          accumulated->build({keys_batch(1, 2, 20000)});
        }
      });
      for (auto const* bloom :
           {worker0.bloom(),
            whole_build ? published_bloom(*whole->channel) : accumulated->bloom()}) {
        REQUIRE(bloom != nullptr);
        CHECK(bloom->storage_bytes() == bytes);
        CHECK(members(*bloom, sequence(0, 1, 40000)) == 40000);
      }
    }
  }
}

TEST_CASE(
  "whole-build workers merge even when one build is empty and another's targets are drained",
  "[exchange][collectives][dynamic_filter]")
{
  workers c(2);
  std::vector<std::unique_ptr<whole_build_join>> joins;
  for (worker_t r = 0; r < 2; ++r) {
    joins.push_back(std::make_unique<whole_build_join>(c.all[r].service));
  }
  joins[1]->channel->close_for_new_filters();
  auto const odd_keys = sequence(1, 2, 2000);

  std::vector<sirius::op::dynamic_filter_publication_outcome> outcomes(2);
  auto const start = std::chrono::steady_clock::now();
  on_every_worker(2, [&](worker_t r) {
    auto const build = r == 0 ? keys_table(0, 1, 0) : keys_table(1, 2, 2000);
    outcomes[r]      = joins[r]->publish(build->view());
  });
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds{10});

  auto const* bloom = published_bloom(*joins[0]->channel);
  REQUIRE(bloom != nullptr);
  CHECK(members(*bloom, odd_keys) == odd_keys.size());
  CHECK(outcomes[0].publications_skipped_targets_drained == 0);
  CHECK(outcomes[1].publications_skipped_targets_drained == 1);
  CHECK(published_bloom(*joins[1]->channel) == nullptr);
}

TEST_CASE("a worker with an empty build takes the merged size instead of setting it",
          "[exchange][collectives][dynamic_filter]")
{
  // Worker 0 accumulates 6000 rows (12000 keys over 2 workers: 1024 blocks, 32 KiB). Worker 1's
  // build is empty: its Bloom has the floor's 64 blocks, 2 KiB, onto which nothing folds.
  workers c(2);
  accumulating_join accumulated(c.all[0].service, 1024, std::uint64_t{64} << 20);
  whole_build_join whole(c.all[1].service, 1024, std::uint64_t{64} << 20);
  on_every_worker(2, [&](worker_t r) {
    if (r == 0) {
      accumulated.build({keys_batch(0, 1, 6000)});
    } else {
      static_cast<void>(whole.publish(keys_table(0, 1, 0)->view()));
    }
  });
  for (auto const* bloom : {accumulated.bloom(), published_bloom(*whole.channel)}) {
    REQUIRE(bloom != nullptr);
    CHECK(bloom->storage_bytes() == 32 * KiB);
    CHECK(members(*bloom, sequence(0, 1, 6000)) == 6000);
    CHECK(members(*bloom, sequence(1'000'000, 1, 4000)) < 20);
  }
}

TEST_CASE("an empty worker skips a merged Bloom above its local key cap",
          "[exchange][collectives][dynamic_filter]")
{
  // A peer sends 32 KiB. The empty worker can hold 4096 keys (8 KiB) for this filter.
  workers c(2);
  whole_build_join full(c.all[0].service, 1024, 64 * KiB, 16384);
  whole_build_join empty(c.all[1].service, 1024, 64 * KiB, 4096);
  on_every_worker(2, [&](worker_t r) {
    auto& join = r == 0 ? full : empty;
    static_cast<void>(join.publish(keys_table(0, 1, r == 0 ? 6000 : 0)->view()));
  });
  CHECK(published_bloom(*empty.channel) == nullptr);
  auto const* bloom = published_bloom(*full.channel);
  REQUIRE(bloom != nullptr);
  CHECK(bloom->storage_bytes() == 32 * KiB);
  CHECK(members(*bloom, sequence(0, 1, 6000)) == 6000);
}

TEST_CASE("accumulated all-NULL batches do not set the merged Bloom size",
          "[exchange][collectives][dynamic_filter]")
{
  auto const null_batch = [] {
    auto columns = keys_table(0, 1, 1000)->release();
    null_rows(*columns[0], [](cudf::size_type) { return true; });
    return gpu_batch(std::make_unique<cudf::table>(std::move(columns)));
  };
  workers c(2);
  accumulating_join full(c.all[0].service, 1024, 64 * KiB);
  accumulating_join second(c.all[1].service, 1024, 64 * KiB);
  bool has_keys = false;
  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  SECTION("neither batch has a key") { batches = {null_batch(), null_batch()}; }
  SECTION("only the first batch has keys")
  {
    has_keys = true;
    batches  = {keys_batch(6000, 1, 1000), null_batch()};
  }
  SECTION("only the last batch has keys")
  {
    has_keys = true;
    batches  = {null_batch(), keys_batch(6000, 1, 1000)};
  }
  on_every_worker(2, [&](worker_t r) {
    if (r == 0) {
      full.build({keys_batch(0, 1, 6000)});
    } else {
      second.build(batches);
    }
  });
  // At two workers 6000 rows give 32 KiB. Only a real key makes the 2000-row
  // worker's smaller 8 KiB filter participate in folding.
  for (auto const* bloom : {full.bloom(), second.bloom()}) {
    REQUIRE(bloom != nullptr);
    CHECK(bloom->storage_bytes() == (has_keys ? 8 : 32) * KiB);
    CHECK(members(*bloom, sequence(0, 1, 6000)) == 6000);
    if (has_keys) { CHECK(members(*bloom, sequence(6000, 1, 1000)) == 1000); }
  }
}

TEST_CASE("a key with only NULLs keeps every inserted key and bounds false positives",
          "[exchange][collectives][dynamic_filter]")
{
  // At a floor of 2^16 keys, worker 0's 400,000 keys (800,000 over 2 workers) take 2 MiB. Worker
  // 1's 2000 NULL rows take the floor, 128 KiB: folding 400,000 keys onto it would pass most
  // absent keys.
  constexpr auto floor        = sirius::op::merged_bloom_min_keys;
  constexpr std::uint64_t cap = std::uint64_t{64} << 20;
  auto const even             = sequence(0, 2, 400'000);
  auto const absent           = sequence(1'000'000, 1, 10'000);
  auto const nulls            = [](int rows) {
    auto columns = keys_table(0, 1, rows)->release();
    null_rows(*columns[0], [](cudf::size_type) { return true; });
    return std::make_unique<cudf::table>(std::move(columns));
  };
  // Each Bloom has 2 MiB, holds every key of `even` and passes at most 5 % of `absent`.
  auto const check =
    [&](std::initializer_list<sirius::op::sirius_dynamic_bloom_filter const*> blooms) {
      for (auto const* bloom : blooms) {
        REQUIRE(bloom != nullptr);
        CHECK(bloom->storage_bytes() == 2 * MiB);
        CHECK(members(*bloom, even) == even.size());
        CHECK(members(*bloom, absent) <= absent.size() / 20);
      }
    };
  workers c(2);
  accumulating_join worker0(c.all[0].service, floor, cap);

  SECTION("in two accumulated batches")
  {
    accumulating_join worker1(c.all[1].service, floor, cap);
    on_every_worker(2, [&](worker_t r) {
      if (r == 0) {
        worker0.build({batch_of(even)});
      } else {
        worker1.build({gpu_batch(nulls(1000)), gpu_batch(nulls(1000))});
      }
    });
    check({worker0.bloom(), worker1.bloom()});
  }
  SECTION("as one whole build")
  {
    whole_build_join worker1(c.all[1].service, floor, cap);
    on_every_worker(2, [&](worker_t r) {
      if (r == 0) {
        worker0.build({batch_of(even)});
      } else {
        static_cast<void>(worker1.publish(nulls(2000)->view()));
      }
    });
    check({worker0.bloom(), published_bloom(*worker1.channel)});
  }
  SECTION("on every worker")
  {
    // No worker sets the size: each keeps its own empty Bloom.
    accumulating_join worker1(c.all[1].service, floor, cap);
    on_every_worker(2, [&](worker_t r) {
      if (r == 0) {
        worker0.build({gpu_batch(nulls(400'000))});
      } else {
        worker1.build({gpu_batch(nulls(1000)), gpu_batch(nulls(1000))});
      }
    });
    REQUIRE(worker0.bloom() != nullptr);
    REQUIRE(worker1.bloom() != nullptr);
    CHECK(worker0.bloom()->storage_bytes() == 2 * MiB);
    CHECK(worker1.bloom()->storage_bytes() == 128 * KiB);
    CHECK(members(*worker0.bloom(), absent) == 0);
    CHECK(members(*worker1.bloom(), absent) == 0);
  }
}

TEST_CASE("workers whose builds are all empty publish empty Blooms",
          "[exchange][collectives][dynamic_filter]")
{
  workers c(2);
  std::vector<std::unique_ptr<whole_build_join>> joins;
  for (worker_t r = 0; r < 2; ++r) {
    joins.push_back(std::make_unique<whole_build_join>(c.all[r].service));
  }
  on_every_worker(
    2, [&](worker_t r) { static_cast<void>(joins[r]->publish(keys_table(0, 1, 0)->view())); });
  for (worker_t r = 0; r < 2; ++r) {
    auto const* bloom = published_bloom(*joins[r]->channel);
    REQUIRE(bloom != nullptr);
    CHECK(bloom->storage_bytes() == 8 * KiB);
    CHECK(members(*bloom, sequence(0, 1, 4000)) == 0);
  }
}

TEST_CASE("finalizing an empty build CONCAT takes the worker's part in the filter merge",
          "[exchange][collectives][dynamic_filter]")
{
  workers c(2);
  accumulating_join worker0(c.all[0].service, 4096, 64 * KiB);

  auto worker1_channel = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  auto worker1         = sirius::test::operator_utils::make_partitioned_join(
    {.side_types  = {duckdb::LogicalType::BIGINT},
             .filter_plan = filter_plan(worker1_channel, 64 * KiB)});
  sirius::planner::install_filter_merge(
    *worker1.join,
    merge_over(c.all[1].service, worker1.join->dynamic_filter_plan()),
    2,
    sirius::op::merged_bloom_max_keys);
  auto& build_concat = *worker1.join->children[1];
  REQUIRE(build_concat.type == sirius::op::SiriusPhysicalOperatorType::CONCAT);

  std::chrono::steady_clock::duration worker0_merge{};
  on_every_worker(2, [&](worker_t r) {
    if (r == 1) {
      build_concat.finalize_operator();
      return;
    }
    auto const start = std::chrono::steady_clock::now();
    worker0.build({keys_batch(0, 2, 2000)});
    worker0_merge = std::chrono::steady_clock::now() - start;
  });

  // Without worker 1's part, worker 0 would wait out the 30 s merge timeout.
  CHECK(worker0_merge < std::chrono::seconds{5});
  // Worker 1's session closed and finished its producer.
  CHECK(worker1_channel->snapshot().terminal());
}

TEST_CASE("a worker missing from one key's merge costs the others one timeout, not one per key",
          "[exchange][collectives][dynamic_filter]")
{
  workers c(2);
  cudf::data_type const int64{cudf::type_id::INT64};
  auto channel = std::make_shared<sirius::op::sirius_dynamic_filter_set>();
  dynamic_filter_publish_plan plan{
    {{.planner_condition_index = 0, .build_key_ordinal = 0, .storage_type = int64},
     {.planner_condition_index = 1, .build_key_ordinal = 1, .storage_type = int64}},
    {{channel,
      sirius::op::dynamic_filter_route_class::scan,
      false,
      {{0, 0, int64}, {1, 1, int64}}}},
    {sirius::op::dynamic_filter_replica_space{*env().gpu, *env().host}},
    {.enable_multi_partition = true, .max_bloom_bytes_per_gpu = 64 * KiB}};
  merge_across_workers(plan, c.all[0].service, 4096, std::size_t{1} << 30, std::chrono::seconds{1});
  std::vector<sirius::op::sirius_dynamic_filter_set::producer> producers;
  producers.push_back(channel->register_producer({0, 1}));
  channel->freeze_registration();

  // Worker 1 never takes part: worker 0 waits out key 0's gather, then leaves key 1's.
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(numeric_column(int64, sequence(0, 2, 2000)));
  columns.push_back(numeric_column(int64, sequence(1, 2, 2000)));
  cudf::table const build{std::move(columns)};
  auto const stream = utils::default_stream();
  auto const start  = std::chrono::steady_clock::now();
  static_cast<void>(sirius::op::publish_dynamic_filters(plan, build.view(), stream, producers));
  stream.sync();
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::milliseconds{1800});
  CHECK(published_bloom(*channel) == nullptr);
}

TEST_CASE("an aborted query wakes an all-gather waiting on its peer", "[exchange][collectives]")
{
  workers c(2);
  auto const stream = sirius::exchange::make_stream_id(7, 1);
  std::thread peer([&] {
    std::this_thread::sleep_for(std::chrono::milliseconds{100});
    c.all[1].service->abort(sirius::exchange::query_of(stream), "injected failure");
  });
  auto const start = std::chrono::steady_clock::now();
  CHECK_THROWS_WITH(sirius::exchange::all_gather(*c.all[0].service,
                                                 stream,
                                                 nullptr,
                                                 *env().gpu,
                                                 utils::default_stream(),
                                                 std::chrono::minutes{2}),
                    Catch::Matchers::ContainsSubstring("injected failure"));
  peer.join();
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds{30});
}

TEST_CASE("a SORT_SAMPLE does not wait for a peer's sample, and an aborted query ends the wait",
          "[exchange][collectives]")
{
  workers c(2);
  auto const stream = sirius::exchange::make_stream_id(9, 1);
  cucascade::shared_data_repository repo;
  auto sample = make_sample({c.all[0].service,
                             stream,
                             env().gpu,
                             [](std::shared_ptr<cudf::table const>, std::vector<double>) {}});
  std::vector<std::shared_ptr<cucascade::data_batch>> const input{keys_batch(0, 1, 20'000)};
  hand_over(*sample, repo, input);

  // Worker 1 never samples. This worker's task gives its sample and ends: no thread waits.
  run_boundary_task(*sample);
  CHECK(gathering(*sample).holds_gathered_samples());
  CHECK_FALSE(sample->cross_worker_boundaries()->ready());
  CHECK_FALSE(sample->boundaries_computed());
  CHECK_FALSE(sample->all_ports_empty());
  CHECK(sample->get_next_task_input_data() == nullptr);

  // Worker 1's query fails instead, as a cancelled or failed statement's does: asking for the task
  // that makes the boundaries fails, with no task to wait for GPU memory.
  c.all[1].service->abort(sirius::exchange::query_of(stream), "injected failure");
  wait_until([&] { return sample->cross_worker_boundaries()->ready(); });
  CHECK(gathering(*sample).make_peak_bytes() == 0);
  CHECK_THROWS_WITH(sample->get_next_task_input_data(),
                    Catch::Matchers::ContainsSubstring("injected failure"));
  CHECK_FALSE(sample->boundaries_computed());
}

TEST_CASE("sharing a sample does not wait, and the last sample in wakes every worker",
          "[exchange][collectives]")
{
  worker_t const world = 2;
  // Before the workers: an engine thread may still be in a hook's wake-up when the hook goes.
  std::vector<std::atomic<int>> wakes(world);
  workers c(world);
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      23,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](std::shared_ptr<cudf::table const>, std::vector<double>) {}));
    hooks[r]->on_ready([&wakes, r] { ++wakes[r]; });
  }
  auto const keys = keys_table(0, 1, 1'000);
  sirius::op::cross_worker_sort_boundaries::request const mine{
    keys->view(), 1 << 20, 1 << 20, 4, {}};

  // Worker 0 shares while worker 1 has not: it returns, and its boundaries cannot be made yet.
  CHECK(hooks[0]->make_peak_bytes() == 0);
  hooks[0]->share(mine, utils::default_stream());
  CHECK(hooks[0]->holds_gathered_samples());
  CHECK_FALSE(hooks[0]->ready());
  CHECK_FALSE(hooks[1]->ready());
  CHECK(wakes[0].load() == 0);
  CHECK_THROWS_AS(hooks[0]->make(utils::default_stream()), sirius::internal_exception);

  hooks[1]->share(mine, utils::default_stream());
  wait_until([&] { return hooks[0]->ready() && hooks[1]->ready(); });
  wait_until([&] { return wakes[0].load() > 0 && wakes[1].load() > 0; });

  // A retry of the sharing task sends nothing again.
  CHECK_NOTHROW(hooks[0]->share(mine, utils::default_stream()));
  for (worker_t r = 0; r < world; ++r) {
    // The task that makes the boundaries is sized for both summaries of 1,000 keys, three times
    // over: the merged sample, the exchange's boundary and this worker's own.
    CHECK_NOTHROW(hooks[r]->throw_if_failed());
    CHECK(hooks[r]->make_peak_bytes() >= 3 * world * 1'000 * sizeof(std::int64_t));
    static_cast<void>(hooks[r]->make(utils::default_stream()));
    CHECK_FALSE(hooks[r]->holds_gathered_samples());
    CHECK(hooks[r]->make_peak_bytes() == 0);
    CHECK(hooks[r]->ready());
  }
  // The summaries went with the boundaries.
  CHECK_THROWS_AS(hooks[0]->make(utils::default_stream()), sirius::internal_exception);
}

TEST_CASE("a pending all-gather sends without waiting and keeps the tables it is sent",
          "[exchange][collectives]")
{
  worker_t const world = 2;
  // Before the workers, whose engine threads call into it.
  std::atomic<int> calls{0};
  workers c(world);
  auto const stream = sirius::exchange::make_stream_id(11, 1);
  sirius::exchange::pending_all_gather first(
    *c.all[0].service, stream, keys_batch(0, 1, 10), [&calls] { ++calls; });
  // Worker 1 has not taken part: nothing waited for it, and there is nothing to take yet.
  CHECK_FALSE(first.complete());
  CHECK(first.arrived() < world);
  CHECK(calls.load() == 0);
  CHECK_FALSE(first.wait(std::chrono::milliseconds{50}));
  CHECK_THROWS_AS(first.tables(*env().gpu, utils::default_stream()), sirius::internal_exception);

  sirius::exchange::pending_all_gather second(*c.all[1].service, stream, keys_batch(100, 1, 10));
  REQUIRE(first.wait(std::chrono::seconds{30}));
  REQUIRE(second.wait(std::chrono::seconds{30}));
  CHECK(first.complete());
  CHECK(first.arrived() == world);
  wait_until([&] { return calls.load() > 0; });

  // The tables stay held: a caller that fails after taking them takes them again.
  for (int pass = 0; pass < 2; ++pass) {
    auto const tables = first.tables(*env().gpu, utils::default_stream());
    REQUIRE(tables.size() == world);
    REQUIRE(tables[0]);
    REQUIRE(tables[1]);
    CHECK(keys_of(*tables[0]).front() == 0);
    CHECK(keys_of(*tables[1]).front() == 100);
  }
}

TEST_CASE("an aborted query completes a pending all-gather with its error",
          "[exchange][collectives]")
{
  // Before the workers, whose engine threads call into it.
  std::atomic<int> calls{0};
  workers c(2);
  auto const stream = sirius::exchange::make_stream_id(12, 1);
  sirius::exchange::pending_all_gather pending(
    *c.all[0].service, stream, nullptr, [&calls] { ++calls; });
  CHECK_FALSE(pending.complete());
  c.all[1].service->abort(sirius::exchange::query_of(stream), "injected failure");
  REQUIRE(pending.wait(std::chrono::seconds{30}));
  wait_until([&] { return calls.load() > 0; });
  CHECK(pending.complete());
  CHECK_THROWS_WITH(pending.tables(*env().gpu, utils::default_stream()),
                    Catch::Matchers::ContainsSubstring("injected failure"));
}

TEST_CASE("a pending all-gather with a time limit fails once a worker has missed it",
          "[exchange][collectives]")
{
  // Before the workers, whose engine threads call into it.
  std::atomic<int> calls{0};
  workers c(2);
  auto const stream = sirius::exchange::make_stream_id(14, 1);
  // Worker 1 never takes part, and no thread waits for it here.
  sirius::exchange::pending_all_gather pending(
    *c.all[0].service,
    stream,
    keys_batch(0, 1, 10),
    [&calls] { ++calls; },
    std::chrono::milliseconds{500});
  CHECK_FALSE(pending.complete());
  wait_until([&] { return calls.load() > 0; });
  CHECK(pending.complete());
  CHECK_THROWS_WITH(pending.tables(*env().gpu, utils::default_stream()),
                    Catch::Matchers::ContainsSubstring("1 of 2 workers in 500 ms"));
}

TEST_CASE("a pending all-gather that every worker joined in time stays good past its limit",
          "[exchange][collectives]")
{
  worker_t const world = 2;
  workers c(world);
  auto const stream = sirius::exchange::make_stream_id(15, 1);
  // The tables are made first and the limit is long, so that all that has to fit in it is the
  // delivery of two small tables. The limit is real time: a worker stalled for longer fails this.
  std::vector<std::shared_ptr<cucascade::data_batch>> const mine{keys_batch(0, 1, 10),
                                                                 keys_batch(100, 1, 10)};
  auto const limit = std::chrono::milliseconds{1000};
  sirius::exchange::pending_all_gather first(*c.all[0].service, stream, mine[0], {}, limit);
  sirius::exchange::pending_all_gather second(*c.all[1].service, stream, mine[1], {}, limit);
  REQUIRE(first.wait(std::chrono::seconds{30}));
  REQUIRE(second.wait(std::chrono::seconds{30}));
  std::this_thread::sleep_for(limit + std::chrono::milliseconds{300});
  auto const tables = first.tables(*env().gpu, utils::default_stream());
  REQUIRE(tables.size() == world);
  REQUIRE(tables[1]);
  CHECK(keys_of(*tables[1]).front() == 100);
}

TEST_CASE("a pending all-gather's last worker in after its limit does not make it good",
          "[exchange][collectives]")
{
  // Before the workers, whose engine threads call into it.
  std::atomic<int> calls{0};
  // No tick within the test: only the late worker can end the gather.
  workers c(2, sirius::exchange::transport::options{.tick_interval = std::chrono::hours{1}});
  auto const stream = sirius::exchange::make_stream_id(16, 1);
  // Long enough that this worker's own end, sent as the gather is made, is in time. Real time.
  auto const limit = std::chrono::milliseconds{250};
  sirius::exchange::pending_all_gather first(
    *c.all[0].service, stream, keys_batch(0, 1, 10), [&calls] { ++calls; }, limit);
  std::this_thread::sleep_for(2 * limit);
  CHECK_FALSE(first.complete());
  sirius::exchange::pending_all_gather second(*c.all[1].service, stream, keys_batch(100, 1, 10));
  wait_until([&] { return calls.load() > 0; });
  CHECK(first.complete());
  CHECK_THROWS_WITH(first.tables(*env().gpu, utils::default_stream()),
                    Catch::Matchers::ContainsSubstring("1 of 2 workers in 250 ms"));
}

TEST_CASE("a pending all-gather counts the rows and bytes it holds, and the bytes off the GPU",
          "[exchange][collectives]")
{
  workers c(2);
  auto const stream = sirius::exchange::make_stream_id(17, 1);
  std::vector<std::shared_ptr<cucascade::data_batch>> const mine{keys_batch(0, 1, 1'000),
                                                                 keys_batch(5'000, 1, 1'000)};
  auto const key_bytes = 1'000 * sizeof(std::int64_t);

  SECTION("with room on the GPU")
  {
    sirius::exchange::pending_all_gather first(*c.all[0].service, stream, mine[0]);
    sirius::exchange::pending_all_gather second(*c.all[1].service, stream, mine[1]);
    REQUIRE(first.wait(std::chrono::seconds{30}));
    auto const held = first.held();
    CHECK(held.bytes >= 2 * key_bytes);
    CHECK(held.off_gpu_bytes == 0);
    CHECK(held.rows == 2'000);
  }

  SECTION("with none: the peer's table lands on host")
  {
    auto const hold = hold_gpu();
    sirius::exchange::pending_all_gather first(*c.all[0].service, stream, mine[0]);
    sirius::exchange::pending_all_gather second(*c.all[1].service, stream, mine[1]);
    REQUIRE(first.wait(std::chrono::seconds{30}));
    auto const held = first.held();
    CHECK(held.bytes >= 2 * key_bytes);
    CHECK(held.off_gpu_bytes >= key_bytes);
    // This worker's own table never left the GPU.
    CHECK(held.off_gpu_bytes < held.bytes);
    CHECK(held.rows == 2'000);
  }
}

TEST_CASE("a receiver that throws on a tick fails its query, and the exchange carries on",
          "[exchange][collectives]")
{
  struct throwing : sirius::exchange::inbound {
    std::mutex mutex;
    std::exception_ptr error;
    void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override {}
    void on_end(worker_t) override {}
    void on_error(std::exception_ptr e) override
    {
      std::lock_guard lock{mutex};
      error = std::move(e);
    }
    void on_tick(std::chrono::steady_clock::time_point) override
    {
      throw std::runtime_error("injected tick failure");
    }
    [[nodiscard]] std::exception_ptr failed()
    {
      std::lock_guard lock{mutex};
      return error;
    }
  };
  workers c(2);
  auto const failing  = sirius::exchange::make_stream_id(18, 1);
  auto const receiver = std::make_shared<throwing>();
  c.all[0].service->attach(failing, receiver);
  wait_until([&] { return receiver->failed() != nullptr; });
  CHECK_THROWS_WITH(std::rethrow_exception(receiver->failed()),
                    Catch::Matchers::ContainsSubstring("injected tick failure"));
  // Worker 1 hears of it, as of any query that failed on a peer.
  CHECK_THROWS_WITH(sirius::exchange::all_gather(*c.all[1].service,
                                                 failing,
                                                 nullptr,
                                                 *env().gpu,
                                                 utils::default_stream(),
                                                 std::chrono::seconds{30}),
                    Catch::Matchers::ContainsSubstring("injected tick failure"));

  // The transport did not fail: another query's all-gather goes through on both workers.
  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> got(2);
  on_every_worker(2, [&](worker_t r) {
    got[r] = sirius::exchange::all_gather(*c.all[r].service,
                                          sirius::exchange::make_stream_id(19, 1),
                                          keys_batch(r * 1000, 1, 10),
                                          *env().gpu,
                                          utils::default_stream(),
                                          std::chrono::seconds{30});
  });
  for (worker_t r = 0; r < 2; ++r) {
    REQUIRE(got[r].size() == 2);
    REQUIRE(got[r][1] != nullptr);
    CHECK(keys_of(*got[r][1]).front() == 1000);
  }
}

TEST_CASE("a gather whose callback throws still fails its query for the others",
          "[exchange][collectives]")
{
  struct recording : sirius::exchange::inbound {
    std::mutex mutex;
    std::exception_ptr error;
    void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override {}
    void on_end(worker_t) override {}
    void on_error(std::exception_ptr e) override
    {
      std::lock_guard lock{mutex};
      error = std::move(e);
    }
    [[nodiscard]] std::exception_ptr failed()
    {
      std::lock_guard lock{mutex};
      return error;
    }
  };
  workers c(2);
  // The same query's next stream: told of the failure after the gather, whose callback throws.
  auto const other = std::make_shared<recording>();
  c.all[0].service->attach(sirius::exchange::make_stream_id(21, 2), other);
  // Worker 1 never takes part: the limit ends the gather, and its callback throws each time.
  sirius::exchange::pending_all_gather pending(
    *c.all[0].service,
    sirius::exchange::make_stream_id(21, 1),
    keys_batch(0, 1, 10),
    [] { throw std::runtime_error("injected callback failure"); },
    std::chrono::milliseconds{200});
  wait_until([&] { return other->failed() != nullptr; });
  CHECK_THROWS_WITH(std::rethrow_exception(other->failed()),
                    Catch::Matchers::ContainsSubstring("injected callback failure"));
  CHECK(pending.complete());
  // Worker 1 hears of it too.
  CHECK_THROWS_WITH(sirius::exchange::all_gather(*c.all[1].service,
                                                 sirius::exchange::make_stream_id(21, 3),
                                                 nullptr,
                                                 *env().gpu,
                                                 utils::default_stream(),
                                                 std::chrono::seconds{30}),
                    Catch::Matchers::ContainsSubstring("injected callback failure"));

  // The transport did not fail: another query's all-gather goes through on both workers.
  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> got(2);
  on_every_worker(2, [&](worker_t r) {
    got[r] = sirius::exchange::all_gather(*c.all[r].service,
                                          sirius::exchange::make_stream_id(22, 1),
                                          keys_batch(r * 1000, 1, 10),
                                          *env().gpu,
                                          utils::default_stream(),
                                          std::chrono::seconds{30});
  });
  for (worker_t r = 0; r < 2; ++r) {
    REQUIRE(got[r].size() == 2);
    REQUIRE(got[r][1] != nullptr);
    CHECK(keys_of(*got[r][1]).front() == 1000);
  }
}

TEST_CASE("the boundary task is sized for a sample with fewer rows than the exchange's boundaries",
          "[exchange][collectives]")
{
  // What worker 0's task that makes the boundaries is sized at when the whole sample is its one
  // key row.
  auto const peak_bytes = [](worker_t world) {
    workers c(world);
    std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
    for (worker_t r = 0; r < world; ++r) {
      hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
        c.all[r].service,
        24,
        *env().gpu,
        std::vector<cudf::order>{cudf::order::ASCENDING},
        std::vector<cudf::null_order>{cudf::null_order::BEFORE},
        [](std::shared_ptr<cudf::table const>, std::vector<double>) {}));
    }
    auto const key = keys_table(7, 1, 1);
    hooks[0]->share({key->view(), 1 << 20, 1 << 20, 4, {}}, utils::default_stream());
    for (worker_t r = 1; r < world; ++r) {
      hooks[r]->share({{}, 0, 1 << 20, 1, {}}, utils::default_stream());
    }
    wait_until([&] { return hooks[0]->ready(); });
    return hooks[0]->make_peak_bytes();
  };
  // The exchange takes world - 1 boundaries, each a copy of the one row. Beside them the task holds
  // this worker's own boundaries, and no merged sample: the one summary is the sample as it stands.
  // 1 + 1 times the row for two workers, 1 + 3 for four.
  auto const two  = peak_bytes(2);
  auto const four = peak_bytes(4);
  REQUIRE(two > 0);
  CHECK(2 * two == four);
}

TEST_CASE("a worker with no sample reserves for the boundaries of its incoming ranges",
          "[exchange][collectives]")
{
  worker_t const world = 2;
  workers c(world);
  bool const split = GENERATE(false, true);
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      26,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](std::shared_ptr<cudf::table const>, std::vector<double>) {}));
  }
  // Worker 1 contributes all 4.8 billion estimated rows and all the sample keys.
  auto const keys      = keys_table(0, 1, 1'000);
  auto const key_bytes = 1'000 * sizeof(std::int64_t);
  hooks[0]->share({{}, 0, 1 << 20, 1, {}, split}, utils::default_stream());
  hooks[1]->share({keys->view(), 1 << 20, 1 << 20, 4, {}, split, {{0, 4'800'000'000ULL}}},
                  utils::default_stream());
  wait_until([&] { return hooks[0]->ready() && hooks[1]->ready(); });

  // A split-enabled receiver needs the exchange boundary plus its own boundaries.
  auto const copies = split ? 2 : 1;
  CHECK(hooks[0]->make_peak_bytes() >= copies * key_bytes);
  CHECK(hooks[0]->make_peak_bytes() < (copies + 1) * key_bytes);
  // Worker 1 needs its own boundaries in either case.
  CHECK(hooks[1]->make_peak_bytes() >= 2 * key_bytes);
  CHECK(hooks[1]->make_peak_bytes() < 3 * key_bytes);
  for (worker_t r = 0; r < world; ++r) {
    auto const made = hooks[r]->make(utils::default_stream());
    // Worker 0 receives 2.4 billion rows, which need three ranges. Worker 1's own 4.8 billion
    // need five if they all come back to it, whatever its own sizing chose.
    if (split) { CHECK(made.num_partitions == (r == 0 ? 3 : 5)); }
  }
}

TEST_CASE("a boundary task that fails after copying a summary from host retries from what it holds",
          "[exchange][collectives]")
{
  workers c(2);
  constexpr sirius::exchange::stream_id stream = 27;
  std::shared_ptr<cudf::table const> boundaries;
  bool failed_once = false;
  sirius::op::sample_all_gather_boundaries hook(
    c.all[0].service,
    stream,
    *env().gpu,
    std::vector<cudf::order>{cudf::order::ASCENDING},
    std::vector<cudf::null_order>{cudf::null_order::BEFORE},
    [&](std::shared_ptr<cudf::table const> made, std::vector<double>) {
      // Runs once the task has read the copied summary on its stream.
      if (!std::exchange(failed_once, true)) {
        throw rmm::out_of_memory("injected after the copy from host");
      }
      boundaries = std::move(made);
    });
  // Worker 0 has no sample. Worker 1's summary finds no room on worker 0's GPU and lands on host.
  auto const summary   = keys_batch(0, 1, 1'000);
  auto const key_bytes = 1'000 * sizeof(std::int64_t);
  std::optional<sirius::exchange::pending_all_gather> peer;
  {
    auto const hold = hold_gpu();
    hook.share({{}, 0, 1 << 20, 1, {}}, utils::default_stream());
    peer.emplace(*c.all[1].service, stream, summary);
    wait_until([&] { return hook.ready(); });
  }
  // This GPU tracks its reservations per stream, so the copy from host is charged outside the
  // task's reservation and the task is sized for the exchange's one boundary alone.
  CHECK(hook.make_peak_bytes() >= key_bytes);
  CHECK(hook.make_peak_bytes() < 2 * key_bytes);

  // The first attempt fails with its copy of the summary made and read. The summary itself stays
  // held, so the retry copies it again and makes the boundary.
  CHECK_THROWS_AS(hook.make(utils::default_stream()), rmm::out_of_memory);
  CHECK(hook.holds_gathered_samples());
  CHECK(boundaries == nullptr);
  static_cast<void>(hook.make(utils::default_stream()));
  CHECK_FALSE(hook.holds_gathered_samples());
  REQUIRE(boundaries != nullptr);
  // The middle key of the one summary.
  CHECK(keys_of(*boundaries) == std::vector<std::int64_t>{500});
}

TEST_CASE("a receiver that throws when told of a failure is passed over without its warning",
          "[exchange][collectives]")
{
  struct throwing : sirius::exchange::inbound {
    void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override {}
    void on_end(worker_t) override {}
    void on_error(std::exception_ptr) override
    {
      throw std::runtime_error("injected error callback failure");
    }
  };
  struct recording : sirius::exchange::inbound {
    std::mutex mutex;
    std::exception_ptr error;
    void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override {}
    void on_end(worker_t) override {}
    void on_error(std::exception_ptr e) override
    {
      std::lock_guard lock{mutex};
      error = std::move(e);
    }
    [[nodiscard]] std::exception_ptr failed()
    {
      std::lock_guard lock{mutex};
      return error;
    }
  };
  // Fails to write the warning about a receiver that threw, and passes every other record on.
  struct no_such_warning final : sirius::log::sink {
    explicit no_such_warning(std::shared_ptr<sirius::log::sink> next) : rest(std::move(next)) {}
    void set_level(sirius::log::level) override {}
    [[nodiscard]] bool should_log(sirius::log::level level) const override
    {
      return level == sirius::log::level::warn || rest->should_log(level);
    }
    void log(sirius::log::level level,
             const std::source_location& location,
             std::string_view message) override
    {
      if (message.find("threw when told of an error") != std::string_view::npos) {
        ++attempts;
        throw std::runtime_error("injected diagnostic failure");
      }
      if (rest->should_log(level)) { rest->log(level, location, message); }
    }
    bool flush() override { return rest->flush(); }

    std::shared_ptr<sirius::log::sink> rest;
    std::atomic<int> attempts{0};
  };
  struct restore_sink {
    std::shared_ptr<sirius::log::sink> previous;
    ~restore_sink() { sirius::log::set_sink(std::move(previous)); }
  };

  workers c(2);
  constexpr sirius::exchange::distributed_query_id query = 28;
  // Told in stream order: the one that throws first, then the same query's next stream.
  c.all[0].service->attach(sirius::exchange::make_stream_id(query, 1),
                           std::make_shared<throwing>());
  auto const other = std::make_shared<recording>();
  c.all[0].service->attach(sirius::exchange::make_stream_id(query, 2), other);

  auto const sink = std::make_shared<no_such_warning>(sirius::log::get_sink());
  {
    restore_sink restore{sink->rest};
    sirius::log::set_sink(sink);
    CHECK_NOTHROW(c.all[0].service->abort(query, "injected failure"));
  }
  CHECK(sink->attempts.load() == 1);
  // The receiver after the one that threw was still told.
  REQUIRE(static_cast<bool>(other->failed()));
  CHECK_THROWS_WITH(std::rethrow_exception(other->failed()),
                    Catch::Matchers::ContainsSubstring("injected failure"));
  // So were the peers.
  CHECK_THROWS_WITH(sirius::exchange::all_gather(*c.all[1].service,
                                                 sirius::exchange::make_stream_id(query, 3),
                                                 nullptr,
                                                 *env().gpu,
                                                 utils::default_stream(),
                                                 std::chrono::seconds{30}),
                    Catch::Matchers::ContainsSubstring("injected failure"));
}

TEST_CASE("an exchange service keeps the tick callback it is given", "[exchange][collectives]")
{
  // Before the workers, whose engine threads call into them.
  std::atomic<int> ticks{0};
  std::atomic<int> calls{0};
  sirius::exchange::transport::options opts;
  opts.on_tick = [&ticks](std::chrono::steady_clock::time_point) { ++ticks; };
  workers c(2, opts);
  // The receivers are still told the time: worker 1 never takes part.
  sirius::exchange::pending_all_gather pending(
    *c.all[0].service,
    sirius::exchange::make_stream_id(20, 1),
    keys_batch(0, 1, 10),
    [&calls] { ++calls; },
    std::chrono::milliseconds{300});
  wait_until([&] { return ticks.load() > 0 && calls.load() > 0; });
  CHECK_THROWS_WITH(pending.tables(*env().gpu, utils::default_stream()),
                    Catch::Matchers::ContainsSubstring("1 of 2 workers in 300 ms"));
}

TEST_CASE("a worker that never shares its sample fails the others at the gather's limit",
          "[exchange][collectives]")
{
  // Before the workers, whose engine threads call into it.
  std::atomic<int> wakes{0};
  workers c(2);
  sirius::op::sample_all_gather_boundaries hook(
    c.all[0].service,
    25,
    *env().gpu,
    std::vector<cudf::order>{cudf::order::ASCENDING},
    std::vector<cudf::null_order>{cudf::null_order::BEFORE},
    [](std::shared_ptr<cudf::table const>, std::vector<double>) {},
    std::chrono::milliseconds{500});
  hook.on_ready([&wakes] { ++wakes; });
  auto const keys = keys_table(0, 1, 1'000);
  sirius::op::cross_worker_sort_boundaries::request const mine{
    keys->view(), 1 << 20, 1 << 20, 4, {}};

  // Worker 1 never shares. Sharing returns at once; the limit ends the wait and wakes the pipeline.
  hook.share(mine, utils::default_stream());
  CHECK_FALSE(hook.ready());
  wait_until([&] { return hook.ready(); });
  wait_until([&] { return wakes.load() > 0; });
  // The failure is known before a task is made for it, and that task would hold nothing.
  CHECK_THROWS_WITH(hook.throw_if_failed(),
                    Catch::Matchers::ContainsSubstring("1 of 2 workers in 500 ms"));
  CHECK(hook.make_peak_bytes() == 0);
  CHECK_THROWS_WITH(hook.make(utils::default_stream()),
                    Catch::Matchers::ContainsSubstring("1 of 2 workers in 500 ms"));
}

TEST_CASE("an all-gather that times out leaves its stream free to attach again",
          "[exchange][collectives]")
{
  struct ignoring : sirius::exchange::inbound {
    void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override {}
    void on_end(worker_t) override {}
    void on_error(std::exception_ptr) override {}
  };
  workers c(2);
  auto const stream = sirius::exchange::make_stream_id(8, 1);
  // Worker 1 never takes part.
  CHECK_THROWS_AS(sirius::exchange::all_gather(*c.all[0].service,
                                               stream,
                                               keys_batch(0, 1, 10),
                                               *env().gpu,
                                               utils::default_stream(),
                                               std::chrono::milliseconds{200}),
                  sirius::internal_exception);
  CHECK_NOTHROW(c.all[0].service->attach(stream, std::make_shared<ignoring>()));
}

TEST_CASE("all-gather brings tables that landed on host back to the GPU", "[exchange][collectives]")
{
  workers c(2);
  std::vector<std::shared_ptr<cucascade::data_batch>> mine;
  std::vector<table_digest> want;
  for (worker_t r = 0; r < 2; ++r) {
    mine.push_back(gpu_batch(sample_table(1'000 + r)));
    want.push_back(digest(mine.back()));
  }
  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> got(2);
  auto const before = sirius::spill::io_stats::get().snapshot();
  {
    // With no GPU room, each peer's table lands on host.
    auto const hold = hold_gpu();
    on_every_worker(2, [&](worker_t r) {
      got[r] = sirius::exchange::all_gather(*c.all[r].service,
                                            13,
                                            mine[r],
                                            *env().gpu,
                                            utils::default_stream(),
                                            std::chrono::seconds{30});
    });
  }
  auto const after           = sirius::spill::io_stats::get().snapshot();
  std::uint64_t copied_bytes = 0;
  for (worker_t r = 0; r < 2; ++r) {
    REQUIRE(got[r].size() == 2);
    for (worker_t from = 0; from < 2; ++from) {
      REQUIRE(got[r][from] != nullptr);
      {
        auto const ro = got[r][from]->to_read_only();
        CHECK(ro.get_current_tier() == Tier::GPU);
        if (from != r) { copied_bytes += ro.get_data()->get_size_in_bytes(); }
      }
      CHECK(digest(got[r][from]) == want[from]);
    }
  }
  // The spill counters hold both ends: one landing in host memory per worker, and the copy of
  // each back to the GPU as a read from host of the bytes that landed.
  CHECK(after.exchange_to_host_batches - before.exchange_to_host_batches == 2);
  CHECK(after.from_host_batches - before.from_host_batches == 2);
  CHECK(after.from_host_stored_bytes - before.from_host_stored_bytes ==
        after.exchange_to_host_stored_bytes - before.exchange_to_host_stored_bytes);
  CHECK(after.from_host_device_bytes - before.from_host_device_bytes == copied_bytes);
}

TEST_CASE("a worker that leaves an all-gather does not wait, and the others go on without it",
          "[exchange][collectives]")
{
  workers c(3);
  // Worker 2 leaves before the others start: it must not need them, as its peers' all-gathers may
  // be what it would otherwise wait behind.
  sirius::exchange::leave_all_gather(*c.all[2].service, 12);
  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> got(2);
  on_every_worker(2, [&](worker_t r) {
    got[r] = sirius::exchange::all_gather(*c.all[r].service,
                                          12,
                                          keys_batch(r * 1000, 1, 10),
                                          *env().gpu,
                                          utils::default_stream(),
                                          std::chrono::seconds{30});
  });
  for (worker_t r = 0; r < 2; ++r) {
    REQUIRE(got[r].size() == 3);
    REQUIRE(got[r][0] != nullptr);
    REQUIRE(got[r][1] != nullptr);
    CHECK(got[r][2] == nullptr);
    CHECK(keys_of(*got[r][1]).front() == 1000);
  }
}

TEST_CASE("all-gather gives every worker every worker's table, in worker order",
          "[exchange][collectives]")
{
  workers c(3);
  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> got(3);
  on_every_worker(3, [&](worker_t r) {
    // Worker 1 contributes nothing.
    auto mine = r == 1 ? nullptr : keys_batch(r * 1000, 1, 10 + static_cast<int>(r));
    got[r]    = sirius::exchange::all_gather(
      *c.all[r].service, 11, mine, *env().gpu, utils::default_stream());
  });
  for (worker_t r = 0; r < 3; ++r) {
    REQUIRE(got[r].size() == 3);
    REQUIRE(got[r][0] != nullptr);
    CHECK(got[r][1] == nullptr);
    REQUIRE(got[r][2] != nullptr);
    CHECK(keys_of(*got[r][0]).front() == 0);
    CHECK(keys_of(*got[r][0]).size() == 10);
    CHECK(keys_of(*got[r][2]).front() == 2000);
    CHECK(keys_of(*got[r][2]).size() == 12);
  }
}

TEST_CASE("distributed SORT_SAMPLE sets the same exchange boundaries on every worker",
          "[exchange][collectives]")
{
  worker_t const world = 3;
  workers c(world);
  std::vector<cucascade::shared_data_repository> repos(world);
  std::vector<std::unique_ptr<sirius_physical_sort_sample>> samples;
  std::vector<std::shared_ptr<cudf::table const>> boundaries(world);
  for (worker_t r = 0; r < world; ++r) {
    samples.push_back(
      make_sample({c.all[r].service,
                   21,
                   env().gpu,
                   [&boundaries, r](std::shared_ptr<cudf::table const> b, std::vector<double>) {
                     boundaries[r] = std::move(b);
                   }}));
  }
  // Skewed inputs: worker 0 holds low keys, worker 1 spread ones, worker 2 none at all.
  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> inputs(world);
  inputs[0] = {keys_batch(0, 1, 20'000), keys_batch(20'000, 1, 20'000)};
  inputs[1] = {keys_batch(0, 7, 20'000)};
  on_every_worker(world, [&](worker_t r) {
    hand_over(*samples[r], repos[r], inputs[r]);
    make_boundaries(*samples[r]);
  });

  for (worker_t r = 0; r < world; ++r) {
    REQUIRE(samples[r]->boundaries_computed());
    REQUIRE(boundaries[r] != nullptr);
    // The gathered samples are gone, with the plan still alive; the boundaries are not.
    CHECK_FALSE(gathering(*samples[r]).holds_gathered_samples());
    CHECK(keys_of(*boundaries[r]) == keys_of(*boundaries[0]));
  }
  auto const eb = keys_of(*boundaries[0]);
  REQUIRE(eb.size() == world - 1);
  CHECK(eb[0] < eb[1]);
  // Each worker that splits keeps its partitions inside its own range; worker 2, with no input,
  // keeps one partition.
  for (worker_t r = 0; r < world; ++r) {
    if (samples[r]->get_num_partitions() <= 1) { continue; }
    for (auto const k : keys_of(samples[r]->get_partition_boundaries())) {
      if (r > 0) { CHECK(k >= eb[r - 1]); }
      if (r + 1 < world) { CHECK(k < eb[r]); }
    }
  }
  CHECK(samples[0]->get_num_partitions() > 1);
  CHECK(samples[1]->get_num_partitions() > 1);
  CHECK(samples[2]->get_num_partitions() == 1);
}

TEST_CASE("an OOM in the task that makes the boundaries retries without gathering again",
          "[exchange][collectives]")
{
  worker_t const world = 2;
  workers c(world);
  std::vector<cucascade::shared_data_repository> repos(world);
  std::vector<std::unique_ptr<sirius_physical_sort_sample>> samples;
  std::vector<std::shared_ptr<cudf::table const>> boundaries(world);
  bool failed_once = false;
  for (worker_t r = 0; r < world; ++r) {
    samples.push_back(make_sample(
      {c.all[r].service,
       22,
       env().gpu,
       [&boundaries, &failed_once, r](std::shared_ptr<cudf::table const> b, std::vector<double>) {
         // Runs once every worker's sample is in.
         if (r == 0 && !std::exchange(failed_once, true)) {
           throw rmm::out_of_memory("injected after the all-gather");
         }
         boundaries[r] = std::move(b);
       }}));
  }
  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> inputs(world);
  inputs[0]        = {keys_batch(0, 1, 20'000)};
  inputs[1]        = {keys_batch(0, 7, 20'000)};
  auto const start = std::chrono::steady_clock::now();
  on_every_worker(world, [&](worker_t r) {
    hand_over(*samples[r], repos[r], inputs[r]);
    run_boundary_task(*samples[r]);
    wait_until([&] { return samples[r]->cross_worker_boundaries()->ready(); });
    auto task = sirius::test::sort_range::claim_boundary_task(
      *samples[r], *env().gpu, utils::default_stream());
    if (r == 0) {
      CHECK_THROWS_AS(samples[r]->execute(*task, utils::default_stream()), rmm::out_of_memory);
      CHECK_FALSE(samples[r]->boundaries_computed());
      CHECK(samples[r]->get_next_task_input_data() == nullptr);
      // Kept for the retry.
      CHECK(gathering(*samples[r]).holds_gathered_samples());
    }
    static_cast<void>(samples[r]->execute(*task, utils::default_stream()));
  });
  CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds{30});
  for (worker_t r = 0; r < world; ++r) {
    REQUIRE(samples[r]->boundaries_computed());
    REQUIRE(boundaries[r] != nullptr);
    CHECK_FALSE(gathering(*samples[r]).holds_gathered_samples());
  }
  CHECK(keys_of(*boundaries[0]) == keys_of(*boundaries[1]));
}

TEST_CASE("a DESC NULLS LAST range exchange keeps worker order and puts NULLs on the last worker",
          "[exchange][collectives]")
{
  worker_t const world = 3;
  workers c(world);
  constexpr int rows  = 10'000;
  constexpr int nulls = 100;
  // Each worker's batch sorted DESC NULLS LAST: distinct descending keys, then its NULLs.
  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> inputs(world);
  for (worker_t r = 0; r < world; ++r) {
    std::vector<std::int64_t> keys(rows);
    for (int i = 0; i < rows; ++i) {
      keys[i] = std::int64_t{3} * (rows - i) + r;
    }
    auto column = numeric_column(cudf::data_type{cudf::type_id::INT64}, keys);
    null_rows(*column, [](cudf::size_type i) { return i >= rows - nulls; });
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::move(column));
    inputs[r] = {gpu_batch(std::make_unique<cudf::table>(std::move(columns)))};
  }
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < world; ++r) {
    sources.push_back(std::make_unique<sirius::op::sirius_physical_exchange_source>(
      key_types(), 0, c.all[r].service, 33, std::set<worker_t>{0, 1, 2}, false));
  }
  exchange_spec spec;
  spec.routing         = exchange_spec::mode::range;
  spec.key_columns     = {0};
  spec.column_order    = {cudf::order::DESCENDING};
  spec.null_precedence = {sirius::op::to_cudf_null_order(duckdb::OrderType::DESCENDING,
                                                         duckdb::OrderByNullType::NULLS_LAST)};

  on_every_worker(world, [&](worker_t r) {
    sirius::op::sirius_physical_exchange_sink sink(key_types(), 0, c.all[r].service, 33, spec);
    cucascade::shared_data_repository repo;
    auto sample =
      make_local_sample(duckdb::OrderType::DESCENDING, duckdb::OrderByNullType::NULLS_LAST);
    sirius::planner::install_sort_boundaries(*sample, sink, c.all[r].service, 34, *env().gpu);
    hand_over(*sample, repo, inputs[r]);
    make_boundaries(*sample);
    // The batches reach the sink only now: the boundary tasks take none.
    pipelineable_operator_data data{inputs[r]};
    auto out    = sample->execute(data, utils::default_stream());
    auto routed = sink.execute(*out, utils::default_stream());
    sink.sink(*routed, utils::default_stream());
    sink.finalize_operator();
  });

  std::size_t total = 0;
  std::optional<std::int64_t> previous_min;
  for (worker_t r = 0; r < world; ++r) {
    std::vector<std::int64_t> mine;
    cudf::size_type null_count = 0;
    while (!sources[r]->all_ports_empty()) {
      auto data = sources[r]->get_next_task_input_data();
      if (!data) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
        continue;
      }
      for (auto const& b : dynamic_cast<pipelineable_operator_data&>(*data).get_data_batches()) {
        auto const view = sirius::get_cudf_table_view(b->to_read_only());
        total += static_cast<std::size_t>(view.num_rows());
        null_count += view.column(0).null_count();
        // Each slice stays sorted DESC NULLS LAST: its valid keys come first.
        auto k = keys_of(*b);
        k.resize(k.size() - static_cast<std::size_t>(view.column(0).null_count()));
        CHECK(std::is_sorted(k.rbegin(), k.rend()));
        mine.insert(mine.end(), k.begin(), k.end());
      }
    }
    if (r + 1 < world) {
      CHECK(null_count == 0);
    } else {
      CHECK(null_count == static_cast<cudf::size_type>(world * nulls));
    }
    if (mine.empty()) { continue; }
    // Ranges follow worker order, descending: every key of worker r is at most worker r - 1's
    // least.
    auto const [lo, hi] = std::minmax_element(mine.begin(), mine.end());
    if (previous_min) { CHECK(*hi <= *previous_min); }
    previous_min = *lo;
  }
  CHECK(total == static_cast<std::size_t>(world * rows));
}

TEST_CASE("a range exchange on gathered boundaries leaves every worker a sorted range",
          "[exchange][collectives]")
{
  worker_t const world = 3;
  workers c(world);
  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> inputs(world);
  for (worker_t r = 0; r < world; ++r) {
    inputs[r] = {keys_batch(r, 3, 10'000), keys_batch(30'000 + r, 5, 10'000)};
  }
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < world; ++r) {
    std::set<worker_t> const senders{0, 1, 2};
    sources.push_back(std::make_unique<sirius::op::sirius_physical_exchange_source>(
      key_types(), 0, c.all[r].service, 31, senders, false));
  }
  exchange_spec spec;
  spec.routing         = exchange_spec::mode::range;
  spec.key_columns     = {0};
  spec.column_order    = {cudf::order::ASCENDING};
  spec.null_precedence = {cudf::null_order::BEFORE};

  // As in a plan: SORT_SAMPLE's boundaries go to the EXCHANGE_SINK after it.
  on_every_worker(world, [&](worker_t r) {
    sirius::op::sirius_physical_exchange_sink sink(key_types(), 0, c.all[r].service, 31, spec);
    cucascade::shared_data_repository repo;
    auto sample = make_local_sample();
    sirius::planner::install_sort_boundaries(*sample, sink, c.all[r].service, 32, *env().gpu);
    hand_over(*sample, repo, inputs[r]);
    make_boundaries(*sample);
    // The batches reach the sink only now: the boundary tasks take none.
    pipelineable_operator_data data{inputs[r]};
    auto out    = sample->execute(data, utils::default_stream());
    auto routed = sink.execute(*out, utils::default_stream());
    sink.sink(*routed, utils::default_stream());
    sink.finalize_operator();
  });

  std::vector<std::int64_t> all;
  std::int64_t previous_max = -1;
  for (worker_t r = 0; r < world; ++r) {
    std::vector<std::int64_t> mine;
    while (!sources[r]->all_ports_empty()) {
      auto data = sources[r]->get_next_task_input_data();
      if (!data) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
        continue;
      }
      for (auto const& b : dynamic_cast<pipelineable_operator_data&>(*data).get_data_batches()) {
        auto k = keys_of(*b);
        CHECK(std::is_sorted(k.begin(), k.end()));
        mine.insert(mine.end(), k.begin(), k.end());
      }
    }
    REQUIRE(!mine.empty());
    // Ranges follow worker order: all of worker r's keys are above worker r - 1's.
    auto const [lo, hi] = std::minmax_element(mine.begin(), mine.end());
    CHECK(*lo > previous_max);
    previous_max = *hi;
    all.insert(all.end(), mine.begin(), mine.end());
  }
  std::vector<std::int64_t> expected;
  for (worker_t r = 0; r < world; ++r) {
    for (std::int64_t i = 0; i < 10'000; ++i) {
      expected.push_back(r + 3 * i);
      expected.push_back(30'000 + r + 5 * i);
    }
  }
  std::sort(expected.begin(), expected.end());
  std::sort(all.begin(), all.end());
  CHECK(all == expected);
}

TEST_CASE("a distributed sort cuts a key with many rows across workers and their partitions",
          "[exchange][collectives]")
{
  bool const split_equal_keys = GENERATE(false, true);
  CAPTURE(split_equal_keys);
  worker_t const world = 2;
  workers c(world);
  // A worker's input is 60,000 rows, 480,000 bytes: it measures that and asks for eight ranges of
  // 64 KiB.
  constexpr int rows           = 30'000;
  constexpr std::int64_t heavy = 1'000'000;
  // One key holds half of all rows. Worker 0 has distinct keys below it and half of its rows;
  // worker 1 the other half and distinct keys above it.
  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> inputs(world);
  {
    auto below = sequence(0, 1, rows);
    below.insert(below.end(), rows, heavy);
    std::vector<std::int64_t> above(rows, heavy);
    auto const higher = sequence(heavy + 1, 1, rows);
    above.insert(above.end(), higher.begin(), higher.end());
    inputs[0] = {batch_of(below)};
    inputs[1] = {batch_of(above)};
  }
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < world; ++r) {
    sources.push_back(std::make_unique<sirius::op::sirius_physical_exchange_source>(
      key_types(), 0, c.all[r].service, 35, std::set<worker_t>{0, 1}, false));
  }
  exchange_spec spec;
  spec.routing         = exchange_spec::mode::range;
  spec.key_columns     = {0};
  spec.column_order    = {cudf::order::ASCENDING};
  spec.null_precedence = {cudf::null_order::BEFORE};

  // The sinks and the input repositories before the samples, whose hooks hand the sinks the
  // exchange's boundaries and whose ports read the repositories.
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_sink>> sinks(world);
  std::vector<cucascade::shared_data_repository> repos(world);
  std::vector<std::unique_ptr<sirius_physical_sort_sample>> samples(world);
  on_every_worker(world, [&](worker_t r) {
    sinks[r] = std::make_unique<sirius::op::sirius_physical_exchange_sink>(
      key_types(), 0, c.all[r].service, 35, spec);
    samples[r] = make_local_sample(split_equal_keys ? sirius::op::split_equal_keys::yes
                                                    : sirius::op::split_equal_keys::no);
    sirius::planner::install_sort_boundaries(
      *samples[r], *sinks[r], c.all[r].service, 36, *env().gpu);
    hand_over(*samples[r], repos[r], inputs[r]);
    make_boundaries(*samples[r]);
    pipelineable_operator_data data{inputs[r]};
    auto out    = samples[r]->execute(data, utils::default_stream());
    auto routed = sinks[r]->execute(*out, utils::default_stream());
    sinks[r]->sink(*routed, utils::default_stream());
    sinks[r]->finalize_operator();
  });

  // Each worker's SORT_PARTITION cuts what the exchange sent it.
  std::vector<std::vector<sort_range_rows>> ranges(world);
  for (worker_t r = 0; r < world; ++r) {
    ranges[r] = partition_received(*samples[r], *sources[r], r);
  }

  // No row is lost, and the ranges are in key order on each worker and from worker 0 to worker 1.
  std::size_t total = 0;
  std::optional<std::int64_t> previous_top;
  std::vector<std::size_t> received(world, 0);
  for (worker_t r = 0; r < world; ++r) {
    for (auto const& in : ranges[r]) {
      total += in.rows;
      received[r] += in.rows;
      if (in.rows == 0) { continue; }
      if (previous_top) { CHECK(in.low >= *previous_top); }
      previous_top = in.top;
    }
  }
  CHECK(total == static_cast<std::size_t>(4 * rows));

  if (!split_equal_keys) {
    // Every row of the heavy key goes to worker 1, and to one of its ranges.
    CHECK(received[0] == static_cast<std::size_t>(rows));
    CHECK(received[1] == static_cast<std::size_t>(3 * rows));
    std::size_t largest = 0;
    std::size_t empty   = 0;
    for (auto const& in : ranges[1]) {
      largest = std::max(largest, in.rows);
      empty += in.rows == 0 ? 1 : 0;
    }
    CHECK(largest >= static_cast<std::size_t>(2 * rows));
    CHECK(empty > 0);
    for (worker_t r = 0; r < world; ++r) {
      CHECK(samples[r]->get_equal_key_fractions().empty());
      CHECK_FALSE(samples[r]->get_range_sample_stats().split_equal_keys);
      CHECK(samples[r]->get_range_sample_stats().split_boundaries == 0);
    }
    return;
  }

  // The heavy key is cut between the workers: each receives half of all rows, to the row. That
  // holds for this fixture: a worker's 60,000 key rows are 480,000 bytes of the 1 MiB sample
  // target, so its summary is 468 of the 1,024 summary rows, 234 of them the heavy key. The global
  // sample of 936 rows has the heavy key on rows 234 to 701 and the exchange's boundary on row 468:
  // the fraction is 234 / 468 = 1/2, and half of a batch's 30,000 heavy rows is a whole number
  // whatever the batch's rounding offset. A fixture with another summary size has another
  // fraction: expect the rows that fraction gives, and allow one row per batch for the rounding.
  CHECK(received[0] == static_cast<std::size_t>(2 * rows));
  CHECK(received[1] == static_cast<std::size_t>(2 * rows));
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    auto const& mine = ranges[r];
    REQUIRE(mine.size() > 2);
    auto const stats      = samples[r]->get_range_sample_stats();
    auto const& fractions = samples[r]->get_equal_key_fractions();
    CHECK(stats.split_equal_keys);
    // One fraction per boundary: it rises through the boundaries on the heavy key, and is 0 on
    // every other key, which the sample holds once.
    REQUIRE(fractions.size() == mine.size() - 1);
    auto const bounds = keys_of(samples[r]->get_partition_boundaries());
    REQUIRE(bounds.size() == fractions.size());
    std::optional<double> previous;
    for (std::size_t i = 0; i < fractions.size(); ++i) {
      if (bounds[i] != heavy) {
        CHECK(fractions[i] == 0);
        continue;
      }
      CHECK(fractions[i] >= 0);
      CHECK(fractions[i] < 1);
      if (previous) { CHECK(fractions[i] > *previous); }
      previous = fractions[i];
    }
    CHECK(stats.split_boundaries > 1);
    // Every range holds about its share of what the worker received.
    auto const share = received[r] / mine.size();
    for (auto const& in : mine) {
      CHECK(in.rows <= share * 3 / 2);
      CHECK(in.rows >= share / 2);
    }
  }
}

TEST_CASE("sort sizing counts the planner once and rounds the worker share up",
          "[exchange][collectives]")
{
  using sirius::exchange::input_estimate;
  using sirius::exchange::input_size;
  using sirius::op::share_sort_input;
  std::vector<input_estimate> estimates{{{10, 1}, {200, 20}}, {{20, 2}, {200, 20}}, {{60, 6}, {}}};
  CHECK(share_sort_input(estimates).mean == input_size{67, 7});
  estimates[2].local = {201, 21};
  CHECK(share_sort_input(estimates).mean == input_size{77, 8});
  auto const max = std::numeric_limits<std::uint64_t>::max();
  estimates.assign(3, input_estimate{{max, max}, {}});
  CHECK(share_sort_input(estimates).mean == input_size{max, max});
}

TEST_CASE("sort sizing takes each sender's unread rows at its own row width",
          "[exchange][collectives]")
{
  using sirius::exchange::input_estimate;
  using sirius::exchange::input_size;
  constexpr std::uint64_t planned = 4'000'000;
  constexpr std::size_t target    = std::size_t{16} << 20;
  // Four senders with rows of 1,024, 16, 16 and 16 bytes, a million rows each, all still
  // reading. An even exchange sends each worker a million rows of 268 bytes on average.
  SECTION("senders that had read as many rows")
  {
    constexpr std::uint64_t read = 1'000;
    std::vector<input_estimate> estimates;
    for (std::uint64_t const width : {1'024, 16, 16, 16}) {
      estimates.push_back({{width * read, read}, {width * planned, planned}});
    }
    auto const shares = sirius::op::share_sort_input(estimates);
    CHECK(shares.mean == input_size{268 * planned / 4, planned / 4});
    // A worker that gets its own rows back is sized at its own width: the wide sender's million
    // rows need 62 ranges of 16 MiB, a narrow sender's one.
    auto const wide = sirius::op::own_sort_input(estimates[0], shares);
    CHECK(wide == input_size{1'024 * planned / 4, planned / 4});
    CHECK(sirius::op::size_own_sort_ranges(estimates, estimates[0], 1, target, 4'096, 4) == 62);
    auto const narrow = sirius::op::own_sort_input(estimates[1], shares);
    CHECK(narrow == input_size{16 * planned / 4, planned / 4});
    // 16 ranges hold a worker's equal share, which a narrow sender keeps. Sized by the widest
    // sender they would be 62.
    CHECK(sirius::op::size_own_sort_ranges(estimates, estimates[1], 1, target, 4'096, 4) == 16);
  }
  SECTION("senders that had read as many bytes")
  {
    // A sample is cut off by bytes. Of 1 MiB the wide sender had read 1,024 rows and each narrow
    // sender 65,536. Weighed by the rows read, the narrow rows would stand for nearly all the
    // input: 21 MB for each worker, in two ranges.
    constexpr std::uint64_t read_bytes = std::uint64_t{1} << 20;
    std::vector<input_estimate> estimates;
    for (std::uint64_t const width : {1'024, 16, 16, 16}) {
      estimates.push_back({{read_bytes, read_bytes / width}, {width * planned, planned}});
    }
    auto const shares = sirius::op::share_sort_input(estimates);
    // The 3,802,368 rows not read yet, a quarter to each sender at its width, and the 4 MiB read.
    CHECK(shares.mean == input_size{255'807'232, planned / 4});
    CHECK(sirius::op::size_own_sort_ranges(estimates, estimates[1], 1, target, 4'096, 4) == 16);
  }
  SECTION("senders whose planner estimates differ")
  {
    // A scan projection keeps the ratio its worker measured. Four equal shards of eight-byte
    // rows, one whose filter passes every row and three whose filters pass one in a hundred:
    // the workers project 4,000,000, 40,000, 40,000 and 40,000 rows for all of them. Their mean,
    // 1,030,000, is what the four pass together. Each had read 1,000 rows.
    constexpr std::size_t small_target = std::size_t{256} << 10;
    std::vector<input_estimate> estimates;
    for (std::uint64_t const projected : {4'000'000, 40'000, 40'000, 40'000}) {
      estimates.push_back({{8'000, 1'000}, {8 * projected, projected}});
    }
    auto const shares = sirius::op::share_sort_input(estimates);
    CHECK(shares.unread_rows == 1'026'000);
    // Each takes the unread rows in proportion to its estimate.
    CHECK(shares.mean == input_size{2'060'000, 257'500});
    // Eight ranges of 256 KiB, which a worker with a low estimate keeps. The largest estimate
    // alone asked for 31.
    CHECK(sirius::op::size_own_sort_ranges(estimates, estimates[1], 1, small_target, 4'096, 4) ==
          8);
    // The first worker's own estimate is 2,970,000 rows above what the four come to. Those may
    // be its own as well: a worker that holds more rows looks the same as one whose filter
    // passes more. It is sized for them all, 122 ranges, where its true rows need 31.
    auto const all = sirius::op::own_sort_input(estimates[0], shares);
    CHECK(all == input_size{8 * 3'967'117, 3'967'117});
    CHECK(sirius::op::size_own_sort_ranges(estimates, estimates[0], 1, small_target, 4'096, 4) ==
          122);
    auto const few = sirius::op::own_sort_input(estimates[1], shares);
    CHECK(few == input_size{8 * 10'962, 10'962});
  }
  SECTION("a sender that holds most of the rows among senders that project few")
  {
    // One worker holds 3 billion rows and sends the planner's 3.09 billion for every worker,
    // which is right. Each of its three peers holds 30 million and, from the ratio it measured,
    // projects 120 million for every worker. Their mean is 862.5 million, of which the first
    // worker's share is 772 million: one range. The 2.2 billion rows its own estimate has
    // beyond that mean are counted as its own, which gives the three ranges its rows need if
    // the exchange sends them back to it. A peer keeps two: until it has read its input it is
    // sized for twice its quarter of the 3.09 billion rows that no worker has counted.
    constexpr std::size_t large_target = std::size_t{8} << 30;
    std::vector<input_estimate> estimates{
      {{8'000, 1'000}, {8 * 3'090'000'000ULL, 3'090'000'000ULL}}};
    estimates.insert(
      estimates.end(), 3, input_estimate{{8'000, 1'000}, {8 * 120'000'000ULL, 120'000'000ULL}});
    auto const shares = sirius::op::share_sort_input(estimates);
    CHECK(shares.mean.rows == 215'625'000);
    auto const most = sirius::op::own_sort_input(estimates[0], shares);
    CHECK(most.rows == 2'999'997'418ULL);
    CHECK(sirius::op::size_own_sort_ranges(estimates, estimates[0], 3, large_target, 4'096, 4) ==
          3);
    auto const few = sirius::op::own_sort_input(estimates[1], shares);
    CHECK(few.rows == 30'000'861);
    CHECK(sirius::op::size_own_sort_ranges(estimates, estimates[1], 1, large_target, 4'096, 4) ==
          2);
  }
  SECTION("senders that had read no row")
  {
    // Each is taken at the width of its own estimate.
    std::vector<input_estimate> const estimates(2, input_estimate{{}, {800, 100}});
    CHECK(sirius::op::share_sort_input(estimates).mean == input_size{400, 50});
  }
}

TEST_CASE("sort sizing gives the rows no worker has counted to the workers still reading",
          "[exchange][collectives]")
{
  using sirius::exchange::input_estimate;
  using sirius::exchange::input_size;
  // Worker 0 has read 1,024 of its rows and sends the planner's 3.6 billion for every worker.
  // The other three have read all of their 200 million rows each. The 3 billion rows that no
  // worker has counted can only be worker 0's.
  constexpr std::uint64_t width = sizeof(std::int64_t);
  std::vector<input_estimate> estimates{
    {{1'024 * width, 1'024}, {3'600'000'000ULL * width, 3'600'000'000ULL}}};
  estimates.insert(
    estimates.end(), 3, input_estimate{{200'000'000ULL * width, 200'000'000ULL}, {}});
  auto const shares = sirius::op::share_sort_input(estimates);
  CHECK(shares.mean == input_size{900'000'000ULL * width, 900'000'000ULL});
  CHECK(sirius::op::own_sort_input(estimates[0], shares) ==
        input_size{3'000'000'000ULL * width, 3'000'000'000ULL});
  CHECK(sirius::op::own_sort_input(estimates[1], shares) ==
        input_size{200'000'000ULL * width, 200'000'000ULL});

  // Two workers still reading share those rows equally.
  estimates[1]   = {{2'048 * width, 2'048}, {3'600'000'000ULL * width, 3'600'000'000ULL}};
  auto const two = sirius::op::share_sort_input(estimates);
  // 3.6 billion less the 400,003,072 rows counted, half to each.
  CHECK(two.unread_rows == 3'199'996'928ULL);
  CHECK(sirius::op::own_sort_input(estimates[0], two).rows == 1'599'999'488ULL);
  CHECK(sirius::op::own_sort_input(estimates[1], two).rows == 1'600'000'512ULL);

  // For the row limit a worker still reading is sized for twice its equal share of the plan's
  // rows that no worker has read, rounded up, and for no more than all of them. Only the
  // workers still reading share them: one or two are each sized for them all.
  using sirius::op::uncounted_rows_share;
  CHECK(shares.reading == 1);
  CHECK(two.reading == 2);
  CHECK(uncounted_rows_share(10, 1) == 10);
  CHECK(uncounted_rows_share(10, 2) == 10);
  CHECK(uncounted_rows_share(10, 3) == 8);
  CHECK(uncounted_rows_share(10, 4) == 6);
  CHECK(uncounted_rows_share(0, 4) == 0);
  constexpr auto most = std::numeric_limits<std::uint64_t>::max();
  CHECK(uncounted_rows_share(most, 2) == most);
  CHECK(uncounted_rows_share(most, 4) == std::uint64_t{1} << 63);
  // Three billion rows, and 3.2 billion: three ranges each.
  CHECK(sirius::op::size_own_sort_ranges(estimates, estimates[0], 1, 0, 4'096, 4) == 3);
  // With four still reading each is sized for half of the 3.6 billion: two ranges.
  estimates.assign(4, {{1'024 * width, 1'024}, {3'600'000'000ULL * width, 3'600'000'000ULL}});
  CHECK(sirius::op::share_sort_input(estimates).reading == 4);
  CHECK(sirius::op::size_own_sort_ranges(estimates, estimates[0], 1, 0, 4'096, 4) == 2);
}

TEST_CASE("sort sizing holds a worker's ranges to its part of the sample and keeps its rows",
          "[exchange][collectives]")
{
  using sirius::exchange::input_estimate;
  using sirius::op::size_own_sort_ranges;
  // Two workers have each read 256 rows of 64 KiB, with a one-byte sort key, when the planner
  // expects 16,777,216 rows: 512 GiB for each worker, which is 524,288 ranges of 1 MiB. A
  // worker's part of the global sample is 256 rows, and it keeps a range for each.
  {
    constexpr std::uint64_t planned = std::uint64_t{1} << 24;
    constexpr std::uint64_t width   = 64 * KiB;
    std::vector<input_estimate> const estimates(
      2, input_estimate{{256 * width, 256}, {planned * width, planned}});
    CHECK(sirius::op::own_sort_input(estimates[0], sirius::op::share_sort_input(estimates)).bytes ==
          524'288 * MiB);
    CHECK(size_own_sort_ranges(estimates, estimates[0], 1, MiB, 512, 2) == 256);
  }
  // A part of one row can still be cut once. Two workers have each read one row, a 1 MiB key,
  // when the planner expects 4,194,304 rows.
  {
    constexpr std::uint64_t planned = 4'194'304;
    std::vector<input_estimate> const estimates(2,
                                                input_estimate{{MiB, 1}, {planned * MiB, planned}});
    CHECK(size_own_sort_ranges(estimates, estimates[0], 1, 64 * MiB, 2, 2) == 2);
  }
  // A worker that had read all of its input is held to its part of the sample as well. One of
  // two workers measured 64 GiB of 1 MiB keys: 16,384 ranges of 4 MiB. Its summary is 128 of
  // the keys. Each worker's part of that is 64 rows, which give 64 ranges.
  {
    constexpr std::uint64_t rows = 65'536;
    std::vector<input_estimate> const estimates{{}, {{rows * MiB, rows}, {}}};
    CHECK(size_own_sort_ranges(estimates, estimates[1], 16'384, 4 * MiB, 128, 2) == 64);
    CHECK(size_own_sort_ranges(estimates, estimates[0], 1, 4 * MiB, 128, 2) == 64);
  }
  // The ranges the rows alone need are kept whatever the sample holds. Four workers, one sampled
  // key each, and 9.6 billion planned rows with no byte target. An equal share is 2.4 billion
  // rows, three ranges. Until a worker has read its input it is sized for twice its share of
  // the rows that no worker has counted, 4.8 billion, which need five.
  {
    constexpr std::uint64_t planned = 9'600'000'000ULL;
    std::vector<input_estimate> const estimates(4,
                                                input_estimate{{MiB, 1}, {planned * MiB, planned}});
    CHECK(size_own_sort_ranges(estimates, estimates[0], 1, 0, 4, 4) == 5);
  }
  // A worker's own rows count in full, whatever its own sizing chose. One of 16 workers projects
  // 12 billion rows from its own run and chose four ranges, one for each of its four sampled
  // rows. If the exchange sends its rows back to it, four ranges hold 3 billion rows each, above
  // cuDF's row limit. Twelve hold them.
  {
    constexpr std::uint64_t rows = 12'000'000'000ULL;
    std::vector<input_estimate> estimates(16, input_estimate{{32, 4}, {}});
    estimates[0] = {{rows * 8, rows}, {}};
    CHECK(size_own_sort_ranges(estimates, estimates[0], 4, 0, 64, 16) == 12);
    CHECK(size_own_sort_ranges(estimates, estimates[1], 1, 0, 64, 16) == 1);
  }
  // A worker still reading is sized from the most rows any estimate gives, less those the workers
  // counted. One of four workers sends the plan's 10 billion rows, and each of its peers projects
  // 2 billion from the ratio it measured. Their mean is 4 billion: 1 billion for each worker,
  // one range. A peer is sized for twice its quarter of the 10 billion, which needs five.
  {
    std::vector<input_estimate> estimates{
      {{8'000, 1'000}, {8 * 10'000'000'000ULL, 10'000'000'000ULL}}};
    estimates.insert(
      estimates.end(), 3, input_estimate{{8'000, 1'000}, {8 * 2'000'000'000ULL, 2'000'000'000ULL}});
    CHECK(sirius::op::share_sort_input(estimates).mean.rows == 1'000'000'000);
    CHECK(size_own_sort_ranges(estimates, estimates[1], 1, 0, 4'096, 4) == 5);
  }
  // A worker knows the plan's rows itself, also when every worker projects fewer: twice its
  // quarter of 2 billion rows fits one range, and of the plan's 10 billion needs five. Once all
  // of them have read their input to the end, what they measured stands and the plan no longer
  // counts.
  {
    constexpr std::uint64_t plan = 10'000'000'000ULL;
    std::vector<input_estimate> const projected(
      4, input_estimate{{8'000, 1'000}, {8 * 2'000'000'000ULL, 2'000'000'000ULL}});
    CHECK(size_own_sort_ranges(projected, projected[0], 1, 0, 4'096, 4) == 1);
    CHECK(size_own_sort_ranges(projected, projected[0], 1, 0, 4'096, 4, plan) == 5);
    std::vector<input_estimate> const measured(4, input_estimate{{8'000, 1'000}, {}});
    CHECK(size_own_sort_ranges(measured, measured[0], 1, 0, 4'096, 4, plan) == 1);
  }
  // The plan's rows do not take away what a worker's own estimate adds to its own input. One of
  // eight workers sends the plan's 4 billion rows, which is right, and holds 2.25 billion of
  // them. Each peer holds 250 million and projects 2 billion for all workers. The estimates
  // come to 2.25 billion together, of which the first worker's part is 500 million, and its own
  // estimate has 1.75 billion beyond them: 2.25 billion rows, at whose width its bytes are sized.
  // In proportion to the estimates, the plan's rows would leave it 889 million.
  {
    constexpr std::uint64_t plan = 4'000'000'000ULL;
    constexpr std::uint64_t peer = 2'000'000'000ULL;
    std::vector<input_estimate> estimates{{{}, {8 * plan, plan}}};
    estimates.insert(estimates.end(), 7, input_estimate{{}, {8 * peer, peer}});
    auto const shares = sirius::op::share_sort_input(estimates, plan);
    CHECK(shares.mean.rows == 500'000'000);
    CHECK(sirius::op::own_sort_input(estimates[0], shares).rows == 2'250'000'000ULL);
    // For the row limit the first worker keeps the three ranges those 2.25 billion rows need. A
    // peer is sized for twice its eighth of the plan's 4 billion rows: one range, which holds
    // them up to cuDF's row limit.
    CHECK(size_own_sort_ranges(estimates, estimates[0], 1, 0, 8'192, 8, plan) == 3);
    CHECK(size_own_sort_ranges(estimates, estimates[1], 1, 0, 8'192, 8, plan) == 1);
  }
  // Rows that only an estimate promises add no more than max_estimated_sort_ranges ranges to
  // those the workers counted, here the one range of the rows read. DuckDB can estimate the
  // largest uint64_t for a join. Two workers each project 4,096 rows under such a plan, with a
  // part of 1,024 or of 256 sample rows.
  {
    constexpr auto plan = std::numeric_limits<std::uint64_t>::max();
    std::vector<input_estimate> const estimates(
      2, input_estimate{{8 * 1'024, 1'024}, {8 * 4'096, 4'096}});
    CHECK(sirius::op::max_estimated_sort_ranges == 1'024);
    // The same rule for a worker's count and for the weights of its merge cuts.
    CHECK(sirius::op::estimated_sort_range_limit(std::size_t{17}) == 17 + 1'024);
    CHECK(sirius::op::estimated_sort_range_limit(17.5L) == 17.5L + 1'024);
    constexpr auto most = std::numeric_limits<std::size_t>::max();
    CHECK(sirius::op::estimated_sort_range_limit(most) == most);
    CHECK(size_own_sort_ranges(estimates, estimates[0], 1, 0, 2'048, 2, plan) == 1 + 1'024);
    CHECK(size_own_sort_ranges(estimates, estimates[0], 1, 64 * MiB, 512, 2, plan) == 1 + 1'024);
    // Without that plan the 4,096 rows need one range.
    CHECK(size_own_sort_ranges(estimates, estimates[0], 1, 0, 2'048, 2) == 1);
  }
  // A sample with more rows than that does not lift it. Under a plan of 2^43 rows an equal share
  // needs 4,097 ranges for the row limit, and a worker's part of the sample is 4,128 rows. With
  // no byte target, and with one of 64 GiB that asks for 512 ranges, the worker keeps the one
  // range of the rows read and 1,024 more.
  {
    constexpr std::uint64_t plan = std::uint64_t{1} << 43;
    std::vector<input_estimate> const estimates(
      2, input_estimate{{8 * 1'024, 1'024}, {8 * 4'096, 4'096}});
    CHECK(size_own_sort_ranges(estimates, estimates[0], 1, 0, 8'256, 2, plan) == 1 + 1'024);
    CHECK(size_own_sort_ranges(estimates, estimates[0], 1, std::size_t{1} << 36, 8'256, 2, plan) ==
          1 + 1'024);
    // Rows the workers measured are not held to it. Two workers measured 2^41 rows each, which
    // need 2,049 ranges.
    constexpr std::uint64_t rows = std::uint64_t{1} << 41;
    std::vector<input_estimate> const measured(2, input_estimate{{8 * rows, rows}, {}});
    CHECK(size_own_sort_ranges(measured, measured[0], 2'049, 0, 8'256, 2) == 2'049);
    // Nor are the bytes they measured, which the sample alone bounds: 4,096 ranges of 4 GiB.
    CHECK(size_own_sort_ranges(measured, measured[0], 2'049, std::size_t{1} << 32, 16'384, 2) ==
          4'096);
  }
  // The plan's rows size the bytes as well. Eight workers hold the same key in 1 KiB rows. One
  // sends the plan's 2^27 rows, which is right, and seven project 2^24 from the ratio they
  // measured. The mean of the estimates gives each worker 3.75 GiB, one range of 4 GiB. The
  // exchange sends each 16 GiB, which is four.
  {
    constexpr std::uint64_t plan  = std::uint64_t{1} << 27;
    constexpr std::size_t target  = 4 * KiB * MiB;
    constexpr std::uint64_t peer  = std::uint64_t{1} << 24;
    constexpr std::uint64_t read  = 1'024;
    constexpr std::uint64_t width = KiB;
    std::vector<input_estimate> estimates{{{read * width, read}, {plan * width, plan}}};
    estimates.insert(
      estimates.end(), 7, input_estimate{{read * width, read}, {peer * width, peer}});
    CHECK(sirius::op::share_sort_input(estimates).mean ==
          sirius::exchange::input_size{15 * KiB * MiB / 4, 3'932'160});
    CHECK(sirius::op::share_sort_input(estimates, plan).mean ==
          sirius::exchange::input_size{16 * KiB * MiB, peer});
    CHECK(size_own_sort_ranges(estimates, estimates[1], 1, target, 8'192, 8, plan) == 4);
  }
  // A peer's planner estimate sets the rows a worker may receive. One of two workers has read
  // all of its input, a single key, and the other expects 137 billion rows from the planner. An
  // equal share of them needs 65 ranges on the first, and the second's own share 129.
  {
    constexpr std::uint64_t planned = std::uint64_t{1} << 37;
    std::vector<input_estimate> const estimates{{{256 * MiB, 1}, {}},
                                                {{8, 1}, {8 * planned, planned}}};
    CHECK(size_own_sort_ranges(estimates, estimates[0], 1, 64 * MiB, 2, 2) == 65);
    CHECK(size_own_sort_ranges(estimates, estimates[1], 1, 0, 2, 2) == 129);
  }
}

TEST_CASE("five workers that share a query-wide planner estimate of ten ranges keep two each",
          "[exchange][collectives]")
{
  // The regression of #2792. The plan estimates 1,000 rows over every worker. Each worker has
  // read one batch of 100 rows when it sizes its ranges, its input has not ended, and a range
  // holds one batch. One process alone keeps ten ranges. Five workers that each kept ten would
  // cut their share of the rows into ranges a fifth of the size asked for.
  worker_t const world          = 5;
  constexpr int rows            = 100;
  constexpr std::size_t planned = 1'000;
  workers c(world);

  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> inputs(world);
  for (worker_t r = 0; r < world; ++r) {
    // Worker r reads keys r, r + 5, ...: together the workers hold 0 to 499 once each, so every
    // worker receives 100 rows.
    inputs[r].push_back(keys_batch(r, world, rows));
  }
  std::size_t batch_bytes = 0;
  {
    auto const read_only = inputs[0].front()->to_read_only();
    batch_bytes          = read_only.get_data()->get_size_in_bytes();
  }
  REQUIRE(batch_bytes > 0);

  std::vector<cucascade::shared_data_repository> repos(world);
  std::vector<std::unique_ptr<sirius_physical_sort_sample>> samples;
  for (worker_t r = 0; r < world; ++r) {
    duckdb::vector<duckdb::BoundOrderByNode> orders;
    orders.emplace_back(duckdb::OrderType::ASCENDING,
                        duckdb::OrderByNullType::NULLS_FIRST,
                        duckdb::make_uniq<duckdb::BoundReferenceExpression>(
                          duckdb::LogicalType::BIGINT, duckdb::idx_t{0}));
    samples.push_back(
      std::make_unique<sirius_physical_sort_sample>(key_types(),
                                                    std::move(orders),
                                                    planned,
                                                    sirius::op::split_equal_keys::yes,
                                                    /*sort_sample_bytes=*/batch_bytes,
                                                    /*max_partition_bytes=*/batch_bytes));
    samples[r]->set_cross_worker_boundaries(
      std::make_shared<sirius::op::sample_all_gather_boundaries>(
        c.all[r].service,
        50,
        *env().gpu,
        std::vector<cudf::order>{cudf::order::ASCENDING},
        std::vector<cudf::null_order>{cudf::null_order::BEFORE},
        [](auto, auto) {}));
    // The input has not ended, so the batch read so far is scaled to the plan's rows.
    sirius::test::sort_range::keep_key_rows(*samples[r], inputs[r], utils::default_stream());
    repos[r].add_data_batch(inputs[r].front());
    samples[r]->add_port("input",
                         std::make_unique<sirius::op::sirius_physical_operator::port>(
                           sirius::op::MemoryBarrierType::PIPELINE,
                           &repos[r],
                           std::make_shared<sirius::test::sort_range::mock_pipeline>(false),
                           nullptr));
  }
  on_every_worker(world, [&](worker_t r) { make_boundaries(*samples[r]); });

  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    auto const stats = samples[r]->get_range_sample_stats();
    // Each worker's own sizing is the plan's: ten ranges of one batch.
    CHECK(stats.est_source == "planner");
    CHECK(stats.estimated_total_bytes == 10 * batch_bytes);
    CHECK(stats.target_range_bytes == batch_bytes);
    // It keeps two: its fifth of the plan's rows.
    REQUIRE(samples[r]->get_num_partitions() == 2);
    // Its range of the 500 sample rows is 100 r to 100 r + 99, cut in the middle.
    CHECK(keys_of(samples[r]->get_partition_boundaries()) ==
          std::vector<std::int64_t>{100 * std::int64_t{r} + 50});
  }
}

TEST_CASE("an empty sort sender partitions its received half of a boundary key",
          "[exchange][collectives]")
{
  workers c(2);
  exchange_spec spec;
  spec.routing         = exchange_spec::mode::range;
  spec.key_columns     = {0};
  spec.column_order    = {cudf::order::ASCENDING};
  spec.null_precedence = {cudf::null_order::BEFORE};

  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_source>> sources;
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_sink>> sinks;
  std::vector<cucascade::shared_data_repository> repos(2);
  std::vector<std::unique_ptr<sirius_physical_sort_sample>> samples;
  for (worker_t r = 0; r < 2; ++r) {
    sources.push_back(std::make_unique<sirius::op::sirius_physical_exchange_source>(
      key_types(), 0, c.all[r].service, 47, std::set<worker_t>{0, 1}, false));
    sinks.push_back(std::make_unique<sirius::op::sirius_physical_exchange_sink>(
      key_types(), 0, c.all[r].service, 47, spec));
    samples.push_back(make_local_sample(sirius::op::split_equal_keys::yes));
    sirius::planner::install_sort_boundaries(
      *samples[r], *sinks[r], c.all[r].service, 48, *env().gpu);
  }

  // Each unit is one 64 KiB merge range. Worker 1 reads all 16 units. The cut is
  // halfway through key 2, so worker 0 receives six units of key 1 and two of key 2.
  constexpr int unit = 8192;
  std::vector<std::int64_t> keys(6 * unit, 1);
  keys.insert(keys.end(), 4 * unit, 2);
  keys.insert(keys.end(), 6 * unit, 3);
  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> inputs(2);
  inputs[1].push_back(batch_of(keys));
  on_every_worker(2, [&](worker_t r) {
    hand_over(*samples[r], repos[r], inputs[r]);
    make_boundaries(*samples[r]);
    pipelineable_operator_data data{inputs[r]};
    auto routed = sinks[r]->execute(data, utils::default_stream());
    sinks[r]->sink(*routed, utils::default_stream());
    sinks[r]->finalize_operator();
  });
  for (worker_t r = 0; r < 2; ++r) {
    CAPTURE(r);
    auto const ranges          = partition_received(*samples[r], *sources[r], r);
    auto const expected_ranges = r == 0 ? 8 : 16;
    REQUIRE(ranges.size() == expected_ranges);
    for (auto const& range : ranges) {
      CHECK(range.rows == 8 * unit / expected_ranges);
    }
  }
}

TEST_CASE("a worker that keeps a disjoint key range retains its local merge partition count",
          "[exchange][collectives]")
{
  worker_t const world = 4;
  workers c(world);
  constexpr std::size_t target = std::size_t{8} << 30;
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      49,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](auto, auto) {}));
    // All four summaries are full, so each occupies a quarter of the sorted sample.
    auto const keys        = keys_table(r * 1024, 1, 1024);
    std::size_t const rows = r == 0 ? 3'000'000'000ULL : 200'000'000ULL;
    auto const bytes       = rows * sizeof(std::int64_t);
    auto const local       = sirius::op::choose_sort_range_count(bytes, rows, target, rows);
    hooks[r]->share({keys->view(), 8192, 8192, local, {}, true, {{bytes, rows}}, target},
                    utils::default_stream());
  }
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    wait_until([&] { return hooks[r]->ready(); });
    if (r == 0) {
      // Reserve for the merged sample, the exchange cuts, and this worker's own cuts.
      CHECK(hooks[r]->make_peak_bytes() >= 3 * world * 1024 * sizeof(std::int64_t));
    }
    auto const made = hooks[r]->make(utils::default_stream());
    if (r == 0) {
      // The mean of 900 million rows needs one range. Worker 0 keeps all three billion.
      REQUIRE(made.num_partitions == 3);
      REQUIRE(made.table != nullptr);
      CHECK(keys_of(*made.table) == std::vector<std::int64_t>{341, 682});
    } else {
      CHECK(made.num_partitions == 1);
    }
  }
}

TEST_CASE("a worker still reading its input keeps the ranges its own rows need",
          "[exchange][collectives]")
{
  // As the test above, but worker 0 has not read all of its 3 billion rows when it sizes its
  // ranges. It sends the 1,024 rows it has read and the planner's 3.6 billion for every worker.
  // The other three have each read all of their 200 million rows. An equal share of the
  // planner's rows, 900 million, needs one range. The 3 billion rows no worker has counted are
  // worker 0's, and the exchange sends them all back to it: above cuDF's row limit for one range.
  worker_t const world = 4;
  workers c(world);
  constexpr std::size_t target     = std::size_t{8} << 30;
  constexpr std::uint64_t planned  = 3'600'000'000ULL;
  constexpr std::uint64_t finished = 200'000'000ULL;
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      51,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](auto, auto) {}));
    // All four summaries are full, so each occupies a quarter of the sorted sample.
    auto const keys = keys_table(r * 1024, 1, 1024);
    if (r == 0) {
      // What SORT_SAMPLE chooses from the planner's rows, which are every worker's: four ranges.
      auto const bytes = planned * sizeof(std::int64_t);
      auto const local = sirius::op::choose_sort_range_count(bytes, planned, target, 1024);
      REQUIRE(local == 4);
      hooks[r]->share({keys->view(),
                       8192,
                       8192,
                       local,
                       {},
                       true,
                       {{1024 * sizeof(std::int64_t), 1024}, {bytes, planned}},
                       target},
                      utils::default_stream());
    } else {
      auto const bytes = finished * sizeof(std::int64_t);
      auto const local = sirius::op::choose_sort_range_count(bytes, finished, target, finished);
      hooks[r]->share({keys->view(), 8192, 8192, local, {}, true, {{bytes, finished}}, target},
                      utils::default_stream());
    }
  }
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    wait_until([&] { return hooks[r]->ready(); });
    auto const made = hooks[r]->make(utils::default_stream());
    if (r == 0) {
      // Three ranges of a billion rows each.
      REQUIRE(made.num_partitions == 3);
      REQUIRE(made.table != nullptr);
      CHECK(keys_of(*made.table) == std::vector<std::int64_t>{341, 682});
    } else {
      CHECK(made.num_partitions == 1);
    }
  }
}

TEST_CASE("sort receivers size their merge ranges for the senders of their keys",
          "[exchange][collectives]")
{
  // Four disjoint, equally sampled key ranges. One receiver gets all three billion
  // rows. The other ranges each have 200 million. Only worker 0 reports the cluster plan.
  bool const swap_senders  = GENERATE(false, true);
  bool const project_peers = GENERATE(false, true);
  worker_t const receiver  = GENERATE(0, 1, 3);
  CAPTURE(swap_senders, project_peers, receiver);
  constexpr worker_t world      = 4;
  constexpr std::uint64_t plan  = 3'600'000'000;
  constexpr std::uint64_t heavy = 3'000'000'000;
  constexpr std::uint64_t small = 200'000'000;
  constexpr int sampled         = 1024;
  constexpr auto width          = sizeof(std::int64_t);
  workers c(world);
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  std::vector<std::int64_t> exchange_cuts;
  for (worker_t r = 0; r < world; ++r) {
    auto const range = ((swap_senders && r < 2 ? 1 - r : r) + receiver) % world;
    auto const keys  = keys_table(range * sampled, 1, sampled);
    auto const rows  = range == receiver ? heavy : small;
    sirius::exchange::input_estimate input{{rows * width, rows}};
    if (r == 0) {
      input = {{sampled * width, sampled}, {plan * width, plan}};
    } else if (project_peers) {
      // Early batches project 1.2 billion local rows for each of the three peers.
      input = {{1'200'000'000 * width, 1'200'000'000}, {}, sampled};
    }
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      59,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [&](auto cuts, auto) { exchange_cuts = keys_of(*cuts); }));
    hooks[r]->share({keys->view(), sampled * width, sampled * width, 1, {}, true, input, 0, plan},
                    utils::default_stream());
  }
  wait_until([&] { return hooks[receiver]->ready(); });
  auto const made = hooks[receiver]->make(utils::default_stream());
  // The measured peer counts locate 3 billion rows, or leave them to the one worker still
  // reading. With only early observations all four are still reading, and the sender of this
  // range is sized for twice its quarter of the 3.6 billion: two ranges, which hold the three
  // billion rows within the row limit.
  CHECK(made.num_partitions == (project_peers ? 2 : 3));
  REQUIRE(exchange_cuts == std::vector<std::int64_t>{sampled, 2 * sampled, 3 * sampled});
  // Each sampled key in the heavy range represents an equal interval of the three billion actual
  // rows. Count rows between the produced cuts, including the final merge partition.
  std::vector<std::int64_t> cuts;
  if (made.table) { cuts = keys_of(*made.table); }
  auto const first_key = receiver * sampled;
  cuts.push_back(first_key + sampled);
  std::uint64_t previous = 0;
  for (auto cut : cuts) {
    REQUIRE(cut >= first_key);
    REQUIRE(cut <= first_key + sampled);
    auto const end = heavy * (cut - first_key) / sampled;
    CHECK(end - previous <= std::numeric_limits<cudf::size_type>::max());
    previous = end;
  }
}

TEST_CASE("receiver merge cuts follow the rows and bytes represented by sender keys",
          "[exchange][collectives]")
{
  enum class budget { rows, bytes, both };
  auto const limit               = GENERATE(budget::rows, budget::bytes, budget::both);
  bool const duplicate_heavy_key = GENERATE(false, true);
  CAPTURE(limit, duplicate_heavy_key);
  constexpr worker_t world    = 4;
  constexpr int sampled       = 1024;
  constexpr std::uint64_t GiB = std::uint64_t{1} << 30;
  workers c(world);
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  // Receiver 0 gets the low keys from peers. Each heavy sampled key stands for ten
  // million rows in the row-limit case, or 900,000 eight-byte rows in the byte case.
  auto const heavy_keys = limit == budget::bytes ? sampled : 256;
  auto const heavy_rows = limit == budget::bytes ? 900'000ULL : 10'000'000ULL;
  auto const light_rows = limit == budget::bytes ? 1ULL : 100'000ULL;
  // With both limits, the dense low keys drive the row count and the wide high keys drive bytes.
  constexpr auto heavy_width = 8;
  auto const light_width     = limit == budget::both ? 512 : 8;
  auto const target = limit == budget::both ? 16 * GiB : (limit == budget::bytes ? GiB : 0);
  for (worker_t r = 0; r < world; ++r) {
    std::vector<std::int64_t> keys;
    for (int i = 0; i < sampled; ++i) {
      if (r == 1 && i < heavy_keys) {
        keys.push_back(duplicate_heavy_key ? 0 : i);
      } else if (r == 2 && i < sampled - heavy_keys) {
        keys.push_back(heavy_keys + i);
      } else {
        keys.push_back(sampled * (1 + r) + i);
      }
    }
    auto table      = batch_of(keys);
    auto view       = table->to_read_only();
    auto const rows = sampled * (r == 1 ? heavy_rows : light_rows);
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      61,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](auto, auto) {}));
    hooks[r]->share({sirius::get_cudf_table_view(view),
                     8192,
                     8192,
                     1,
                     {},
                     true,
                     {{(r == 1 ? heavy_width : light_width) * rows, rows}},
                     target},
                    utils::default_stream());
  }
  wait_until([&] { return hooks[0]->ready(); });
  auto const made = hooks[0]->make(utils::default_stream());
  CHECK(made.num_partitions == (limit == budget::rows ? 3 : (limit == budget::bytes ? 7 : 5)));
  REQUIRE(made.table);
  auto const keys = keys_of(*made.table);
  std::vector<std::uint64_t> ends;
  for (std::size_t i = 0; i < made.equal_key_fractions.size(); ++i) {
    auto const key = keys[made.rows.empty() ? i : made.rows[i]];
    REQUIRE(key >= 0);
    REQUIRE(key < sampled);
    auto const below = std::min<std::int64_t>(key, heavy_keys) * heavy_rows +
                       std::max<std::int64_t>(0, key - heavy_keys) * light_rows;
    auto const equal =
      key < heavy_keys ? heavy_rows * (duplicate_heavy_key ? heavy_keys : 1) : light_rows;
    ends.push_back(below + std::llround(made.equal_key_fractions[i] * equal));
  }
  ends.push_back(heavy_keys * heavy_rows + (sampled - heavy_keys) * light_rows);
  std::uint64_t start = 0;
  for (auto end : ends) {
    auto const rows = end - start;
    CHECK(rows > 0);
    CHECK(rows <= std::numeric_limits<cudf::size_type>::max());
    auto const dense = std::min(end, static_cast<std::uint64_t>(heavy_keys * heavy_rows)) -
                       std::min(start, static_cast<std::uint64_t>(heavy_keys * heavy_rows));
    if (target) { CHECK(dense * heavy_width + (rows - dense) * light_width <= target); }
    if (limit == budget::rows || (limit == budget::bytes && duplicate_heavy_key)) {
      CHECK(rows >= ends.back() / made.num_partitions);
      CHECK(rows <= (ends.back() + made.num_partitions - 1) / made.num_partitions);
    }
    start = end;
  }
}

TEST_CASE("receiver merge cuts pool a shared key clipped by an exchange boundary",
          "[exchange][collectives]")
{
  constexpr worker_t world = 3;
  constexpr int sampled    = 1024;
  workers c(world);
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  std::vector<double> exchange_fractions;
  for (worker_t r = 0; r < world; ++r) {
    // Worker 0 sends 1024 copies of key 0 representing 12 million rows apiece.
    // Worker 1 sends 256 more, then 768 distinct keys, all at 100,000 rows apiece.
    std::vector<std::int64_t> keys(sampled, 0);
    if (r == 1) { std::iota(keys.begin() + 256, keys.end(), 1); }
    if (r == 2) { std::iota(keys.begin(), keys.end(), sampled); }
    auto table      = batch_of(keys);
    auto view       = table->to_read_only();
    auto const rows = sampled * (r == 0 ? 12'000'000ULL : 100'000ULL);
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      62,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [&](auto, auto fractions) { exchange_fractions = std::move(fractions); }));
    hooks[r]->share(
      {sirius::get_cudf_table_view(view), 8192, 8192, 1, {}, true, {{8 * rows, rows}}, 0},
      utils::default_stream());
  }
  wait_until([&] { return hooks[1]->ready(); });
  auto const made = hooks[1]->make(utils::default_stream());
  REQUIRE(exchange_fractions.size() == world - 1);
  REQUIRE(exchange_fractions.front() == 0.8);
  constexpr auto equal_rows = (1024 * 12'000'000ULL + 256 * 100'000ULL) / 5;
  constexpr auto total      = equal_rows + 768 * 100'000ULL;
  REQUIRE(made.table);
  auto const keys     = keys_of(*made.table);
  std::uint64_t start = 0;
  for (std::size_t i = 0; i < made.num_partitions; ++i) {
    std::uint64_t end = total;
    if (i < made.num_partitions - 1) {
      auto const key      = keys[made.rows.empty() ? i : made.rows[i]];
      auto const fraction = made.equal_key_fractions[i];
      end                 = key == 0 ? std::llround(equal_rows * fraction)
                                     : equal_rows + std::llround((key - 1 + fraction) * 100'000);
    }
    CHECK(end - start >= total / made.num_partitions);
    CHECK(end - start <= (total + made.num_partitions - 1) / made.num_partitions);
    CHECK(end - start <= std::numeric_limits<cudf::size_type>::max());
    start = end;
  }
}

TEST_CASE("receiver merge cuts preserve measured and plan-adjusted sender bytes",
          "[exchange][collectives]")
{
  constexpr worker_t world             = 4;
  constexpr int sampled                = 1024;
  constexpr std::uint64_t narrow_width = 8;
  workers c(world);
  std::vector<sirius::exchange::input_estimate> inputs(world);
  std::uint64_t plan = 0, target = 0, wide_width = 0, wide_rows = 0, narrow_rows = 0;
  int wide_keys              = sampled / 2;
  bool wide_first            = true;
  std::size_t expected_parts = 0;
  SECTION("measured bytes retain their cuts when estimated rows reach the planner cap")
  {
    wide_first  = GENERATE(true, false);
    plan        = std::uint64_t{1} << 44;
    target      = 256 * MiB;
    wide_width  = 8 * KiB;
    wide_rows   = 1 << 20;
    narrow_rows = sampled;
    inputs.assign(world, {{narrow_width * narrow_rows, narrow_rows}, {}});
    inputs[1].local   = {wide_width * wide_rows, wide_rows};
    inputs[2].planner = {narrow_width * plan, plan};
    // Measured input alone needs 16 wide partitions plus the narrow sample.
    expected_parts = 17 + sirius::op::max_estimated_sort_ranges;
  }
  SECTION("low early scan projections share the plan at each sender's width")
  {
    wide_keys  = GENERATE_COPY(sampled / 2, sampled);
    plan       = 4'000'000;
    target     = 128 * MiB;
    wide_width = 4 * KiB;
    wide_rows = narrow_rows = plan / world;
    for (worker_t r = 0; r < world; ++r) {
      auto const width = r == 1 ? wide_width : narrow_width;
      inputs[r]        = {{width * sampled, sampled}, {width * 4'096, 4'096}};
    }
    expected_parts = wide_keys == sampled ? 31 : 16;
  }

  // Receiver 0 owns keys [0, 1024). Worker 1 supplies the wide keys, and worker 2
  // supplies any remaining keys in that interval; each source contributes a full summary.
  auto const wide_start   = wide_first ? 0 : sampled - wide_keys;
  auto const narrow_start = wide_first ? wide_keys : 0;
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    std::vector<std::int64_t> keys(sampled);
    std::iota(keys.begin(), keys.end(), sampled * (1 + r));
    if (r == 1) { std::iota(keys.begin(), keys.begin() + wide_keys, wide_start); }
    if (r == 2) { std::iota(keys.begin(), keys.begin() + sampled - wide_keys, narrow_start); }
    auto batch = batch_of(keys);
    auto view  = batch->to_read_only();
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      63,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](auto, auto) {}));
    hooks[r]->share(
      {sirius::get_cudf_table_view(view), 8192, 8192, 1, {}, true, inputs[r], target, plan},
      utils::default_stream());
  }
  wait_until([&] { return hooks[0]->ready(); });
  auto const made = hooks[0]->make(utils::default_stream());
  CHECK(made.num_partitions == expected_parts);
  auto const largest = largest_merge_size(made, sampled, [&](double rank) {
    auto const wide = std::clamp(rank - wide_start, 0.0, static_cast<double>(wide_keys));
    return std::llround(wide * wide_rows / sampled) * wide_width +
           std::llround((rank - wide) * narrow_rows / sampled) * narrow_width;
  });
  CHECK(largest <= target);
}

TEST_CASE("measured byte cuts leave room for predicted rows in either key range",
          "[exchange][collectives]")
{
  bool const wide_first = GENERATE(true, false);
  CAPTURE(wide_first);
  constexpr worker_t world     = 2;
  constexpr int sampled        = 1025;
  constexpr int wide_keys      = 512;
  constexpr auto target        = 8 * MiB;
  constexpr auto sampled_bytes = sampled * sizeof(std::int64_t);
  // Each sampled wide key represents 16 MiB. The 512 wide keys routed here consume
  // 1,024 byte-sized partitions. The other 513 keys represent just over 3 billion rows.
  constexpr std::uint64_t wide_rows_per_key   = 1024;
  constexpr std::uint64_t narrow_rows_per_key = 5'887'000;
  constexpr auto wide_width                   = 16 * KiB;
  constexpr auto plan                         = sampled * (wide_rows_per_key + narrow_rows_per_key);
  workers c(world);
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    bool const wide  = r == 1;
    auto const count = wide ? wide_keys : sampled - wide_keys;
    auto const first = wide == wide_first ? 0 : sampled - count;
    std::vector<std::int64_t> keys(sampled);
    std::iota(keys.begin(), keys.begin() + count, first);
    std::iota(keys.begin() + count, keys.end(), (1 + r) * sampled);
    auto batch = batch_of(keys);
    auto view  = batch->to_read_only();

    // The wide sender has finished. The narrow sender has read its sample, and its
    // cluster plan accurately predicts the rows still to come.
    auto const wide_rows = sampled * wide_rows_per_key;
    sirius::exchange::input_estimate input{{wide_rows * wide_width, wide_rows}};
    if (!wide) { input = {{sampled_bytes, sampled}, {sizeof(std::int64_t) * plan, plan}}; }
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      64,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](auto, auto) {}));
    hooks[r]->share({sirius::get_cudf_table_view(view),
                     sampled_bytes,
                     sampled_bytes,
                     sampled,
                     {},
                     true,
                     input,
                     target,
                     plan},
                    utils::default_stream());
  }
  wait_until([&] { return hooks[0]->ready(); });
  auto const made            = hooks[0]->make(utils::default_stream());
  auto const wide_from       = wide_first ? 0 : sampled - wide_keys;
  auto const wide_keys_below = [&](double rank) {
    return std::clamp(rank - wide_from, 0.0, static_cast<double>(wide_keys));
  };
  auto const largest_rows       = largest_merge_size(made, sampled, [&](double rank) {
    auto const wide = wide_keys_below(rank);
    return std::llround(wide * wide_rows_per_key) +
           std::llround((rank - wide) * narrow_rows_per_key);
  });
  auto const largest_wide_bytes = largest_merge_size(made, sampled, [&](double rank) {
    return std::llround(wide_keys_below(rank) * wide_rows_per_key) * wide_width;
  });
  CAPTURE(made.num_partitions);
  CHECK(largest_rows <= std::numeric_limits<cudf::size_type>::max());
  CHECK(largest_wide_bytes <= target);
}

TEST_CASE("a planner estimate far above the input does not multiply a worker's boundaries",
          "[exchange][collectives]")
{
  // Two workers have each read one row when the planner expects 4,194,304 rows: 16 MiB of keys
  // for each worker, which is 16,384 ranges of 1,024 bytes. Every boundary is one of the two
  // sampled keys. A worker's part of the global sample is one row, which it cuts once: two
  // ranges.
  worker_t const world = 2;
  workers c(world);
  constexpr std::size_t target    = 1'024;
  constexpr std::uint64_t planned = 4'194'304;
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      52,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](auto, auto) {}));
    auto const key = keys_table(r, 1, 1);
    hooks[r]->share({key->view(),
                     sizeof(std::int64_t),
                     sizeof(std::int64_t),
                     1,
                     {},
                     true,
                     {{sizeof(std::int64_t), 1}, {planned * sizeof(std::int64_t), planned}},
                     target},
                    utils::default_stream());
  }
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    wait_until([&] { return hooks[r]->ready(); });
    // The two summaries, their merge, the exchange's boundary and this worker's one key.
    CHECK(hooks[r]->make_peak_bytes() <= 16 * target);
    auto const made = hooks[r]->make(utils::default_stream());
    REQUIRE(made.num_partitions == 2);
    REQUIRE(made.table != nullptr);
    // The boundary's key is this worker's one sampled key, cut halfway through its rows.
    CHECK(keys_of(*made.table) == std::vector<std::int64_t>{std::int64_t{r}});
    CHECK(made.rows.empty());
    REQUIRE(made.equal_key_fractions.size() == 1);
    CHECK(std::abs(made.equal_key_fractions.front() - 0.5) < 1e-12);
  }
}

TEST_CASE("the ranges a worker chose from measured bytes do not multiply its boundaries",
          "[exchange][collectives]")
{
  // Worker 1 has read all of its input, and its own sizing asks for 16,384 ranges from its bytes
  // alone. Its summary is 128 keys, and worker 0 has no input. Each worker's part of the global
  // sample is 64 rows, so each keeps 64 ranges, with every boundary another row of the sample.
  worker_t const world = 2;
  workers c(world);
  constexpr std::size_t target = 64;
  constexpr int sampled        = 128;
  constexpr std::size_t asked  = 16'384;
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      53,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](auto, auto) {}));
  }
  auto const keys      = keys_table(0, 1, sampled);
  auto const key_bytes = sampled * sizeof(std::int64_t);
  hooks[0]->share({{}, 0, 1 << 20, 1, {}, true, {}, target}, utils::default_stream());
  hooks[1]->share(
    {keys->view(), 1 << 20, 1 << 20, asked, {}, true, {{asked * target, 65'536}}, target},
    utils::default_stream());
  wait_until([&] { return hooks[0]->ready() && hooks[1]->ready(); });
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    // 16,383 boundaries would take a row of the sample 261 times.
    CHECK(hooks[r]->make_peak_bytes() < 8 * key_bytes);
    auto const made = hooks[r]->make(utils::default_stream());
    REQUIRE(made.num_partitions == 64);
    REQUIRE(made.table != nullptr);
    // Worker 0's part is rows 0 to 63 and worker 1's rows 64 to 127: the 63 rows after the first.
    std::vector<std::int64_t> expected;
    for (std::int64_t key = std::int64_t{r} * 64 + 1; key < (std::int64_t{r} + 1) * 64; ++key) {
      expected.push_back(key);
    }
    CHECK(keys_of(*made.table) == expected);
    CHECK(made.rows.empty());
    CHECK(made.equal_key_fractions == std::vector<double>(63, 0.0));
  }
}

TEST_CASE("every worker still reading keeps the ranges twice its share of the plan's rows needs",
          "[exchange][collectives]")
{
  // The plan expects 10 billion rows over four workers, which hold the same keys: the exchange
  // sends each worker a quarter, 2.5 billion rows, which need three ranges for cuDF's row limit.
  // Three workers project 2 billion rows from the ratio they measured. The mean of the
  // estimates, 1 billion rows for each worker, would give them one range. No worker has read its
  // input to the end, so each is sized for twice its quarter of the plan's rows, which needs
  // five. A worker that sends the plan's rows itself has 6 billion of them beyond that mean,
  // which count as its own: 8.5 billion rows, eight ranges.
  bool const every_worker_projects = GENERATE(false, true);
  CAPTURE(every_worker_projects);
  worker_t const world = 4;
  workers c(world);
  constexpr std::uint64_t plan      = 10'000'000'000ULL;
  constexpr std::uint64_t projected = 2'000'000'000ULL;
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      55,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](auto, auto) {}));
    auto const keys = keys_table(0, 1, 1024);
    // Worker 0 sends the plan's rows, unless it projects as its peers do: every worker's own
    // plan still holds them.
    auto const rows = r == 0 && !every_worker_projects ? plan : projected;
    hooks[r]->share({keys->view(),
                     8192,
                     8192,
                     1,
                     {},
                     true,
                     {{1024 * sizeof(std::int64_t), 1024}, {rows * sizeof(std::int64_t), rows}},
                     0,
                     plan},
                    utils::default_stream());
  }
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    wait_until([&] { return hooks[r]->ready(); });
    auto const made = hooks[r]->make(utils::default_stream());
    // Half of the 10 billion rows less the 4,096 the workers have read, whatever a peer projects.
    std::size_t const parts = r == 0 && !every_worker_projects ? 8 : 5;
    REQUIRE(made.num_partitions == parts);
    REQUIRE(made.table != nullptr);
    CHECK(static_cast<std::size_t>(made.table->num_rows()) == parts - 1);
    CHECK(made.rows.empty());
  }
}

TEST_CASE("a plan estimate of the largest uint64_t asks for a bounded number of ranges",
          "[exchange][collectives]")
{
  // DuckDB can estimate the largest uint64_t for the rows of a join. Two workers have each read
  // 1,024 rows and project 4,096. Sized for an equal share of the plan's rows, each would keep
  // as many ranges as a cuDF column has rows, and allocate for their boundaries.
  worker_t const world = 2;
  workers c(world);
  constexpr auto plan = std::numeric_limits<std::uint64_t>::max();
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      56,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](auto, auto) {}));
    auto const keys = keys_table(r * 1024, 1, 1024);
    hooks[r]->share({keys->view(),
                     8192,
                     8192,
                     1,
                     {},
                     true,
                     {{1024 * sizeof(std::int64_t), 1024}, {4096 * sizeof(std::int64_t), 4096}},
                     0,
                     plan},
                    utils::default_stream());
  }
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    wait_until([&] { return hooks[r]->ready(); });
    // The two summaries, their merge, the exchange's boundary and this worker's boundaries: no
    // more than the sample a few times over.
    CHECK(hooks[r]->make_peak_bytes() < 8 * 2 * 1024 * sizeof(std::int64_t));
    auto const made = hooks[r]->make(utils::default_stream());
    // The measured sample fits one partition. Even UINT64_MAX adds at most 1,024 more.
    REQUIRE(made.num_partitions == 1 + sirius::op::max_estimated_sort_ranges);
    REQUIRE(made.table != nullptr);
    // Every boundary is a different row of the sample.
    CHECK(static_cast<std::size_t>(made.table->num_rows()) == made.num_partitions - 1);
    CHECK(made.rows.empty());
  }
}

TEST_CASE("a key shared by unfinished senders keeps its share of merge cuts",
          "[exchange][collectives]")
{
  // Eight identical input sizes. Worker 0 receives 1,024 sample rows, each representing
  // the same number of input rows. Give the first 512 positions one shared key (64 copies
  // per sender) or distinct keys. Both layouts should produce the same merge sizes.
  bool const shared        = GENERATE(false, true);
  std::uint64_t const plan = GENERATE(32'000'000'000ULL, 48'000'000'000ULL);
  CAPTURE(shared, plan);
  constexpr worker_t world     = 8;
  constexpr int sampled        = 1'024;
  std::uint64_t const per_key  = plan / world / sampled;
  constexpr std::size_t target = std::size_t{32} << 30;
  constexpr auto bytes         = sampled * sizeof(std::int64_t);
  constexpr int copies         = 64 * world;
  workers c(world);
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  std::vector<std::int64_t> exchange_cuts;
  for (worker_t r = 0; r < world; ++r) {
    std::vector<std::int64_t> keys(sampled);
    for (int i = 0; i < sampled; ++i) {
      auto const rank = static_cast<std::int64_t>(i) * world + r;
      keys[i]         = shared ? std::max<std::int64_t>(0, rank - copies + 1) : rank;
    }
    auto table = batch_of(keys);
    auto view  = table->to_read_only();
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      65,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [&](auto cuts, auto) { exchange_cuts = keys_of(*cuts); }));
    auto const local = sirius::op::choose_sort_range_count(8 * plan, plan, target, sampled);
    hooks[r]->share({sirius::get_cudf_table_view(view),
                     bytes,
                     bytes,
                     local,
                     {},
                     true,
                     {{bytes, sampled}, {8 * plan, plan}},
                     target,
                     plan},
                    utils::default_stream());
  }
  wait_until([&] { return hooks[0]->ready(); });
  auto const made = hooks[0]->make(utils::default_stream());
  int const past  = shared ? sampled - copies + 1 : sampled;
  REQUIRE(exchange_cuts.size() == world - 1);
  REQUIRE(exchange_cuts.front() == past);
  auto const largest = largest_merge_size(made, past, [&](double key) {
    double const rank = shared ? std::min(key, 1.0) * copies + std::max(0.0, key - 1) : key;
    return std::llround(rank * per_key);
  });
  CAPTURE(made.num_partitions, largest);
  // Twice the receiver's share of the unread rows needs 8 or 12 partitions. With equal
  // weights each holds 500 million rows. A cut on a singleton can snap back one sample row.
  CHECK(made.num_partitions == plan / world / 500'000'000);
  CHECK(largest <= 500'000'000 + per_key);
}

TEST_CASE("workers whose estimates differ keep the row limit under both key layouts",
          "[exchange][collectives]")
{
  // Eight workers, none of which has read its input to the end. Worker 0 sends the plan's 4
  // billion rows, which is right. Each of its peers projects 2 billion for all workers from the
  // ratio it measured. Every worker's own plan gives the 4 billion.
  //
  // With the same keys on every worker the exchange sends each an eighth, 500 million rows. With
  // keys of its own each worker gets its own rows back, and worker 0 may hold 2.25 billion of
  // them: above cuDF's row limit for one range. The estimates do not say which it is. Worker 0's
  // own estimate gives it those 2.25 billion rows, three ranges. A peer is sized for twice its
  // eighth of the 4 billion rows that no worker has counted: one range.
  bool const own_keys = GENERATE(false, true);
  CAPTURE(own_keys);
  worker_t const world = 8;
  workers c(world);
  constexpr std::uint64_t plan        = 4'000'000'000ULL;
  constexpr std::uint64_t projected   = 2'000'000'000ULL;
  constexpr int sampled               = 64;
  constexpr std::size_t sampled_bytes = sampled * sizeof(std::int64_t);
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      57,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](auto, auto) {}));
    auto const keys = keys_table(own_keys ? std::int64_t{r} * 1'000 : 0, 1, sampled);
    auto const rows = r == 0 ? plan : projected;
    hooks[r]->share({keys->view(),
                     sampled_bytes,
                     sampled_bytes,
                     1,
                     {},
                     true,
                     {{sampled_bytes, sampled}, {rows * sizeof(std::int64_t), rows}},
                     0,
                     plan},
                    utils::default_stream());
  }
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    wait_until([&] { return hooks[r]->ready(); });
    auto const made         = hooks[r]->make(utils::default_stream());
    std::size_t const parts = r == 0 ? 3 : 1;
    // Checked on every worker, also after one of them fails.
    CHECK(made.num_partitions == parts);
    if (made.num_partitions != parts || parts == 1) { continue; }
    REQUIRE(made.table != nullptr);
    // Its part of the sample is 64 rows, and every boundary is another of them.
    CHECK(made.table->num_rows() == 2);
    CHECK(made.rows.empty());
  }
}

TEST_CASE("a larger sample keeps the cap on partitions added by the planner",
          "[exchange][collectives]")
{
  // Two workers share 4,128 sampled keys each, so a worker's part of the global sample is 4,128
  // rows, and there is no byte target.
  //
  // Still reading under a plan of 2^43 rows, an equal share needs 4,097 ranges for the row
  // budget. The plan can add 1,024 ranges to the single range for the observed rows.
  // Workers that measured 2^41 rows each keep the 2,049 ranges those rows need.
  bool const measured = GENERATE(false, true);
  CAPTURE(measured);
  worker_t const world = 2;
  workers c(world);
  constexpr int sampled               = 4'128;
  constexpr std::size_t sampled_bytes = sampled * sizeof(std::int64_t);
  constexpr std::uint64_t plan        = std::uint64_t{1} << 43;
  constexpr std::uint64_t counted     = std::uint64_t{1} << 41;
  std::size_t const parts = measured ? 2'049 : 1 + sirius::op::max_estimated_sort_ranges;
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      58,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](auto, auto) {}));
    auto const keys = keys_table(std::int64_t{r} * sampled, 1, sampled);
    sirius::exchange::input_estimate input{{sampled_bytes, sampled},
                                           {plan * sizeof(std::int64_t), plan}};
    if (measured) { input = {{counted * sizeof(std::int64_t), counted}, {}}; }
    // What SORT_SAMPLE chooses from the rows alone, held to its sample.
    auto const local =
      sirius::op::choose_sort_range_count(0, measured ? counted : plan, 0, sampled);
    hooks[r]->share({keys->view(), sampled_bytes, sampled_bytes, local, {}, true, input, 0, plan},
                    utils::default_stream());
  }
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    wait_until([&] { return hooks[r]->ready(); });
    auto const made = hooks[r]->make(utils::default_stream());
    // Checked on every worker, also after one of them fails.
    CHECK(made.num_partitions == parts);
    if (made.num_partitions != parts) { continue; }
    REQUIRE(made.table != nullptr);
    // Every boundary is another row of the worker's part of the sample.
    CHECK(static_cast<std::size_t>(made.table->num_rows()) == parts - 1);
    CHECK(made.rows.empty());
  }
}

TEST_CASE("boundaries that share a sampled key hold it once", "[exchange][collectives]")
{
  // Worker 0 has read all of its input, one row. Worker 1 has read one row and expects 137
  // billion from the planner. An equal share of those needs 65 ranges on worker 0 and worker
  // 1's own share 129, for cuDF's row limit. Each worker's part of the sample is one row, which
  // is the key of all its boundaries: copied for each, a wide key would take many times the
  // sample.
  worker_t const world = 2;
  workers c(world);
  constexpr std::uint64_t planned = std::uint64_t{1} << 37;
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      54,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [](auto, auto) {}));
    auto const key = keys_table(r, 1, 1);
    sirius::exchange::input_estimate input{{sizeof(std::int64_t), 1}, {}};
    if (r == 1) { input.planner = {planned * sizeof(std::int64_t), planned}; }
    hooks[r]->share(
      {key->view(), sizeof(std::int64_t), sizeof(std::int64_t), 1, {}, true, input, 0},
      utils::default_stream());
  }
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    wait_until([&] { return hooks[r]->ready(); });
    // The two summaries, their merge, the exchange's boundary and this worker's one key.
    CHECK(hooks[r]->make_peak_bytes() < 1'024);
    auto const made         = hooks[r]->make(utils::default_stream());
    std::size_t const parts = r == 0 ? 65 : 129;
    REQUIRE(made.num_partitions == parts);
    REQUIRE(made.table != nullptr);
    CHECK(keys_of(*made.table) == std::vector<std::int64_t>{std::int64_t{r}});
    CHECK(made.rows == std::vector<cudf::size_type>(parts - 1, 0));
    REQUIRE(made.equal_key_fractions.size() == parts - 1);
    for (std::size_t cut = 1; cut < parts; ++cut) {
      CHECK(std::abs(made.equal_key_fractions[cut - 1] - static_cast<double>(cut) / parts) < 1e-12);
    }
  }
}

TEST_CASE("a distributed sort cuts a key that spans both exchange boundaries of three workers",
          "[exchange][collectives]")
{
  worker_t const world = 3;
  workers c(world);
  // Every worker has 19,200 rows, and one key holds two thirds of them all: the second half of
  // worker 0's rows, after distinct keys below it; all of worker 1's; the first half of worker
  // 2's, before distinct keys above it.
  constexpr int rows           = 19'200;
  constexpr std::int64_t heavy = 1'000'000;
  std::vector<std::vector<std::shared_ptr<cucascade::data_batch>>> inputs(world);
  {
    auto below = sequence(0, 1, rows / 2);
    below.insert(below.end(), rows / 2, heavy);
    std::vector<std::int64_t> above(rows / 2, heavy);
    auto const higher = sequence(heavy + 1, 1, rows / 2);
    above.insert(above.end(), higher.begin(), higher.end());
    inputs[0] = {batch_of(below)};
    inputs[1] = {batch_of(std::vector<std::int64_t>(rows, heavy))};
    inputs[2] = {batch_of(above)};
  }
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < world; ++r) {
    sources.push_back(std::make_unique<sirius::op::sirius_physical_exchange_source>(
      key_types(), 0, c.all[r].service, 37, std::set<worker_t>{0, 1, 2}, false));
  }
  exchange_spec spec;
  spec.routing         = exchange_spec::mode::range;
  spec.key_columns     = {0};
  spec.column_order    = {cudf::order::ASCENDING};
  spec.null_precedence = {cudf::null_order::BEFORE};

  // The sinks and the input repositories before the samples, whose hooks hand the sinks the
  // exchange's boundaries and whose ports read the repositories.
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_sink>> sinks(world);
  std::vector<cucascade::shared_data_repository> repos(world);
  std::vector<std::unique_ptr<sirius_physical_sort_sample>> samples(world);
  on_every_worker(world, [&](worker_t r) {
    sinks[r] = std::make_unique<sirius::op::sirius_physical_exchange_sink>(
      key_types(), 0, c.all[r].service, 37, spec);
    samples[r] = make_local_sample(sirius::op::split_equal_keys::yes);
    sirius::planner::install_sort_boundaries(
      *samples[r], *sinks[r], c.all[r].service, 38, *env().gpu);
    hand_over(*samples[r], repos[r], inputs[r]);
    make_boundaries(*samples[r]);
    pipelineable_operator_data data{inputs[r]};
    auto out    = samples[r]->execute(data, utils::default_stream());
    auto routed = sinks[r]->execute(*out, utils::default_stream());
    sinks[r]->sink(*routed, utils::default_stream());
    sinks[r]->finalize_operator();
  });

  // Each worker's SORT_PARTITION cuts what the exchange sent it. The ranges are in key order on
  // each worker and from one worker to the next.
  std::vector<std::vector<sort_range_rows>> ranges(world);
  std::vector<std::size_t> received(world, 0);
  std::optional<std::int64_t> previous_top;
  for (worker_t r = 0; r < world; ++r) {
    ranges[r] = partition_received(*samples[r], *sources[r], r);
    for (auto const& in : ranges[r]) {
      received[r] += in.rows;
      if (in.rows == 0) { continue; }
      if (previous_top) { CHECK(in.low >= *previous_top); }
      previous_top = in.top;
    }
  }

  // Both of the exchange's boundaries fall on the heavy key, and every worker receives a third of
  // all rows, to the row. That holds for this fixture: a worker's 19,200 key rows are 153,600
  // bytes of the 1 MiB sample target, so its summary is 150 of the 1,024 summary rows, one key
  // row in 128. The global sample of 450 rows has 75 rows below the heavy key, 300 on it and 75
  // above, and the boundaries on rows 150 and 300: their fractions are 1/4 and 3/4. A batch holds
  // 9,600 or 19,200 heavy rows, so each cut is a whole number whatever the batch's rounding
  // offset.
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    CHECK(received[r] == static_cast<std::size_t>(rows));
  }

  // Worker 1's range starts and ends inside the heavy key: it holds no other key, in several
  // ranges of its own.
  auto const& middle = ranges[1];
  REQUIRE(middle.size() >= 3);
  for (auto const& in : middle) {
    REQUIRE(in.rows > 0);
    CHECK(in.low == heavy);
    CHECK(in.top == heavy);
  }
  auto const& fractions = samples[1]->get_equal_key_fractions();
  REQUIRE(fractions.size() == middle.size() - 1);
  auto const bounds = keys_of(samples[1]->get_partition_boundaries());
  REQUIRE(bounds.size() == fractions.size());
  CHECK(std::all_of(bounds.begin(), bounds.end(), [](std::int64_t b) { return b == heavy; }));
  // Its fractions count only the 150 rows of the global sample in its own range, rows 150 to 299,
  // so they rise evenly from 0 to 1. Counted over all 300 rows of the key they would stay between
  // 1/4 and 3/4, and the first and the last range would each take over a quarter of the rows.
  double previous = 0;
  for (std::size_t p = 0; p < middle.size(); ++p) {
    CAPTURE(p);
    auto const upto = p + 1 < middle.size() ? fractions[p] : 1.0;
    auto const step = upto - previous;
    CHECK(step * static_cast<double>(middle.size()) > 0.5);
    CHECK(step * static_cast<double>(middle.size()) < 1.5);
    // The range holds its step of the worker's rows. Worker 1 receives one batch from each of
    // the three workers, and each batch rounds a cut by less than a row.
    CHECK(std::abs(static_cast<double>(middle[p].rows) - step * rows) <=
          static_cast<double>(world));
    previous = upto;
  }
}

TEST_CASE("a range exchange cuts a key evenly when the sample has fewer rows than workers",
          "[exchange][collectives]")
{
  worker_t const world = 4;
  workers c(world);
  constexpr int rows         = 40'000;
  bool const large_estimate  = GENERATE(false, true);
  constexpr std::int64_t key = 7;
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < world; ++r) {
    sources.push_back(std::make_unique<sirius::op::sirius_physical_exchange_source>(
      key_types(), 0, c.all[r].service, 39, std::set<worker_t>{0, 1, 2, 3}, false));
  }
  exchange_spec spec;
  spec.routing         = exchange_spec::mode::range;
  spec.key_columns     = {0};
  spec.column_order    = {cudf::order::ASCENDING};
  spec.null_precedence = {cudf::null_order::BEFORE};

  // The sinks, their layouts and what the hooks hand them before the hooks, which call into them.
  std::vector<std::vector<std::int64_t>> boundaries(world);
  std::vector<std::vector<double>> fractions(world);
  std::vector<std::shared_ptr<sirius::op::sort_range_layout>> layouts;
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_sink>> sinks;
  for (worker_t r = 0; r < world; ++r) {
    sinks.push_back(std::make_unique<sirius::op::sirius_physical_exchange_sink>(
      key_types(), 0, c.all[r].service, 39, spec));
    layouts.push_back(std::make_shared<sirius::op::sort_range_layout>());
    sinks.back()->set_range_layout(layouts.back());
  }
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      40,
      *env().gpu,
      spec.column_order,
      spec.null_precedence,
      [&, r](std::shared_ptr<cudf::table const> made, std::vector<double> cut) {
        boundaries[r] = keys_of(*made);
        fractions[r]  = cut;
        layouts[r]->set_exchange_boundaries(std::move(made), std::move(cut));
      }));
  }

  // Worker 0's whole sample is one key row, which stands for its 40,000 rows of that key. The
  // other workers have no input and still take part.
  auto const sample = keys_table(key, 1, 1);
  // With a 64 KiB target each 10,000-row share needs two partitions. The large
  // estimate uses only the row-count floor: 2.4 billion incoming rows need three.
  std::uint64_t const estimated_rows = large_estimate ? 9'600'000'000ULL : rows;
  std::size_t const target           = large_estimate ? 0 : 64 * KiB;
  hooks[0]->share({sample->view(),
                   sizeof(std::int64_t),
                   1 << 20,
                   1,
                   {},
                   true,
                   {{estimated_rows * sizeof(std::int64_t), estimated_rows}},
                   target},
                  utils::default_stream());
  for (worker_t r = 1; r < world; ++r) {
    hooks[r]->share({{}, 0, 1 << 20, 1, {}, true, {}, target}, utils::default_stream());
  }
  wait_until([&] {
    return std::all_of(hooks.begin(), hooks.end(), [](auto const& hook) { return hook->ready(); });
  });
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    auto const made = hooks[r]->make(utils::default_stream());
    // With the large estimate worker 0's own 9.6 billion rows need nine ranges, should they all
    // come back to it.
    std::size_t const parts = large_estimate ? (r == 0 ? 9 : 3) : 2;
    REQUIRE(made.num_partitions == parts);
    REQUIRE(made.table != nullptr);
    // Every boundary's key is the sample's one row, which is held once.
    CHECK(keys_of(*made.table) == std::vector<std::int64_t>{key});
    CHECK(made.rows == (parts > 2 ? std::vector<cudf::size_type>(parts - 1, 0)
                                  : std::vector<cudf::size_type>{}));
    REQUIRE(made.equal_key_fractions.size() == parts - 1);
    for (std::size_t cut = 1; cut < parts; ++cut) {
      CHECK(std::abs(made.equal_key_fractions[cut - 1] - static_cast<double>(cut) / parts) < 1e-12);
    }
    // The exchange's three boundaries are that one row. Their ranks, a quarter, a half and three
    // quarters of the way through it, are what tells them apart.
    CHECK(boundaries[r] == std::vector<std::int64_t>{key, key, key});
    CHECK(fractions[r] == std::vector<double>{0.25, 0.5, 0.75});
  }

  // Worker 0 routes its batch, and every worker ends its stream.
  {
    std::vector<std::shared_ptr<cucascade::data_batch>> const input{
      batch_of(std::vector<std::int64_t>(rows, key))};
    pipelineable_operator_data data{input};
    auto routed = sinks[0]->execute(data, utils::default_stream());
    sinks[0]->sink(*routed, utils::default_stream());
  }
  for (auto& sink : sinks) {
    sink->finalize_operator();
  }

  // Every worker receives a quarter of the rows. With each fraction taken at the row its boundary
  // was picked from, all three were 0 and worker 3 received all 40,000.
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    std::size_t received = 0;
    drain(*sources[r], r, [&](auto& data) {
      for (auto const& batch : dynamic_cast<pipelineable_operator_data&>(data).get_data_batches()) {
        received += keys_of(*batch).size();
      }
    });
    CHECK(received == static_cast<std::size_t>(rows) / world);
  }
}

TEST_CASE("a retried boundary task gives the range exchange the same boundary and fraction",
          "[exchange][collectives]")
{
  worker_t const world = 2;
  workers c(world);
  constexpr int rows         = 20'000;
  constexpr std::int64_t key = 7;
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < world; ++r) {
    sources.push_back(std::make_unique<sirius::op::sirius_physical_exchange_source>(
      key_types(), 0, c.all[r].service, 45, std::set<worker_t>{0, 1}, false));
  }
  exchange_spec spec;
  spec.routing         = exchange_spec::mode::range;
  spec.key_columns     = {0};
  spec.column_order    = {cudf::order::ASCENDING};
  spec.null_precedence = {cudf::null_order::BEFORE};

  // The sinks, their layouts and what each call hands them before the hooks, which call into them.
  struct handed {
    std::vector<std::int64_t> boundaries;
    std::vector<double> fractions;
  };
  std::vector<std::vector<handed>> calls(world);
  bool failed_once = false;
  std::vector<std::shared_ptr<sirius::op::sort_range_layout>> layouts;
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_sink>> sinks;
  for (worker_t r = 0; r < world; ++r) {
    sinks.push_back(std::make_unique<sirius::op::sirius_physical_exchange_sink>(
      key_types(), 0, c.all[r].service, 45, spec));
    layouts.push_back(std::make_shared<sirius::op::sort_range_layout>());
    sinks.back()->set_range_layout(layouts.back());
  }
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      46,
      *env().gpu,
      spec.column_order,
      spec.null_precedence,
      [&, r](std::shared_ptr<cudf::table const> made, std::vector<double> cut) {
        calls[r].push_back({keys_of(*made), cut});
        layouts[r]->set_exchange_boundaries(std::move(made), std::move(cut));
        // Worker 0's task fails once, with its sink's layout already set.
        if (r == 0 && !std::exchange(failed_once, true)) {
          throw rmm::out_of_memory("injected after the exchange's boundaries");
        }
      }));
  }

  // Worker 0's whole sample is one key row, which stands for its 20,000 rows of that key. Worker 1
  // has no input and still takes part.
  auto const sample = keys_table(key, 1, 1);
  hooks[0]->share({sample->view(), sizeof(std::int64_t), 1 << 20, 1, {}, true},
                  utils::default_stream());
  hooks[1]->share({{}, 0, 1 << 20, 1, {}, true}, utils::default_stream());
  wait_until([&] { return hooks[0]->ready() && hooks[1]->ready(); });

  // The summaries stay held when the first attempt fails, and the retry sets the layout again.
  CHECK_THROWS_AS(hooks[0]->make(utils::default_stream()), rmm::out_of_memory);
  CHECK(hooks[0]->holds_gathered_samples());
  static_cast<void>(hooks[0]->make(utils::default_stream()));
  CHECK_FALSE(hooks[0]->holds_gathered_samples());
  static_cast<void>(hooks[1]->make(utils::default_stream()));
  REQUIRE(calls[0].size() == 2);
  REQUIRE(calls[1].size() == 1);
  // Each call hands over the one sample row, cut halfway through the rows equal to it.
  for (auto const& call : {calls[0][0], calls[0][1], calls[1][0]}) {
    CHECK(call.boundaries == std::vector<std::int64_t>{key});
    CHECK(call.fractions == std::vector<double>{0.5});
  }

  // Worker 0 routes its batch, and both workers end their streams.
  {
    std::vector<std::shared_ptr<cucascade::data_batch>> const input{
      batch_of(std::vector<std::int64_t>(rows, key))};
    pipelineable_operator_data data{input};
    auto routed = sinks[0]->execute(data, utils::default_stream());
    sinks[0]->sink(*routed, utils::default_stream());
  }
  for (auto& sink : sinks) {
    sink->finalize_operator();
  }
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    std::size_t received = 0;
    drain(*sources[r], r, [&](auto& data) {
      for (auto const& batch : dynamic_cast<pipelineable_operator_data&>(data).get_data_batches()) {
        received += keys_of(*batch).size();
      }
    });
    CHECK(received == static_cast<std::size_t>(rows) / world);
  }
}

TEST_CASE("a worker whose range starts inside a sample row cuts its ranges from its part of it",
          "[exchange][collectives]")
{
  worker_t const world = 4;
  workers c(world);
  // Worker 0 holds 32,000 rows of key a and 8,000 of key b; the others hold none. The global
  // sample is five rows, a a a a b, so one sample row stands for 8,000 rows.
  constexpr std::int64_t a = 1;
  constexpr std::int64_t b = 2;
  constexpr int rows_a     = 32'000;
  constexpr int rows_b     = 8'000;
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_source>> sources;
  for (worker_t r = 0; r < world; ++r) {
    sources.push_back(std::make_unique<sirius::op::sirius_physical_exchange_source>(
      key_types(), 0, c.all[r].service, 41, std::set<worker_t>{0, 1, 2, 3}, false));
  }
  exchange_spec spec;
  spec.routing         = exchange_spec::mode::range;
  spec.key_columns     = {0};
  spec.column_order    = {cudf::order::ASCENDING};
  spec.null_precedence = {cudf::null_order::BEFORE};

  // The sinks, their layouts and what the hooks hand them before the hooks, which call into them.
  std::vector<std::vector<std::int64_t>> boundaries(world);
  std::vector<std::vector<double>> fractions(world);
  std::vector<std::shared_ptr<sirius::op::sort_range_layout>> layouts;
  std::vector<std::unique_ptr<sirius::op::sirius_physical_exchange_sink>> sinks;
  for (worker_t r = 0; r < world; ++r) {
    sinks.push_back(std::make_unique<sirius::op::sirius_physical_exchange_sink>(
      key_types(), 0, c.all[r].service, 41, spec));
    layouts.push_back(std::make_shared<sirius::op::sort_range_layout>());
    sinks.back()->set_range_layout(layouts.back());
  }
  std::vector<std::shared_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_shared<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      42,
      *env().gpu,
      spec.column_order,
      spec.null_precedence,
      [&, r](std::shared_ptr<cudf::table const> made, std::vector<double> cut) {
        boundaries[r] = keys_of(*made);
        fractions[r]  = cut;
        layouts[r]->set_exchange_boundaries(std::move(made), std::move(cut));
      }));
  }
  // Workers 0 to 2 take part through their hooks alone. Worker 3 has a SORT_SAMPLE, so that a
  // SORT_PARTITION sizes and cuts what it receives using its normal 64 KiB target.
  cucascade::shared_data_repository repo;
  auto last = make_local_sample(sirius::op::split_equal_keys::yes);
  last->set_cross_worker_boundaries(hooks[3]);
  hand_over(*last, repo, {});

  // Worker 0 shares all five rows of its sample, which is as large as its target.
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64},
                                     std::vector<std::int64_t>{a, a, a, a, b}));
    cudf::table const sample{std::move(columns)};
    hooks[0]->share({sample.view(),
                     1 << 20,
                     1 << 20,
                     1,
                     {},
                     true,
                     {{(rows_a + rows_b) * sizeof(std::int64_t), rows_a + rows_b}},
                     64 * KiB},
                    utils::default_stream());
  }
  for (worker_t r = 1; r + 1 < world; ++r) {
    hooks[r]->share({{}, 0, 1 << 20, 1, {}, true}, utils::default_stream());
  }
  make_boundaries(*last);
  // Worker 3's end of the gather may still be on its way to the others.
  wait_until([&] {
    return std::all_of(hooks.begin(), hooks.end(), [](auto const& hook) { return hook->ready(); });
  });
  for (worker_t r = 0; r + 1 < world; ++r) {
    static_cast<void>(hooks[r]->make(utils::default_stream()));
  }

  // The exchange cuts at ranks 1.25, 2.5 and 3.75 of the sample, all inside key a's four rows.
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    CHECK(boundaries[r] == std::vector<std::int64_t>{a, a, a});
    CHECK(fractions[r] == std::vector<double>{0.3125, 0.625, 0.9375});
  }
  // Worker 3's range is ranks 3.75 to 5 of the sample: the last quarter of key a's fourth row, and
  // key b's row. Its boundary is halfway, at rank 4.375, which is 0.375 of the way through key b.
  // A range of whole rows, 3 and 4, would put the boundary at the start of key b.
  REQUIRE(last->get_num_partitions() == 2);
  CHECK(keys_of(last->get_partition_boundaries()) == std::vector<std::int64_t>{b});
  CHECK(last->get_equal_key_fractions() == std::vector<double>{0.375});

  // Worker 0 routes its batch, and every worker ends its stream.
  {
    std::vector<std::int64_t> keys(rows_a, a);
    keys.insert(keys.end(), rows_b, b);
    std::vector<std::shared_ptr<cucascade::data_batch>> const input{batch_of(keys)};
    pipelineable_operator_data data{input};
    auto routed = sinks[0]->execute(data, utils::default_stream());
    sinks[0]->sink(*routed, utils::default_stream());
  }
  for (auto& sink : sinks) {
    sink->finalize_operator();
  }

  // Every worker receives a quarter of the 40,000 rows.
  for (worker_t r = 0; r + 1 < world; ++r) {
    CAPTURE(r);
    std::size_t received = 0;
    drain(*sources[r], r, [&](auto& data) {
      for (auto const& batch : dynamic_cast<pipelineable_operator_data&>(data).get_data_batches()) {
        received += keys_of(*batch).size();
      }
    });
    CHECK(received == 10'000);
  }
  // Worker 3 receives 2,000 rows of key a and all 8,000 of key b, and cuts them into two equal
  // ranges: 2,000 of a and 3,000 of b, then 5,000 of b. A cut at the start of key b would leave
  // 2,000 and 8,000 rows.
  auto const ranges = partition_received(*last, *sources[3], 3);
  REQUIRE(ranges.size() == 2);
  CHECK(ranges[0].rows == 5'000);
  CHECK(ranges[0].low == a);
  CHECK(ranges[0].top == b);
  CHECK(ranges[1].rows == 5'000);
  CHECK(ranges[1].low == b);
  CHECK(ranges[1].top == b);
}

TEST_CASE("a worker's range of the global sample ends at the exact rank of its cut",
          "[exchange][collectives]")
{
  worker_t const world = 3;
  workers c(world);
  // What the hooks' callbacks fill before the hooks, which call them.
  std::vector<std::vector<double>> fractions(world);
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      44,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [&fractions, r](std::shared_ptr<cudf::table const>, std::vector<double> cut) {
        fractions[r] = std::move(cut);
      }));
  }
  // The global sample is worker 0's 24 rows: one key on rows 1 to 22, between two others. A
  // worker's range is eight of the rows, and every worker asks for eight partitions.
  constexpr std::int64_t heavy = 2;
  constexpr std::size_t parts  = 8;
  {
    std::vector<std::int64_t> keys(24, heavy);
    keys.front() = heavy - 1;
    keys.back()  = heavy + 1;
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(numeric_column(cudf::data_type{cudf::type_id::INT64}, keys));
    cudf::table const sample{std::move(columns)};
    hooks[0]->share({sample.view(),
                     1 << 20,
                     1 << 20,
                     parts,
                     {},
                     true,
                     {{24 * sizeof(std::int64_t), 24}},
                     sizeof(std::int64_t)},
                    utils::default_stream());
  }
  for (worker_t r = 1; r < world; ++r) {
    hooks[r]->share({{}, 0, 1 << 20, parts, {}, true, {}, sizeof(std::int64_t)},
                    utils::default_stream());
  }
  wait_until([&] {
    return std::all_of(hooks.begin(), hooks.end(), [](auto const& hook) { return hook->ready(); });
  });
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    auto const made = hooks[r]->make(utils::default_stream());
    // The exchange cuts at ranks 8 and 16, both inside the heavy key.
    CHECK(fractions[r] == std::vector<double>{7.0 / 22.0, 15.0 / 22.0});
    // Every range holds eight whole rows. Worked back from its fraction, the second cut's rank is
    // 1 + 15/22 * 22, which is 15.999999999999998 in doubles: worker 1's range then ended in row
    // 15, and it made seven partitions.
    REQUIRE(made.num_partitions == parts);
    if (r != 1) { continue; }
    // Worker 1's rows 8 to 15 are all the heavy key, so its boundaries are an eighth apart.
    CHECK(keys_of(*made.table) == std::vector<std::int64_t>(parts - 1, heavy));
    CHECK(made.equal_key_fractions ==
          std::vector<double>{0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875});
  }
}

TEST_CASE("a DESC NULLS LAST sort cuts its NULLs across workers and their partitions",
          "[exchange][collectives]")
{
  worker_t const world = 3;
  workers c(world);
  // What the hooks' callbacks fill before the hooks, which call them.
  std::vector<std::shared_ptr<cudf::table const>> boundaries(world);
  std::vector<std::vector<double>> fractions(world);
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      47,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::DESCENDING},
      std::vector<cudf::null_order>{sirius::op::to_cudf_null_order(
        duckdb::OrderType::DESCENDING, duckdb::OrderByNullType::NULLS_LAST)},
      [&boundaries, &fractions, r](std::shared_ptr<cudf::table const> made,
                                   std::vector<double> cut) {
        boundaries[r] = std::move(made);
        fractions[r]  = std::move(cut);
      }));
  }
  // The global sample is worker 0's 24 rows: keys 9 and 8, then 22 NULLs. A worker's range is
  // eight of the rows, and every worker asks for eight partitions.
  constexpr std::size_t parts = 8;
  {
    std::vector<std::int64_t> keys(24, 0);
    keys[0]     = 9;
    keys[1]     = 8;
    auto column = numeric_column(cudf::data_type{cudf::type_id::INT64}, keys);
    null_rows(*column, [](cudf::size_type i) { return i >= 2; });
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::move(column));
    cudf::table const sample{std::move(columns)};
    hooks[0]->share({sample.view(),
                     1 << 20,
                     1 << 20,
                     parts,
                     {},
                     true,
                     {{24 * sizeof(std::int64_t), 24}},
                     sizeof(std::int64_t)},
                    utils::default_stream());
  }
  for (worker_t r = 1; r < world; ++r) {
    hooks[r]->share({{}, 0, 1 << 20, parts, {}, true, {}, sizeof(std::int64_t)},
                    utils::default_stream());
  }
  wait_until([&] {
    return std::all_of(hooks.begin(), hooks.end(), [](auto const& hook) { return hook->ready(); });
  });
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    auto const made = hooks[r]->make(utils::default_stream());
    // The exchange cuts at ranks 8 and 16, both inside the NULLs on rows 2 to 23.
    REQUIRE(boundaries[r] != nullptr);
    CHECK(boundaries[r]->view().column(0).null_count() == 2);
    CHECK(fractions[r] == std::vector<double>{6.0 / 22.0, 14.0 / 22.0});
    REQUIRE(made.num_partitions == parts);
    REQUIRE(made.table != nullptr);
    auto const null_boundaries = made.table->view().column(0).null_count();
    if (r == 0) {
      // Rows 0 to 7: its first boundary is key 8, at the start of that key's one row. The others
      // are NULL, a sixth of its six NULL rows apart.
      CHECK(null_boundaries == static_cast<cudf::size_type>(parts - 2));
      CHECK(made.equal_key_fractions ==
            std::vector<double>{0.0, 0.0, 1.0 / 6.0, 2.0 / 6.0, 3.0 / 6.0, 4.0 / 6.0, 5.0 / 6.0});
      continue;
    }
    // Eight rows, all NULL: every boundary is NULL, an eighth apart.
    CHECK(null_boundaries == static_cast<cudf::size_type>(parts - 1));
    CHECK(made.equal_key_fractions ==
          std::vector<double>{0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875});
  }
}

TEST_CASE("keys the sample holds once get no equal-key fraction when it has many rows",
          "[exchange][collectives]")
{
  worker_t const world = 4;
  workers c(world);
  // What the hooks' callbacks fill before the hooks, which call them.
  std::vector<std::vector<double>> fractions(world);
  std::vector<std::unique_ptr<sirius::op::sample_all_gather_boundaries>> hooks;
  for (worker_t r = 0; r < world; ++r) {
    hooks.push_back(std::make_unique<sirius::op::sample_all_gather_boundaries>(
      c.all[r].service,
      43,
      *env().gpu,
      std::vector<cudf::order>{cudf::order::ASCENDING},
      std::vector<cudf::null_order>{cudf::null_order::BEFORE},
      [&fractions, r](std::shared_ptr<cudf::table const>, std::vector<double> cut) {
        fractions[r] = std::move(cut);
      }));
  }
  // Three workers contribute 1,024 keys each and the fourth contributes one. Each
  // receiver sizes for 6,146 bytes: six partitions at its 1,100-byte target. The
  // 3,073 sample rows also put each exchange cut partway through a sample row.
  constexpr std::size_t parts = 6;
  for (worker_t r = 0; r + 1 < world; ++r) {
    auto const keys = keys_table(std::int64_t{r} * 10'000, 1, 1'024);
    hooks[r]->share({keys->view(),
                     1 << 20,
                     1 << 20,
                     parts,
                     {},
                     true,
                     {{1'024 * sizeof(std::int64_t), 1'024}},
                     1'100},
                    utils::default_stream());
  }
  {
    auto const key = keys_table(30'000, 1, 1);
    hooks[3]->share(
      {key->view(), sizeof(std::int64_t), 1 << 20, 1, {}, true, {{sizeof(std::int64_t), 1}}, 1'100},
      utils::default_stream());
  }
  wait_until([&] {
    return std::all_of(hooks.begin(), hooks.end(), [](auto const& hook) { return hook->ready(); });
  });
  for (worker_t r = 0; r < world; ++r) {
    CAPTURE(r);
    auto const made = hooks[r]->make(utils::default_stream());
    // A worker's range holds 768 rows of the sample, and each boundary's key is one of them: the
    // cut goes before the key, as without the split, and no batch is searched a second time for
    // the rows equal to it. Their ranks alone would give the fractions 1/4, 1/2 and 3/4.
    CHECK(fractions[r] == std::vector<double>{0.0, 0.0, 0.0});
    // Even the worker that read one row keeps six ranges cut from its sample interval.
    REQUIRE(made.num_partitions == parts);
    CHECK(made.equal_key_fractions == std::vector<double>(parts - 1, 0.0));
  }
}
