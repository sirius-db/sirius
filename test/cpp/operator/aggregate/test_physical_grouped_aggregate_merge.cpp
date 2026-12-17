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

#include "../operator_test_utils.hpp"
#include "../operator_type_traits.hpp"
#include "aggregate_test_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_partition.hpp"
#include "operator/partition_test_utils.hpp"
#include "sirius/exception.hpp"
#include "utils/data_utils.hpp"
#include "utils/test_validation_utility.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/table/table.hpp>

#include <catch.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace duckdb;
using namespace sirius::op;
using namespace cucascade;
using namespace cucascade::memory;

namespace {

using namespace sirius::test::operator_utils;
using sirius::test::vector_to_cudf_column;

std::unique_ptr<sirius_physical_grouped_aggregate> make_mixed_stddev_aggregate(bool grouping_sets)
{
  using Traits = gpu_type_traits<double>;
  auto defs    = sirius::test::create_aggregate_expressions<Traits>(
    {0}, {"stddev_samp", "avg", "count"}, {1, 1, 1});
  auto distinct = sirius::test::create_count_distinct_expressions<Traits>({0}, 1);
  defs.aggregates.insert(defs.aggregates.begin() + 1, std::move(distinct.aggregates[0]));
  defs.output_types.insert(defs.output_types.begin() + 2, distinct.output_types[1]);
  duckdb::vector<duckdb::GroupingSet> sets;
  duckdb::vector<duckdb::unsafe_vector<duckdb::ProjectionIndex>> functions;
  if (grouping_sets) {
    // Duplicate leaf sets must remain separate through merge.
    sets = {{duckdb::ProjectionIndex(0)}, {duckdb::ProjectionIndex(0)}, {}};
    functions.push_back({duckdb::ProjectionIndex(0)});
    defs.output_types.insert(defs.output_types.begin() + 1,
                             sirius::logical_type::make(sirius::type_id::INTEGER));
    defs.output_types.insert(defs.output_types.begin() + 2,
                             sirius::logical_type::make(sirius::type_id::BIGINT));
  }
  return std::make_unique<sirius_physical_grouped_aggregate>(
    std::move(defs.output_types),
    std::move(defs.aggregates),
    std::move(defs.groups),
    std::move(sets),
    std::move(functions),
    7,
    duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES,
    duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES);
}
}  // namespace

TEST_CASE("mixed stddev partial schema includes grouping-set columns",
          "[stddev_samp][grouping_sets][unit]")
{
  bool const grouping_sets = GENERATE(false, true);
  auto local               = make_mixed_stddev_aggregate(grouping_sets);
  auto const prefix        = local->num_output_group_columns();
  REQUIRE(prefix == (grouping_sets ? 3 : 1));
  REQUIRE(local->local_types.size() == prefix + 5);
  auto const layout = local->partial_layout();
  CHECK(layout.num_keys() == prefix);
  CHECK(layout.num_partials() == 5);
  CHECK(layout.num_carried() == 0);
  CHECK(layout.num_columns() == local->local_types.size());
  REQUIRE(local->local_types[0].id() == sirius::type_id::DOUBLE);
  if (grouping_sets) {
    REQUIRE(local->local_types[1].id() == sirius::type_id::INTEGER);
    REQUIRE(local->local_types[2].id() == sirius::type_id::BIGINT);
  }
  REQUIRE(local->local_types[prefix].id() == sirius::type_id::STRUCT);
  REQUIRE(local->local_types[prefix + 1].id() == sirius::type_id::LIST);
  REQUIRE(local->local_types[prefix + 2].id() == sirius::type_id::DOUBLE);
  REQUIRE(local->local_types[prefix + 3].id() == sirius::type_id::BIGINT);
  REQUIRE(local->local_types[prefix + 4].id() == sirius::type_id::BIGINT);
  sirius_physical_grouped_aggregate_merge merge(local.get());
  REQUIRE(merge.types.size() == prefix + 4);
  REQUIRE(merge.types[prefix].id() == sirius::type_id::DOUBLE);
  REQUIRE(merge.types[prefix + 1].id() == sirius::type_id::BIGINT);
}

TEST_CASE("a FIRST before a bounded decimal SUM leaves the bound on the SUM request",
          "[decimal_sum_overflow][unit][distinct]")
{
  using Traits = gpu_type_traits<decimal64_tag>;
  auto defs =
    sirius::test::create_aggregate_expressions<Traits>({0}, {"first", "sum", "avg"}, {1, 2, 2});
  sirius_physical_grouped_aggregate aggregate(
    std::move(defs.output_types),
    std::move(defs.aggregates),
    std::move(defs.groups),
    {},
    {},
    1,
    duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES,
    duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES,
    {std::nullopt, std::uint64_t{5000}, std::uint64_t{5000}});

  // The FIRST adds no cuDF request: SUM is request 0, and AVG is requests 1 (SUM) and 2 (COUNT).
  REQUIRE(aggregate.cudf_aggregates.size() == 3);
  CHECK(aggregate.cudf_aggregate_input_max_abs ==
        std::vector<std::optional<std::uint64_t>>{
          std::uint64_t{5000}, std::uint64_t{5000}, std::nullopt});
}

TEST_CASE("grouped partial layout agrees with mixed expanded slots and carried columns",
          "[physical_grouped_aggregate_merge][unit][distinct]")
{
  using Traits = gpu_type_traits<double>;
  auto defs    = sirius::test::create_aggregate_expressions<Traits>(
    {0}, {"first", "avg", "sum", "stddev_samp", "first"}, {1, 2, 2, 2, 3});
  sirius_physical_grouped_aggregate aggregate(
    std::move(defs.output_types), std::move(defs.aggregates), std::move(defs.groups), 1);
  sirius_physical_grouped_aggregate_merge merge(&aggregate);
  auto const layout = aggregate.partial_layout();

  REQUIRE(aggregate.has_first());
  REQUIRE(merge.has_first());
  CHECK(layout.num_keys() == 1);
  CHECK(layout.num_partials() == 4);
  CHECK(layout.num_carried() == 2);
  REQUIRE(aggregate.local_types.size() == layout.num_columns());
  CHECK(layout.num_columns() == 7);
  CHECK(layout.partial_column(0) == 1);
  CHECK(layout.carried_column(0) == 5);
  CHECK(layout.carried_column(1) == 6);
  CHECK(aggregate.local_types[layout.partial_column(1)].id() == sirius::type_id::BIGINT);
  CHECK(aggregate.local_types[layout.partial_column(3)].id() == sirius::type_id::STRUCT);
  CHECK(aggregate.local_types[layout.carried_column(0)].id() == sirius::type_id::DOUBLE);
  CHECK(aggregate.local_types[layout.carried_column(1)].id() == sirius::type_id::DOUBLE);
  CHECK(merge.partial_layout().num_columns() == layout.num_columns());
  CHECK_FALSE(merge.partials_are_output());
}

TEST_CASE("grouped merge returns its partials as output only when they are in output order",
          "[physical_grouped_aggregate_merge][unit][distinct]")
{
  using Traits                = gpu_type_traits<int64_t>;
  auto const partials_ordered = [](std::vector<std::string> const& aggregations) {
    auto defs = sirius::test::create_aggregate_expressions<Traits>(
      {0}, aggregations, std::vector<std::size_t>(aggregations.size(), 1));
    sirius_physical_grouped_aggregate aggregate(
      std::move(defs.output_types),
      std::move(defs.aggregates),
      std::move(defs.groups),
      {},
      {},
      1,
      duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES,
      duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES);
    return sirius_physical_grouped_aggregate_merge(&aggregate).partials_are_output();
  };

  CHECK(partials_ordered({"sum", "min"}));
  CHECK(partials_ordered({"first", "first"}));
  CHECK(partials_ordered({"sum", "min", "first", "first"}));
  // A FIRST ahead of a plain slot lands after it in the partials.
  CHECK_FALSE(partials_ordered({"first", "sum"}));
  CHECK_FALSE(partials_ordered({"sum", "first", "min"}));
  CHECK_FALSE(partials_ordered({"sum", "avg", "first"}));
  CHECK_FALSE(partials_ordered({"sum", "stddev_samp", "first"}));
}

TEST_CASE("grouped merge sizing applies the row floor to its strategy and repository",
          "[physical_grouped_aggregate_merge][partition_build][unit]")
{
  constexpr uint64_t kTiB = uint64_t{1} << 40;
  uint64_t total_bytes    = 122ull << 30;
  uint64_t total_rows     = 3'387'732'936ull;
  int expected_count      = 4;

  SECTION("large row count raises a one-partition byte estimate") {}
  SECTION("one partition suffices at the row target")
  {
    total_rows     = uint64_t{1} << 30;
    expected_count = 1;
  }
  SECTION("one row above the target requires a second partition")
  {
    total_rows     = (uint64_t{1} << 30) + 1;
    expected_count = 2;
  }
  SECTION("a larger byte-based count is preserved")
  {
    total_bytes    = 6 * kTiB;
    expected_count = 6;
  }

  // Sizing only: synthetic totals and an empty repository need no GPU data allocations.
  sirius_physical_grouped_aggregate local({}, {}, {}, 0);
  shared_data_repository repo;
  sirius_physical_grouped_aggregate_merge merge(&local, kTiB);
  merge.set_active_gpu_ids({0});
  auto port  = std::make_unique<sirius_physical_operator::port>();
  port->repo = &repo;
  merge.add_port("default", std::move(port));

  auto const strategy =
    merge.get_partition_strategy({total_bytes, false, false, total_bytes, total_rows});
  CHECK(strategy.num_partitions == expected_count);
  CHECK(repo.num_partitions() == static_cast<std::size_t>(expected_count));
  CHECK(strategy.placement.num_partitions() == static_cast<std::size_t>(expected_count));
  CHECK_FALSE(strategy.broadcast);
  CHECK_FALSE(strategy.build_probe);
}

TEST_CASE("grouped HUGEINT SUM bounds the contribution of each batch to one key",
          "[physical_grouped_aggregate_merge][decimal_sum_overflow]")
{
  auto const hugeint = sirius::logical_type::make(sirius::type_id::HUGEINT);
  auto defs = sirius::test::create_aggregate_expressions<gpu_type_traits<int32_t>>({0}, {}, {});
  std::vector<std::unique_ptr<sirius::ast::node>> args;
  args.push_back(std::make_unique<sirius::ast::node>(sirius::ast::reference{1, hugeint}));
  defs.aggregates.push_back(std::make_unique<sirius::ast::node>(
    sirius::ast::aggregate{sirius::aggregate_id::sum, std::move(args), hugeint, false, {}}));
  defs.output_types.push_back(hugeint);
  auto local = duckdb::make_uniq<sirius_physical_grouped_aggregate>(
    std::move(defs.output_types), std::move(defs.aggregates), std::move(defs.groups), 2);
  sirius_physical_grouped_aggregate_merge merge(local.get());
  auto partition = duckdb::make_uniq<sirius_physical_partition>(
    local->types, 2, partition_spec{local->get_output_grouping_indices(), {}, true});
  auto& router = *partition;
  router.set_fixed_layout(fixed_hash_layout(1));

  auto& space       = *get_default_gpu_space();
  auto const stream = default_stream();
  auto const mr     = get_resource_ref(space);
  auto const run    = [&](std::size_t count, std::vector<int32_t> const& keys, __int128_t value) {
    auto const batch = [&] {
      std::vector<std::unique_ptr<cudf::column>> columns;
      columns.push_back(vector_to_cudf_column<gpu_type_traits<int32_t>>(keys, stream, mr));
      cudf::fixed_point_scalar<numeric::decimal128> sum(
        value, numeric::scale_type{0}, true, stream, mr);
      columns.push_back(
        cudf::make_column_from_scalar(sum, static_cast<cudf::size_type>(keys.size()), stream, mr));
      auto input  = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                           space,
                                           stream,
                                           sirius::telemetry::batch_telemetry_info{});
      auto routed = router.execute(pipelineable_operator_data({std::move(input)}), stream);
      auto const& outputs =
        dynamic_cast<pipelineable_operator_data const&>(*routed).get_data_batches();
      REQUIRE(outputs.size() == 1);
      return outputs.front();
    };
    std::vector<std::shared_ptr<data_batch>> batches(count);
    std::generate(batches.begin(), batches.end(), batch);
    REQUIRE(router.max_input_batches_per_output() == 1);
    return merge.execute(pipelineable_operator_data(std::move(batches)), stream);
  };

  constexpr auto partial = __int128_t{1} << 125;
  SECTION("without a local aggregate a key can repeat within a partition batch")
  {
    merge.children.push_back(std::move(partition));
    CHECK_THROWS_AS(run(2, {1, 1}, partial), sirius::not_implemented_exception);
  }
  SECTION("each partition batch comes from a single local aggregate")
  {
    partition->children.push_back(std::move(local));
    merge.children.push_back(std::move(partition));
    // The sum over all keys reaches 2^127 but each key sums to 2^126.
    auto output = run(2, {1, 2}, partial);
    auto const& batches =
      dynamic_cast<pipelineable_operator_data const&>(*output).get_data_batches();
    REQUIRE(batches.size() == 1);
    auto const view = sirius::get_cudf_table_view(*batches[0]);
    CHECK(copy_column_to_host<__int128_t>(view.column(1), stream) ==
          std::vector<__int128_t>{2 * partial, 2 * partial});
    // The same total in one key would overflow.
    CHECK_THROWS_AS(run(2, {1}, 2 * partial), sirius::not_implemented_exception);
    // With four batches each key reaches 2^127, even though each batch totals only 2^126.
    CHECK_THROWS_AS(run(4, {1, 2}, partial), sirius::not_implemented_exception);
  }
}

// single batch expects to return the exact same data as the input batch, since it assumes it was
// already aggregated
TEST_CASE("sirius_physical_grouped_aggregate_merge grouped aggregates single data_batch",
          "[physical_grouped_aggregate_merge]")
{
  using Traits = gpu_type_traits<int32_t>;

  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space != nullptr);

  auto mr                = get_resource_ref(*space);
  auto stream            = default_stream();
  std::size_t num_groups = 10;

  // Create test data with single group key column
  // For the merge test, we need the expected (aggregated) table as input
  auto [raw_input_table, expected_table] =
    sirius::test::make_test_data_for_grouped_aggregate<Traits>(num_groups, 1, stream, mr);

  // Create aggregate expressions: GROUP BY column 0, SUM(column 1)
  auto agg_result = sirius::test::create_aggregate_expressions<Traits>(
    {0},                      // group_indexes: GROUP BY column 0
    {"min", "max", "count"},  // aggregations: MIN, MAX, COUNT
    {1, 1, 1}                 // agg_indexes: MIN(column 1), MAX(column 1), COUNT(column 1)
  );

  // Create the grouped aggregate merge operator
  sirius_physical_grouped_aggregate_merge grouped_aggregate_merger(
    std::move(agg_result.output_types),
    std::move(agg_result.aggregates),
    std::move(agg_result.groups),
    num_groups);

  // For merge test, the input is already aggregated data (the expected table)
  // The merge operator should return it unchanged for a single batch
  auto input_table = std::make_unique<cudf::table>(expected_table->view());
  auto input_batch = sirius::make_data_batch(
    std::move(input_table), *space, stream, sirius::telemetry::batch_telemetry_info{});

  auto outputs = grouped_aggregate_merger.execute(
    pipelineable_operator_data({std::move(input_batch)}), default_stream());

  // Verify we got one output batch
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);

  // Compare output with expected using the validation utility
  // Dont Sort both tables before comparison since they should be identical
  bool tables_match = sirius::test::expect_data_batch_equivalent_to_table(
    dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0],
    expected_table->view(),
    false);
  REQUIRE(tables_match);
}

TEMPLATE_TEST_CASE(
  "sirius_physical_grouped_aggregate_merge grouped aggregates data_batch with multiple partition "
  "key, multiple aggregations",
  "[physical_grouped_aggregate_merge]",
  int32_t,
  int64_t,
  float,
  double,
  int16_t,
  decimal64_tag,
  string_tag,
  timestamp_us_tag,
  date32_tag)
{
  using Traits = gpu_type_traits<TestType>;

  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space != nullptr);

  auto mr                = get_resource_ref(*space);
  auto stream            = default_stream();
  std::size_t num_groups = 1000;

  // Create test data with two group key columns
  auto [input_table, expected_table] =
    sirius::test::make_test_data_for_grouped_aggregate<Traits>(num_groups, 2, stream, mr);

  auto input_tables =
    sirius::test::make_random_striped_split(std::move(input_table), 5, stream, mr);

  // Create aggregate expressions for grouped_aggregator
  auto agg_result1 = sirius::test::create_aggregate_expressions<Traits>(
    {0, 1},                   // group_indexes: GROUP BY column 0 and 1
    {"min", "max", "count"},  // aggregations: MIN, MAX, COUNT
    {2, 2, 2}                 // agg_indexes: MIN(column 2), MAX(column 2), COUNT(column 2)
  );

  // Create aggregate expressions for grouped_aggregate_merger
  auto agg_result2 = sirius::test::create_aggregate_expressions<Traits>(
    {0, 1},                   // group_indexes: GROUP BY column 0 and 1
    {"min", "max", "count"},  // aggregations: MIN, MAX, COUNT
    {2, 2, 2}                 // agg_indexes: MIN(column 2), MAX(column 2), COUNT(column 2)
  );

  // Create the grouped aggregate operator
  sirius_physical_grouped_aggregate grouped_aggregator(std::move(agg_result1.output_types),
                                                       std::move(agg_result1.aggregates),
                                                       std::move(agg_result1.groups),
                                                       num_groups);

  // Create the grouped aggregate merge operator
  sirius_physical_grouped_aggregate_merge grouped_aggregate_merger(
    std::move(agg_result2.output_types),
    std::move(agg_result2.aggregates),
    std::move(agg_result2.groups),
    num_groups);

  std::vector<std::shared_ptr<data_batch>> agg_outputs;

  for (auto& input_table : input_tables) {
    std::shared_ptr<data_batch> input_batch = sirius::make_data_batch(
      std::move(input_table), *space, stream, sirius::telemetry::batch_telemetry_info{});

    auto outputs =
      grouped_aggregator.execute(pipelineable_operator_data({input_batch}), default_stream());

    // Verify we got one output batch
    REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() ==
            1);
    agg_outputs.push_back(
      dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  }

  auto outputs =
    grouped_aggregate_merger.execute(pipelineable_operator_data(agg_outputs), default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);

  REQUIRE(expected_table->get_column(4).type().id() == cudf::type_id::INT64);

  // Compare output with expected using the validation utility
  // Sort both tables before comparison since aggregation order is not guaranteed
  bool tables_match = sirius::test::expect_data_batch_equivalent_to_table(
    dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0],
    expected_table->view(),
    true);
  REQUIRE(tables_match);
}

TEMPLATE_TEST_CASE("sirius_physical_grouped_aggregate_merge end-to-end with AVG",
                   "[physical_grouped_aggregate_merge]",
                   int32_t,
                   int64_t,
                   float,
                   double,
                   int16_t)
//  decimal64_tag)  TODO: the unit test with decimal64_tag is failing with a cuda memory alignment
//  error due to https://github.com/rapidsai/cudf/issues/21512

{
  using Traits = gpu_type_traits<TestType>;

  auto memory_manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space         = memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space != nullptr);

  auto mr                = get_resource_ref(*space);
  auto stream            = default_stream();
  std::size_t num_groups = 100;

  // Create test data with AVG expected values
  auto [input_table, expected_table] =
    sirius::test::make_test_data_for_grouped_aggregate_with_avg<Traits>(num_groups, 1, stream, mr);

  // Split input into 5 batches for distributed aggregation
  auto input_tables =
    sirius::test::make_random_striped_split(std::move(input_table), 5, stream, mr);

  // Create aggregate expressions for local operator
  auto agg_result1 = sirius::test::create_aggregate_expressions<Traits>(
    {0},                             // GROUP BY column 0
    {"min", "max", "count", "avg"},  // aggregations including AVG
    {1, 1, 1, 1}                     // all on column 1
  );

  // Create aggregate expressions for merge operator
  auto agg_result2 = sirius::test::create_aggregate_expressions<Traits>(
    {0}, {"min", "max", "count", "avg"}, {1, 1, 1, 1});

  // Create local and merge operators
  sirius_physical_grouped_aggregate grouped_aggregator(std::move(agg_result1.output_types),
                                                       std::move(agg_result1.aggregates),
                                                       std::move(agg_result1.groups),
                                                       num_groups);

  sirius_physical_grouped_aggregate_merge grouped_aggregate_merger(&grouped_aggregator);

  // Run local aggregation on each split
  std::vector<std::shared_ptr<data_batch>> agg_outputs;
  for (auto& split_table : input_tables) {
    auto input_batch = sirius::make_data_batch(
      std::move(split_table), *space, stream, sirius::telemetry::batch_telemetry_info{});
    auto outputs =
      grouped_aggregator.execute(pipelineable_operator_data({input_batch}), default_stream());
    REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() ==
            1);
    agg_outputs.push_back(
      dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0]);
  }

  // Run merge with AVG projection
  auto outputs =
    grouped_aggregate_merger.execute(pipelineable_operator_data(agg_outputs), default_stream());
  REQUIRE(dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches().size() == 1);

  REQUIRE(expected_table->get_column(3).type().id() == cudf::type_id::INT64);

  bool tables_match = sirius::test::expect_data_batch_equivalent_to_table(
    dynamic_cast<const pipelineable_operator_data&>(*outputs).get_data_batches()[0],
    expected_table->view(),
    true);
  REQUIRE(tables_match);
}

TEST_CASE("stddev_samp merges singleton states and preserves NULL groups",
          "[stddev_samp][physical_grouped_aggregate_merge]")
{
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space  = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  auto stream = default_stream();
  auto mr     = get_resource_ref(*space);
  auto defs   = sirius::test::create_aggregate_expressions<gpu_type_traits<double>>(
    {0}, {"stddev_samp", "avg"}, {1, 1});
  sirius_physical_grouped_aggregate local(
    std::move(defs.output_types), std::move(defs.aggregates), std::move(defs.groups), 4);
  sirius_physical_grouped_aggregate_merge merge(&local);
  REQUIRE(local.local_types.size() == 4);  // key, stddev STRUCT, AVG sum, AVG count
  REQUIRE(local.local_types[1].id() == sirius::type_id::STRUCT);
  bool const multiple_values_per_partial = GENERATE(false, true);
  std::vector<std::shared_ptr<data_batch>> batches;
  for (int i = 1; i <= 4; ++i) {
    std::vector<double> raw_values{1e12 + i, 0, 42, 7};
    std::vector<bool> valid{true, false, i == 1, true};
    std::vector<double> raw_keys{0, 1, 2, 3};
    if (multiple_values_per_partial) {
      raw_values.push_back(1e12 + i + 4);
      valid.push_back(true);
      raw_keys.push_back(0);
    }
    auto values =
      make_numeric_batch_with_nulls<double>(*space, raw_values, valid, cudf::type_id::FLOAT64);
    auto ro    = values->to_read_only();
    auto table = ro.get_data()->cast<gpu_table_representation>().get_table_view();
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(vector_to_cudf_column<gpu_type_traits<double>>(raw_keys, stream, mr));
    cols.push_back(std::make_unique<cudf::column>(table.column(0), stream, mr));
    batches.push_back(sirius::make_data_batch(std::make_unique<cudf::table>(std::move(cols)),
                                              *space,
                                              stream,
                                              sirius::telemetry::batch_telemetry_info{}));
  }
  auto partial        = local.execute(pipelineable_operator_data(batches), stream);
  auto result         = merge.execute(*partial, stream);
  auto const& outputs = dynamic_cast<pipelineable_operator_data&>(*result).get_data_batches();
  REQUIRE(outputs.size() == 1);
  auto ro   = outputs[0]->to_read_only();
  auto view = ro.get_data()->cast<gpu_table_representation>().get_table_view();
  auto keys = copy_column_to_host<double>(view.column(0));
  REQUIRE(view.num_rows() == 4);
  for (int row = 0; row < 4; ++row) {
    auto sd = cudf::get_element(view.column(1), row, stream, mr);
    if (keys[row] == 1 || keys[row] == 2) {
      REQUIRE_FALSE(sd->is_valid(stream));
    } else {
      REQUIRE(sd->is_valid(stream));
      auto expected =
        keys[row] == 0 ? std::sqrt(multiple_values_per_partial ? 6.0 : 5.0 / 3.0) : 0.0;
      REQUIRE(static_cast<cudf::numeric_scalar<double> const&>(*sd).value(stream) ==
              Approx(expected).margin(1e-9));
    }
  }
}

TEST_CASE("mixed stddev grouping states merge across batches including empty partials",
          "[stddev_samp][grouping_sets][physical_grouped_aggregate_merge]")
{
  bool const grouping_sets = GENERATE(false, true);
  bool const split_batches = GENERATE(false, true);
  bool const empty_input   = GENERATE(false, true);
  auto manager             = sirius::test::operator_utils::initialize_memory_manager();
  auto* space              = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  auto stream = default_stream();
  auto mr     = get_resource_ref(*space);
  auto local  = make_mixed_stddev_aggregate(grouping_sets);
  sirius_physical_grouped_aggregate_merge merge(local.get());
  auto const prefix = local->num_output_group_columns();

  std::vector<std::shared_ptr<data_batch>> batches;
  auto add_batch = [&](std::vector<double> const& keys,
                       std::vector<double> const& values,
                       std::vector<bool> const& valid) {
    auto value_batch =
      make_numeric_batch_with_nulls<double>(*space, values, valid, cudf::type_id::FLOAT64);
    auto ro    = value_batch->to_read_only();
    auto table = ro.get_data()->cast<gpu_table_representation>().get_table_view();
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(vector_to_cudf_column<gpu_type_traits<double>>(keys, stream, mr));
    cols.push_back(std::make_unique<cudf::column>(table.column(0), stream, mr));
    batches.push_back(sirius::make_data_batch(std::make_unique<cudf::table>(std::move(cols)),
                                              *space,
                                              stream,
                                              sirius::telemetry::batch_telemetry_info{}));
  };
  constexpr double offset = 1e12;
  if (!empty_input) {
    if (split_batches) {
      add_batch({0, 0, 1, 2}, {offset + 1, offset + 1, 0, 42}, {true, true, false, true});
      add_batch({0, 0, 1}, {offset + 3, offset + 3, 0}, {true, true, false});
    } else {
      add_batch({0, 0, 1, 2, 0, 0, 1},
                {offset + 1, offset + 1, 0, 42, offset + 3, offset + 3, 0},
                {true, true, false, true, true, true, false});
    }
  }
  // A real empty batch must emit a neutral grand-total state. Exercise both the single
  // batch clone/finalization path and the multi-batch merge path for wholly empty input.
  if (empty_input || split_batches) { add_batch({}, {}, {}); }
  if (empty_input && split_batches) { add_batch({}, {}, {}); }

  auto partial = local->execute(pipelineable_operator_data(batches), stream);
  for (auto const& batch : dynamic_cast<pipelineable_operator_data&>(*partial).get_data_batches()) {
    auto ro   = batch->to_read_only();
    auto view = ro.get_data()->cast<gpu_table_representation>().get_table_view();
    REQUIRE(view.num_columns() == prefix + 5);
    for (std::size_t i = 0; i < local->local_types.size(); ++i) {
      REQUIRE(view.column(i).type() == sirius::require_cudf_type(local->local_types[i]));
    }
    cudf::structs_column_view state(view.column(prefix));
    REQUIRE(state.num_children() == 3);
    REQUIRE(state.child(0).type().id() == cudf::type_id::INT64);
    REQUIRE(state.child(1).type().id() == cudf::type_id::FLOAT64);
    REQUIRE(state.child(2).type().id() == cudf::type_id::FLOAT64);
    if (empty_input && grouping_sets) {
      REQUIRE(view.num_rows() == 1);
      REQUIRE(view.column(prefix).null_count() == 0);
      auto count = cudf::get_element(state.child(0), 0, stream, mr);
      REQUIRE(count->is_valid(stream));
      REQUIRE(static_cast<cudf::numeric_scalar<int64_t> const&>(*count).value(stream) == 0);
      for (int child = 1; child < 3; ++child) {
        auto value = cudf::get_element(state.child(child), 0, stream, mr);
        REQUIRE(value->is_valid(stream));
        REQUIRE(static_cast<cudf::numeric_scalar<double> const&>(*value).value(stream) == 0);
      }
    }
  }

  auto result         = merge.execute(*partial, stream);
  auto const& outputs = dynamic_cast<pipelineable_operator_data&>(*result).get_data_batches();
  REQUIRE(outputs.size() == 1);
  auto ro   = outputs[0]->to_read_only();
  auto view = ro.get_data()->cast<gpu_table_representation>().get_table_view();
  REQUIRE(view.num_columns() == prefix + 4);
  REQUIRE(view.num_rows() == (empty_input ? (grouping_sets ? 1 : 0) : (grouping_sets ? 7 : 3)));
  for (int row = 0; row < view.num_rows(); ++row) {
    bool total = false;
    if (grouping_sets) {
      auto id       = cudf::get_element(view.column(1), row, stream, mr);
      total         = static_cast<cudf::numeric_scalar<int32_t> const&>(*id).value(stream) == 2;
      auto grouping = cudf::get_element(view.column(2), row, stream, mr);
      REQUIRE(static_cast<cudf::numeric_scalar<int64_t> const&>(*grouping).value(stream) ==
              (total ? 1 : 0));
    }
    auto key = cudf::get_element(view.column(0), row, stream, mr);
    REQUIRE(key->is_valid(stream) == !total);
    std::vector<double> expected_values;
    if (!empty_input) {
      auto const k =
        total ? -1 : static_cast<cudf::numeric_scalar<double> const&>(*key).value(stream);
      if (total || k == 0) { expected_values = {offset + 1, offset + 1, offset + 3, offset + 3}; }
      if (total || k == 2) { expected_values.push_back(42); }
    }
    auto distinct = cudf::get_element(view.column(prefix + 1), row, stream, mr);
    auto count    = cudf::get_element(view.column(prefix + 3), row, stream, mr);
    REQUIRE(distinct->is_valid(stream));
    REQUIRE(count->is_valid(stream));
    auto unique_values = expected_values;
    std::sort(unique_values.begin(), unique_values.end());
    unique_values.erase(std::unique(unique_values.begin(), unique_values.end()),
                        unique_values.end());
    REQUIRE(static_cast<cudf::numeric_scalar<int64_t> const&>(*distinct).value(stream) ==
            unique_values.size());
    REQUIRE(static_cast<cudf::numeric_scalar<int64_t> const&>(*count).value(stream) ==
            expected_values.size());
    auto avg = cudf::get_element(view.column(prefix + 2), row, stream, mr);
    REQUIRE(avg->is_valid(stream) == !expected_values.empty());
    long double mean = 0;
    for (auto v : expected_values) {
      mean += v;
    }
    if (!expected_values.empty()) {
      mean /= expected_values.size();
      REQUIRE(static_cast<cudf::numeric_scalar<double> const&>(*avg).value(stream) ==
              Approx(static_cast<double>(mean)).epsilon(1e-12));
    }
    auto sd = cudf::get_element(view.column(prefix), row, stream, mr);
    REQUIRE(sd->is_valid(stream) == (expected_values.size() > 1));
    if (expected_values.size() > 1) {
      long double m2 = 0;
      for (auto v : expected_values) {
        m2 += (v - mean) * (v - mean);
      }
      // cuDF's one-pass M2 drifts with offset / spread; DuckDB's Welford drifts more.
      REQUIRE(
        static_cast<cudf::numeric_scalar<double> const&>(*sd).value(stream) ==
        Approx(static_cast<double>(std::sqrt(m2 / (expected_values.size() - 1)))).epsilon(1e-4));
    }
  }
}

TEST_CASE("grouped merge combines the keys that repeat in one batch of a grouped PARTITION",
          "[physical_grouped_aggregate_merge][partition_input_group]")
{
  using Traits = gpu_type_traits<int32_t>;
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space  = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  auto stream = default_stream();
  auto mr     = get_resource_ref(*space);
  auto defs =
    sirius::test::create_aggregate_expressions<Traits>({0, 1}, {"min", "max", "count"}, {2, 2, 2});
  sirius_physical_grouped_aggregate local(
    std::move(defs.output_types), std::move(defs.aggregates), std::move(defs.groups), 4);
  shared_data_repository partials;
  sirius_physical_grouped_aggregate_merge merge(&local);
  // The planner's PARTITION for an aggregate: two keys, so it may group its input batches.
  auto partition = duckdb::make_uniq<sirius_physical_partition>(
    local.types, 4, partition_spec{local.get_output_grouping_indices(), {}, true});
  auto port  = std::make_unique<sirius_physical_operator::port>();
  port->type = MemoryBarrierType::PARTIAL;
  port->repo = &partials;
  partition->add_port("default", std::move(port));
  partition->set_fixed_layout({partition_mode::hash, partition_placement::unpinned(2)});
  auto* const router = partition.get();
  merge.children.push_back(std::move(partition));

  // Two batches of partials, each with every key once; its value is 10 * key0 + key1 + offset.
  for (int32_t const offset : {0, 1000}) {
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(vector_to_cudf_column<Traits>({1, 1, 2, 2}, stream, mr));
    cols.push_back(vector_to_cudf_column<Traits>({1, 2, 1, 2}, stream, mr));
    cols.push_back(vector_to_cudf_column<Traits>(
      {offset + 11, offset + 12, offset + 21, offset + 22}, stream, mr));
    auto batch   = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(cols)),
                                         *space,
                                         stream,
                                         sirius::telemetry::batch_telemetry_info{});
    auto partial = local.execute(pipelineable_operator_data({std::move(batch)}), stream);
    partials.add_data_batch(
      dynamic_cast<pipelineable_operator_data&>(*partial).get_data_batches()[0]);
  }
  auto group = router->get_next_task_input_data();
  REQUIRE(group);
  auto routed = router->execute(*group, stream);
  REQUIRE(router->max_input_batches_per_output() == 2);

  std::set<std::pair<int32_t, int32_t>> seen;
  for (auto const& batch : dynamic_cast<pipelineable_operator_data&>(*routed).get_data_batches()) {
    auto result         = merge.execute(pipelineable_operator_data({batch}), stream);
    auto const& outputs = dynamic_cast<pipelineable_operator_data&>(*result).get_data_batches();
    REQUIRE(outputs.size() == 1);
    auto ro           = outputs[0]->to_read_only();
    auto view         = ro.get_data()->cast<gpu_table_representation>().get_table_view();
    auto const key0   = copy_column_to_host<int32_t>(view.column(0));
    auto const key1   = copy_column_to_host<int32_t>(view.column(1));
    auto const lows   = copy_column_to_host<int32_t>(view.column(2));
    auto const highs  = copy_column_to_host<int32_t>(view.column(3));
    auto const counts = copy_column_to_host<int64_t>(view.column(4));
    for (std::size_t row = 0; row < key0.size(); ++row) {
      CHECK(seen.emplace(key0[row], key1[row]).second);
      CHECK(lows[row] == 10 * key0[row] + key1[row]);
      CHECK(highs[row] == 10 * key0[row] + key1[row] + 1000);
      CHECK(counts[row] == 2);
    }
  }
  CHECK(seen.size() == 4);
}

TEST_CASE("grouped merge sums HUGEINT partials that a grouped PARTITION left in one batch",
          "[physical_grouped_aggregate_merge][partition_input_group][decimal_sum_overflow]")
{
  using Key    = gpu_type_traits<int32_t>;
  auto manager = sirius::test::operator_utils::initialize_memory_manager();
  auto* space  = manager->get_memory_space(Tier::GPU, 0);
  REQUIRE(space);
  auto stream = default_stream();
  auto mr     = get_resource_ref(*space);

  // SELECT k0, k1, SUM(h) ... GROUP BY k0, k1 over a HUGEINT column h.
  auto const hugeint = duckdb::LogicalType::HUGEINT;
  duckdb::vector<sirius::logical_type> output_types;
  duckdb::vector<std::unique_ptr<sirius::ast::node>> groups;
  for (std::size_t key = 0; key < 2; ++key) {
    output_types.push_back(sirius::from_duckdb(Key::logical_type()));
    groups.push_back(sirius::ast::from_duckdb(
      *duckdb::make_uniq<duckdb::BoundReferenceExpression>(Key::logical_type(), key)));
  }
  output_types.push_back(sirius::from_duckdb(hugeint));
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> sum_children;
  sum_children.push_back(duckdb::make_uniq<duckdb::BoundReferenceExpression>(hugeint, 2));
  duckdb::vector<std::unique_ptr<sirius::ast::node>> aggregates;
  aggregates.push_back(
    sirius::ast::from_duckdb(*duckdb::make_uniq<duckdb::BoundAggregateExpression>(
      duckdb::BoundAggregateFunction(sirius::test::MakeDummyAggregate("sum", {hugeint}, hugeint)),
      std::move(sum_children),
      nullptr,
      nullptr,
      duckdb::AggregateType::NON_DISTINCT)));
  sirius_physical_grouped_aggregate local(
    std::move(output_types), std::move(aggregates), std::move(groups), 4);
  shared_data_repository partials;
  sirius_physical_grouped_aggregate_merge merge(&local);
  auto partition = duckdb::make_uniq<sirius_physical_partition>(
    local.types, 4, partition_spec{local.get_output_grouping_indices(), {}, true});
  auto port  = std::make_unique<sirius_physical_operator::port>();
  port->type = MemoryBarrierType::PARTIAL;
  port->repo = &partials;
  partition->add_port("default", std::move(port));
  partition->set_fixed_layout({partition_mode::hash, partition_placement::unpinned(2)});
  auto* const router = partition.get();
  merge.children.push_back(std::move(partition));

  // Two batches of partials for one key, one row each: 2^126 and 2^64, or 2^126 and 2^126 - 1.
  // Their sum fits HUGEINT, the second one exactly; twice the larger one does not.
  constexpr auto big = __int128_t{1} << 126;
  auto const small   = GENERATE(__int128_t{1} << 64, (__int128_t{1} << 126) - 1);
  for (auto const value : {big, small}) {
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(vector_to_cudf_column<Key>({7}, stream, mr));
    cols.push_back(vector_to_cudf_column<Key>({9}, stream, mr));
    auto sum = cudf::make_fixed_width_column(
      cudf::data_type{cudf::type_id::DECIMAL128, 0}, 1, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(sum->mutable_view().data<__int128_t>(),
                       &value,
                       sizeof(value),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    cols.push_back(std::move(sum));
    partials.add_data_batch(sirius::make_data_batch(std::make_unique<cudf::table>(std::move(cols)),
                                                    *space,
                                                    stream,
                                                    sirius::telemetry::batch_telemetry_info{}));
  }
  auto group = router->get_next_task_input_data();
  REQUIRE(group);
  REQUIRE(dynamic_cast<pipelineable_operator_data&>(*group).get_data_batches().size() == 2);
  auto routed = router->execute(*group, stream);
  REQUIRE(router->max_input_batches_per_output() == 2);

  std::vector<__int128_t> sums;
  for (auto const& batch : dynamic_cast<pipelineable_operator_data&>(*routed).get_data_batches()) {
    // No fallback to DuckDB: the merge must not refuse a sum that fits.
    std::unique_ptr<operator_data> result;
    REQUIRE_NOTHROW(result = merge.execute(pipelineable_operator_data({batch}), stream));
    auto const& outputs = dynamic_cast<pipelineable_operator_data&>(*result).get_data_batches();
    REQUIRE(outputs.size() == 1);
    auto ro   = outputs[0]->to_read_only();
    auto view = ro.get_data()->cast<gpu_table_representation>().get_table_view();
    for (auto const sum : copy_column_to_host<__int128_t>(view.column(2))) {
      sums.push_back(sum);
    }
  }
  REQUIRE(sums.size() == 1);
  CHECK(sums[0] == big + small);
}
