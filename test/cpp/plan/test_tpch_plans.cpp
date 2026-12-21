// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

// TPC-H queries stated with the public plan API, as a host that plans its own queries states
// them, and run by Sirius: as one plan on one rank, and on 4 ranks with the plans a StarRocks
// frontend makes for the query, over the loopback exchange. Each plan node is lowered to its
// operator, so what runs is what the plan says; the rows are compared with DuckDB's on the CPU.
//
// The data is the repository's TPC-H tables, copied with DOUBLE in place of DECIMAL.

#include "exchange/fragment_edges.hpp"
#include "exchange/loopback_workers.hpp"
#include "exec/streaming_fragment.hpp"
#include "op/sirius_physical_operator.hpp"
#include "plan/prepare.hpp"
#include "sirius_context.hpp"
#include "tpch_plan_queries.hpp"

#include <catch.hpp>
#include <catch2/catch_approx.hpp>
#include <duckdb.hpp>
#include <duckdb/main/query_result.hpp>
#include <sirius/plan/plan.hpp>
#include <utils/sirius_test_env.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

using sirius::exchange::worker_t;
using sirius::exec::streaming_fragment;
using sirius::plan::execution_bindings;
using sirius::test::exchange_utils::loopback_workers;

namespace {

using namespace sirius::test::tpch_plans;  // NOLINT

using T = sirius::op::SiriusPhysicalOperatorType;

constexpr std::uint32_t kRanks = 4;

/// One plan of a query and the rank that runs it.
struct ranked_plan {
  sirius::Plan plan;
  worker_t rank;
};

/// The rank of each partition of the edges a query sends on.
using edge_ranks = std::map<std::uint32_t, std::vector<worker_t>>;

sirius::exec::fragment_spec spec_of(const sirius::Plan& plan, const execution_bindings& bindings)
{
  const sirius_plan* one[] = {plan.c_plan()};
  auto result              = sirius::plan::prepare(one, bindings);
  if (auto const* refused = std::get_if<sirius::plan::unsupported>(&result)) {
    FAIL(refused->node << ": " << refused->reason);
  }
  return std::move(std::get<sirius::plan::prepared>(result).spec);
}

/// The operator types of @p root and of its first inputs, root first.
std::vector<T> operator_types(const sirius::op::sirius_physical_operator& root)
{
  std::vector<T> types;
  for (auto* node = &root; node;
       node       = node->children.empty() ? nullptr : node->children[0].get()) {
    types.push_back(node->type);
  }
  return types;
}

/// What a run of plans returns: the rows of the result, and the operators that each plan was
/// lowered to, in the order of the plans.
struct run_result {
  std::vector<std::vector<duckdb::Value>> rows;
  std::vector<std::vector<T>> operators;
};

/// Runs @p plans on @p world loopback ranks of one engine, each as a fragment of its own. They
/// are given with each plan after the plans that send on an edge it reads, and the last has the
/// result. One engine admits one fragment at a time, so the plans run in that order: a sender
/// has ended its edge before its reader runs, and the exchange holds what it sent.
run_result run_plans(const std::vector<ranked_plan>& plans,
                     worker_t world,
                     const edge_ranks& ranks_of,
                     const std::string& execution)
{
  auto con        = engine_connection();
  auto sirius_ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  auto& gpu = *sirius_ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
  loopback_workers ranks(world, gpu);

  run_result result;
  result.operators.resize(plans.size());
  con.BeginTransaction();
  {
    std::vector<std::unique_ptr<streaming_fragment>> fragments;
    std::vector<bool> reads;
    std::optional<std::uint64_t> query;
    for (std::size_t i = 0; i < plans.size(); ++i) {
      auto spec = spec_of(
        plans[i].plan, execution_bindings{ranks_of, ranks.all[plans[i].rank].service, execution});
      if (spec.edges) { query = spec.edges->query; }
      reads.push_back(!spec.inputs.empty());
      spec.operators = [operators = std::move(spec.operators),
                        &seen     = result.operators[i]](duckdb::ClientContext& context) {
        auto body = operators(context);
        seen      = operator_types(*body);
        return body;
      };
      fragments.push_back(std::make_unique<streaming_fragment>(*con.context, std::move(spec)));
    }
    // A reader is built before its senders, so its source is attached before their first batch.
    for (std::size_t i = fragments.size(); i-- > 0;) {
      fragments[i]->build();
    }
    for (std::size_t i = 0; i < fragments.size(); ++i) {
      if (!reads[i]) {
        fragments[i]->run();
        continue;
      }
      // A reader that still waits after two minutes lost a row or an end: fail, do not hang.
      auto run = std::async(std::launch::async, [&] { fragments[i]->run(); });
      if (run.wait_for(std::chrono::minutes{2}) != std::future_status::ready) {
        ranks.all[plans[i].rank].service->abort(
          *query, "the test's fragment waited two minutes for its senders");
      }
      run.get();
    }
    result.rows = rows_of(*fragments.back()->take_result());
    if (query) {
      for (worker_t rank = 0; rank < world; ++rank) {
        sirius::exchange::end_query(*ranks.all[rank].service, *query);
      }
    }
  }
  con.Rollback();
  return result;
}

/// The plan of one rank that returns the rows of @p root.
std::vector<ranked_plan> alone(const sirius::Relation& root)
{
  return {{sirius::Plan::from_root(root.output("result").value()).value(), 0}};
}

/// An edge of 4 partitions, one per rank, that 4 plans send on: by the hash of @p keys.
sirius::Port hashed(std::uint32_t edge, std::vector<std::size_t> keys)
{
  return {edge,
          sirius::PartitionScheme::hash,
          sirius::HashFunction::murmur3,
          std::move(keys),
          kRanks,
          kRanks};
}

/// An edge of one partition that 4 plans send on.
sirius::Port gathered(std::uint32_t edge)
{
  return {edge, sirius::PartitionScheme::single, std::nullopt, {}, 1, kRanks};
}

/// An edge of 4 partitions, one per rank, that 4 plans send every row to.
sirius::Port copied(std::uint32_t edge)
{
  return {edge, sirius::PartitionScheme::broadcast, std::nullopt, {}, kRanks, kRanks};
}

/// @p port as the source of states states it: a sink over a partial aggregate states them
/// itself.
sirius::Port with_states(sirius::Port port, std::vector<sirius::AggregateState> states)
{
  port.states = std::move(states);
  return port;
}

sirius::Plan sending(const sirius::Relation& rows, const sirius::Port& port)
{
  return sirius::Plan::from_root(rows.exchange_sink(port).value()).value();
}

sirius::Relation reading(const sirius::Schema& schema,
                         const sirius::Port& port,
                         std::uint32_t partition = 0)
{
  return sirius::Relation::exchange_source(schema, port, partition).value();
}

const std::vector<worker_t> kEveryRank{0, 1, 2, 3};

// ---- Query 12: lineitem joined to orders, two conditional counts by l_shipmode.

sirius::Relation q12_orders(std::vector<sirius::ScanSplit> splits)
{
  using namespace sirius;
  Field columns[] = {{"o_orderkey", DataType::int64, true},
                     {"o_orderpriority", DataType::string, true}};
  return Relation::scan_parquet_splits("orders", splits, Schema::create(columns).value()).value();
}

/// The lineitem rows of query 12, as (l_orderkey, l_shipmode).
sirius::Relation q12_lineitem(std::vector<sirius::ScanSplit> splits)
{
  using namespace sirius;
  Field columns[] = {{"l_orderkey", DataType::int64, true},
                     {"l_shipmode", DataType::string, true},
                     {"l_shipdate", DataType::date32, true},
                     {"l_commitdate", DataType::date32, true},
                     {"l_receiptdate", DataType::date32, true}};
  auto scan =
    Relation::scan_parquet_splits("lineitem", splits, Schema::create(columns).value()).value();
  auto column = [&](std::size_t index) { return scan.column(index).value(); };
  auto text   = [](std::string_view value) { return Expression::literal_string(value).value(); };
  auto date   = [](std::int32_t days) { return Expression::literal_date32(days).value(); };
  auto kept   = column(1)
                .compare(Comparison::equal, text("MAIL"))
                .value()
                .or_(column(1).compare(Comparison::equal, text("SHIP")).value())
                .value()
                .and_(column(3).compare(Comparison::less, column(4)).value())
                .value()
                .and_(column(2).compare(Comparison::less, column(3)).value())
                .value()
                .and_(column(4).compare(Comparison::greater_equal, date(k1994)).value())
                .value()
                .and_(column(4).compare(Comparison::less, date(k1995)).value())
                .value();
  auto rows                      = scan.filter(kept).value();
  NamedExpression kept_columns[] = {{"l_orderkey", rows.column(0).value()},
                                    {"l_shipmode", rows.column(1).value()}};
  return rows.project(kept_columns).value();
}

/// orders probes a hash table of the filtered lineitem, as the frontend planned it, and each
/// joined row adds to one of two counts of its ship mode.
sirius::Relation q12_partial(const sirius::Relation& orders, const sirius::Relation& lineitem)
{
  using namespace sirius;
  std::size_t order_key[] = {0};
  std::size_t line_key[]  = {0};
  auto joined =
    orders.hash_join(lineitem, JoinType::inner, JoinBuildSide::right, order_key, line_key).value();
  auto text     = [](std::string_view value) { return Expression::literal_string(value).value(); };
  auto priority = joined.column(1).value();
  auto high     = priority.compare(Comparison::equal, text("1-URGENT"))
                .value()
                .or_(priority.compare(Comparison::equal, text("2-HIGH")).value())
                .value();
  auto low = priority.compare(Comparison::not_equal, text("1-URGENT"))
               .value()
               .and_(priority.compare(Comparison::not_equal, text("2-HIGH")).value())
               .value();
  auto one                  = Expression::literal_int64(1).value();
  auto zero                 = Expression::literal_int64(0).value();
  NamedExpression columns[] = {{"l_shipmode", joined.column(3).value()},
                               {"high_line", high.case_(one, zero).value()},
                               {"low_line", low.case_(one, zero).value()}};
  std::size_t keys[]        = {0};
  Measure measures[]        = {{AggregateFunction::sum, 1, "high_line_count"},
                               {AggregateFunction::sum, 2, "low_line_count"}};
  return joined.project(columns).value().aggregate(AggregatePhase::partial, keys, measures).value();
}

/// The states that the partial counts of query 12 send.
std::vector<sirius::AggregateState> q12_states()
{
  return {{sirius::AggregateFunction::sum, sirius::DataType::int64},
          {sirius::AggregateFunction::sum, sirius::DataType::int64}};
}

sirius::Relation q12_final(const sirius::Relation& states)
{
  using namespace sirius;
  std::size_t keys[] = {0};
  Measure measures[] = {{AggregateFunction::sum, 1, "high_line_count"},
                        {AggregateFunction::sum, 2, "low_line_count"}};
  return states.aggregate(AggregatePhase::final, keys, measures).value();
}

sirius::Relation q12_sorted(const sirius::Relation& rows)
{
  sirius::SortKey keys[] = {{0}};
  return rows.sort(keys).value();
}

std::vector<std::vector<duckdb::Value>> q12_expected()
{
  auto con = cpu_connection();
  return rows_of(*con.Query(
    "SELECT l_shipmode, "
    "sum(CASE WHEN o_orderpriority = '1-URGENT' OR o_orderpriority = '2-HIGH' THEN 1 ELSE 0 END), "
    "sum(CASE WHEN o_orderpriority <> '1-URGENT' AND o_orderpriority <> '2-HIGH' THEN 1 ELSE 0 "
    "END) FROM read_parquet('" +
    tpch().orders() + "'), read_parquet('" + tpch().lineitem() +
    "') WHERE o_orderkey = l_orderkey AND l_shipmode IN ('MAIL', 'SHIP') AND "
    "l_commitdate < l_receiptdate AND l_shipdate < l_commitdate AND "
    "l_receiptdate >= DATE '1994-01-01' AND l_receiptdate < DATE '1995-01-01' "
    "GROUP BY l_shipmode ORDER BY l_shipmode"));
}

// ---- A runtime filter: lineitem probes a hash table of the few parts of one size, and the
// ---- join builds a filter of their keys for the scan of lineitem.

constexpr std::uint32_t kPartFilter = 1;

/// lineitem as (l_partkey, l_extendedprice): the rows whose part key the filter can match. The
/// scan waits for the right input of the filter's join, or with @p wait never starts at once.
sirius::Relation filtered_lineitem(std::vector<sirius::ScanSplit> splits, sirius::FilterWait wait)
{
  using namespace sirius;
  Field columns[] = {{"l_partkey", DataType::int64, true},
                     {"l_extendedprice", DataType::float64, true}};
  return Relation::scan_parquet_splits("lineitem", splits, Schema::create(columns).value())
    .value()
    .runtime_filter_source(kPartFilter, 0, wait)
    .value();
}

/// The keys of the parts of size 1.
sirius::Relation small_parts(std::vector<sirius::ScanSplit> splits)
{
  using namespace sirius;
  Field columns[] = {{"p_partkey", DataType::int64, true}, {"p_size", DataType::int32, true}};
  auto scan =
    Relation::scan_parquet_splits("part", splits, Schema::create(columns).value()).value();
  auto rows = scan
                .filter(scan.column(1)
                          .value()
                          .compare(Comparison::equal, Expression::literal_int32(1).value())
                          .value())
                .value();
  NamedExpression key[] = {{"p_partkey", rows.column(0).value()}};
  return rows.project(key).value();
}

/// @p lineitem probes @p parts, whose keys the join builds the filter from, and the joined rows
/// are counted and their prices added, in @p phase.
sirius::Relation filtered_totals(const sirius::Relation& lineitem,
                                 const sirius::Relation& parts,
                                 sirius::AggregatePhase phase)
{
  using namespace sirius;
  std::size_t key[]  = {0};
  Measure measures[] = {{AggregateFunction::count_star, 0, "lines"},
                        {AggregateFunction::sum, 1, "price"}};
  return lineitem
    .hash_join(parts.runtime_filter_sink(kPartFilter, 0).value(),
               JoinType::inner,
               JoinBuildSide::right,
               key,
               key)
    .value()
    .aggregate(phase, {}, measures)
    .value();
}

std::vector<std::vector<duckdb::Value>> filtered_expected()
{
  auto con = cpu_connection();
  return rows_of(*con.Query("SELECT count(*), sum(l_extendedprice) FROM read_parquet('" +
                            tpch().lineitem() + "'), read_parquet('" + tpch().part() +
                            "') WHERE l_partkey = p_partkey AND p_size = 1"));
}

/// The final counts of query 12 on each rank, gathered on edge @p to, and the sort of them on
/// rank 3: the plans after the partial counts, which arrive hashed on edge @p from.
void add_q12_finals(std::vector<ranked_plan>& plans,
                    const sirius::Schema& states,
                    std::uint32_t from,
                    std::uint32_t to)
{
  std::optional<sirius::Schema> merged;
  for (worker_t rank = 0; rank < kRanks; ++rank) {
    auto const counts =
      q12_final(reading(states, with_states(hashed(from, {0}), q12_states()), rank));
    merged = counts.schema();
    plans.push_back({sending(counts, gathered(to)), rank});
  }
  plans.push_back(
    {sirius::Plan::from_root(q12_sorted(reading(*merged, gathered(to))).output("result").value())
       .value(),
     3});
}

}  // namespace

TEST_CASE("TPC-H query 6 as one plan returns DuckDB's row", "[plan][tpch_plan]")
{
  auto const whole = q6_final(q6_partial({share_of(tpch().lineitem(), 0, 1)}));
  auto const rows  = run_plans(alone(whole), 1, {}, "q6 alone").rows;
  REQUIRE(rows.size() == 1);
  CHECK(rows[0][0].GetValue<double>() == Catch::Approx(q6_expected()).epsilon(1e-9));
}

TEST_CASE("TPC-H query 6 as plans on 4 ranks returns DuckDB's row", "[plan][tpch_plan]")
{
  // The plans a StarRocks frontend makes for it: 4 scans with a partial sum, gathered to one
  // final sum.
  std::vector<ranked_plan> plans;
  std::optional<sirius::Schema> states;
  for (worker_t rank = 0; rank < kRanks; ++rank) {
    auto const partial = q6_partial({share_of(tpch().lineitem(), rank, kRanks)});
    states             = partial.schema();
    plans.push_back({sending(partial, gathered(1)), rank});
  }
  auto const merged = q6_final(reading(*states, with_states(gathered(1), q6_states())));
  plans.push_back({sirius::Plan::from_root(merged.output("result").value()).value(), 2});

  auto const ran = run_plans(plans, kRanks, {{1, {2}}}, "q6");
  REQUIRE(ran.rows.size() == 1);
  CHECK(ran.rows[0][0].GetValue<double>() == Catch::Approx(q6_expected()).epsilon(1e-9));
  // No second aggregate and no reordering: the partial phase alone, over the project, the
  // filter and the scan, in the plan's order. The final phase is the merge half alone.
  CHECK(ran.operators.front() ==
        std::vector{T::UNGROUPED_AGGREGATE, T::PROJECTION, T::FILTER, T::GPU_SCAN});
  CHECK(ran.operators.back() == std::vector{T::MERGE_AGGREGATE, T::EXCHANGE_SOURCE});
}

TEST_CASE("TPC-H query 1 as one plan returns DuckDB's rows", "[plan][tpch_plan]")
{
  auto const whole    = q1_sorted(q1_final(q1_partial({share_of(tpch().lineitem(), 0, 1)})));
  auto const expected = q1_expected();
  REQUIRE(expected.size() == 4);
  check_rows(run_plans(alone(whole), 1, {}, "q1 alone").rows, expected);
}

TEST_CASE("TPC-H query 1 as plans on 4 ranks returns DuckDB's rows", "[plan][tpch_plan]")
{
  // 4 scans with the partial aggregates, hashed on the keys to 4 final aggregates, gathered to
  // one sort. A StarRocks frontend sorts with the final aggregates and merges the sorted
  // streams at the root; the plan API has no ordered edge yet, so the root sorts.
  std::vector<ranked_plan> plans;
  std::optional<sirius::Schema> states;
  for (worker_t rank = 0; rank < kRanks; ++rank) {
    auto const partial = q1_partial({share_of(tpch().lineitem(), rank, kRanks)});
    states             = partial.schema();
    plans.push_back({sending(partial, hashed(1, {0, 1})), rank});
  }
  REQUIRE(states->size() == 13);
  std::optional<sirius::Schema> merged;
  for (worker_t rank = 0; rank < kRanks; ++rank) {
    auto const final_rows =
      q1_final(reading(*states, with_states(hashed(1, {0, 1}), q1_states()), rank));
    merged = final_rows.schema();
    plans.push_back({sending(final_rows, gathered(2)), rank});
  }
  plans.push_back(
    {sirius::Plan::from_root(q1_sorted(reading(*merged, gathered(2))).output("result").value())
       .value(),
     1});

  auto const ran = run_plans(plans, kRanks, {{1, kEveryRank}, {2, {1}}}, "q1");
  check_rows(ran.rows, q1_expected());
  // A scan's plan and a final aggregate's plan, as the plans state them.
  CHECK(ran.operators[0] == std::vector{T::HASH_GROUP_BY, T::PROJECTION, T::FILTER, T::GPU_SCAN});
  CHECK(ran.operators[kRanks] == std::vector{T::MERGE_GROUP_BY, T::PARTITION, T::EXCHANGE_SOURCE});
}

TEST_CASE("TPC-H query 12 as one plan returns DuckDB's rows", "[plan][tpch_plan]")
{
  auto const whole =
    q12_sorted(q12_final(q12_partial(q12_orders({share_of(tpch().orders(), 0, 1)}),
                                     q12_lineitem({share_of(tpch().lineitem(), 0, 1)}))));
  auto const plans = alone(whole);

  // The inputs of the join are the plan's: orders, read as it is, probes; the filtered lineitem
  // builds. Nothing is swapped.
  {
    auto con = engine_connection();
    con.BeginTransaction();
    auto const body  = spec_of(plans[0].plan, execution_bindings{}).operators(*con.context);
    auto const* join = body.get();
    while (join->type != T::HASH_JOIN) {
      REQUIRE(join->children.size() == 1);
      join = join->children[0].get();
    }
    REQUIRE(join->children.size() == 2);
    auto const probe = operator_types(*join->children[0]);
    auto const build = operator_types(*join->children[1]);
    CHECK(probe.back() == T::GPU_SCAN);
    CHECK(std::find(probe.begin(), probe.end(), T::FILTER) == probe.end());
    CHECK(build.back() == T::GPU_SCAN);
    CHECK(std::find(build.begin(), build.end(), T::FILTER) != build.end());
    con.Rollback();
  }

  auto const expected = q12_expected();
  REQUIRE(expected.size() == 2);
  check_rows(run_plans(plans, 1, {}, "q12 alone").rows, expected);
}

TEST_CASE("TPC-H query 12 as plans on 4 ranks returns DuckDB's rows", "[plan][tpch_plan]")
{
  // The plans a StarRocks frontend makes for it: 4 scans of orders and 4 of lineitem, each
  // hashed on the order key to 4 joins with the partial counts, hashed on the ship mode to 4
  // final counts, gathered to the root, which sorts (see query 1).
  std::vector<ranked_plan> plans;
  std::optional<sirius::Schema> orders;
  std::optional<sirius::Schema> lines;
  for (worker_t rank = 0; rank < kRanks; ++rank) {
    auto const scan = q12_orders({share_of(tpch().orders(), rank, kRanks)});
    orders          = scan.schema();
    plans.push_back({sending(scan, hashed(1, {0})), rank});
  }
  for (worker_t rank = 0; rank < kRanks; ++rank) {
    auto const rows = q12_lineitem({share_of(tpch().lineitem(), rank, kRanks)});
    lines           = rows.schema();
    plans.push_back({sending(rows, hashed(2, {0})), rank});
  }
  std::optional<sirius::Schema> states;
  for (worker_t rank = 0; rank < kRanks; ++rank) {
    auto const partial =
      q12_partial(reading(*orders, hashed(1, {0}), rank), reading(*lines, hashed(2, {0}), rank));
    states = partial.schema();
    plans.push_back({sending(partial, hashed(3, {0})), rank});
  }
  add_q12_finals(plans, *states, 3, 4);

  auto const ran =
    run_plans(plans, kRanks, {{1, kEveryRank}, {2, kEveryRank}, {3, kEveryRank}, {4, {3}}}, "q12");
  check_rows(ran.rows, q12_expected());
  // The final counts are sums of Int64 values: under the cast to the Int64 the plan states.
  CHECK(ran.operators[3 * kRanks] ==
        std::vector{T::PROJECTION, T::MERGE_GROUP_BY, T::PARTITION, T::EXCHANGE_SOURCE});
}

TEST_CASE("TPC-H query 12 with a broadcast build side on 4 ranks returns DuckDB's rows",
          "[plan][tpch_plan]")
{
  // The plans a StarRocks 4.1.8 frontend makes for it over Iceberg tables: 4 scans of lineitem,
  // each broadcast to 4 joins; each join probes with its own scan of orders.
  std::vector<ranked_plan> plans;
  std::optional<sirius::Schema> lines;
  for (worker_t rank = 0; rank < kRanks; ++rank) {
    auto const rows = q12_lineitem({share_of(tpch().lineitem(), rank, kRanks)});
    lines           = rows.schema();
    plans.push_back({sending(rows, copied(1)), rank});
  }
  std::optional<sirius::Schema> states;
  for (worker_t rank = 0; rank < kRanks; ++rank) {
    auto const partial = q12_partial(q12_orders({share_of(tpch().orders(), rank, kRanks)}),
                                     reading(*lines, copied(1), rank));
    states             = partial.schema();
    plans.push_back({sending(partial, hashed(2, {0})), rank});
  }
  add_q12_finals(plans, *states, 2, 3);

  check_rows(
    run_plans(plans, kRanks, {{1, kEveryRank}, {2, kEveryRank}, {3, {3}}}, "q12 broadcast").rows,
    q12_expected());
}

TEST_CASE("a scan that never waits for its runtime filter returns DuckDB's rows on 4 ranks",
          "[plan][tpch_plan]")
{
  using namespace sirius;
  // 4 scans of part, each broadcast to 4 joins; each join probes with its own scan of lineitem,
  // whose source states FilterWait::never: it starts at once and applies the filter to what it
  // reads after the filter arrives. The filter drops no row that the join matches, so the rows
  // are the same however early the scan reads.
  std::vector<ranked_plan> plans;
  std::optional<Schema> parts;
  for (worker_t rank = 0; rank < kRanks; ++rank) {
    auto const rows = small_parts({share_of(tpch().part(), rank, kRanks)});
    parts           = rows.schema();
    plans.push_back({sending(rows, copied(1)), rank});
  }
  std::optional<Schema> states;
  for (worker_t rank = 0; rank < kRanks; ++rank) {
    auto const partial = filtered_totals(
      filtered_lineitem({share_of(tpch().lineitem(), rank, kRanks)}, FilterWait::never),
      reading(*parts, copied(1), rank),
      AggregatePhase::partial);
    states = partial.schema();
    plans.push_back({sending(partial, gathered(2)), rank});
  }
  Measure merged[] = {{AggregateFunction::count_star, 0, "lines"},
                      {AggregateFunction::sum, 1, "price"}};
  auto const totals =
    reading(
      *states,
      with_states(gathered(2),
                  {{AggregateFunction::count_star}, {AggregateFunction::sum, DataType::float64}}))
      .aggregate(AggregatePhase::final, {}, merged)
      .value();
  plans.push_back({Plan::from_root(totals.output("result").value()).value(), 3});

  auto const ran = run_plans(plans, kRanks, {{1, kEveryRank}, {2, {3}}}, "filtered");
  check_rows(ran.rows, filtered_expected());
  // The scan of each join's plan is under the filter's endpoint.
  for (worker_t rank = 0; rank < kRanks; ++rank) {
    auto const& operators = ran.operators[kRanks + rank];
    REQUIRE(operators.size() > 2);
    CHECK(operators.back() == T::GPU_SCAN);
    CHECK(operators[operators.size() - 2] == T::DYNAMIC_FILTER);
  }
}

TEST_CASE("a runtime filter that crosses the plans of one fragment returns DuckDB's rows",
          "[plan][tpch_plan]")
{
  using namespace sirius;
  // The plans of one rank: a scan of the small parts, a scan of lineitem under the filter, and
  // the join that reads both edges and builds the filter. The join's plan publishes the keys
  // of the parts to the scan of the lineitem plan, which waits for them.
  auto const parts      = small_parts({share_of(tpch().part(), 0, 1)});
  auto const lines      = filtered_lineitem({share_of(tpch().lineitem(), 0, 1)}, FilterWait::build);
  auto const sent_parts = sending(parts, Port{1});
  auto const sent_lines = sending(lines, Port{2});
  auto const joined     = Plan::from_root(filtered_totals(reading(lines.schema(), Port{2}),
                                                      reading(parts.schema(), Port{1}),
                                                      AggregatePhase::single)
                                        .output("result")
                                        .value())
                        .value();

  auto con        = engine_connection();
  auto sirius_ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  loopback_workers ranks(
    1, *sirius_ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0));
  auto const pushed_before = sirius_ctx->get_dynamic_filter_stats().snapshot().filters_pushed;
  std::vector<std::vector<duckdb::Value>> rows;
  con.BeginTransaction();
  {
    const sirius_plan* plans[] = {joined.c_plan(), sent_lines.c_plan(), sent_parts.c_plan()};
    auto result                = sirius::plan::prepare(
      plans, execution_bindings{{{1, {0}}, {2, {0}}}, ranks.all[0].service, "crossing filter"});
    REQUIRE(std::holds_alternative<sirius::plan::prepared>(result));
    auto spec        = std::move(std::get<sirius::plan::prepared>(result).spec);
    auto const query = spec.edges->query;
    streaming_fragment fragment(*con.context, std::move(spec));
    fragment.build();
    auto run = std::async(std::launch::async, [&] { fragment.run(); });
    if (run.wait_for(std::chrono::minutes{2}) != std::future_status::ready) {
      ranks.all[0].service->abort(query, "the test's fragment waited two minutes for itself");
    }
    run.get();
    rows = rows_of(*fragment.take_result());
    sirius::exchange::end_query(*ranks.all[0].service, query);
  }
  con.Rollback();

  check_rows(rows, filtered_expected());
  // The join published its filter to the scan of the other plan.
  CHECK(sirius_ctx->get_dynamic_filter_stats().snapshot().filters_pushed > pushed_before);
}
