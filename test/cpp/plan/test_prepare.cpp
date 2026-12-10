// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

// Plans built with the C++ plan wrapper, prepared as streaming fragments and run on the ranks of
// one process over the loopback fabric.

#include "exchange/fragment_edges.hpp"
#include "exchange/loopback_workers.hpp"
#include "exchange/transport.hpp"
#include "exec/streaming_fragment.hpp"
#include "expression/ast/node.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_nested_loop_join.hpp"
#include "op/sirius_physical_operator.hpp"
#include "plan/prepare.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/main/query_result.hpp>
#include <sirius/plan/plan.hpp>
#include <unistd.h>
#include <utils/sirius_test_env.hpp>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using sirius::exec::streaming_fragment;
using sirius::plan::execution_bindings;
using sirius::plan::prepare;
using sirius::plan::prepared;
using sirius::plan::unsupported;
using sirius::test::exchange_utils::loopback_workers;

namespace {

using T = sirius::op::SiriusPhysicalOperatorType;

/// The fragment spec of @p plans, which the engine runs.
sirius::exec::fragment_spec spec_of(std::span<const sirius_plan* const> plans,
                                    const execution_bindings& bindings)
{
  auto result = prepare(plans, bindings);
  if (auto const* refused = std::get_if<unsupported>(&result)) {
    FAIL(refused->node << ": " << refused->reason);
  }
  return std::move(std::get<prepared>(result).spec);
}

sirius::exec::fragment_spec spec_of(const sirius::Plan& plan, const execution_bindings& bindings)
{
  const sirius_plan* one[] = {plan.c_plan()};
  return spec_of(one, bindings);
}

/// The node of @p plans that the engine does not run, and why.
unsupported refusal_of(std::span<const sirius_plan* const> plans,
                       const execution_bindings& bindings)
{
  auto result = prepare(plans, bindings);
  REQUIRE(std::holds_alternative<unsupported>(result));
  return std::get<unsupported>(result);
}

unsupported refusal_of(const sirius::PlanNode& root, const execution_bindings& bindings = {})
{
  auto const plan          = sirius::Plan::from_root(root).value();
  const sirius_plan* one[] = {plan.c_plan()};
  return refusal_of(one, bindings);
}

sirius::Plan plan_of(const sirius::PlanNode& root) { return sirius::Plan::from_root(root).value(); }

std::string data_path(const char* table)
{
  return (std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/integration/data/parquet" /
          (std::string(table) + ".parquet"))
    .string();
}

sirius::Schema schema_of(std::span<const sirius::Field> fields)
{
  return sirius::Schema::create(fields).value();
}

/// `l_returnflag` of @p splits of lineitem.
sirius::PlanNode flags(std::vector<sirius::ScanSplit> splits)
{
  sirius::Field fields[] = {{"l_returnflag", sirius::DataType::string, true}};
  return sirius::PlanNode::scan_parquet_splits("lineitem", splits, schema_of(fields)).value();
}

/// The number of rows of @p input per value of its first column, in the single phase.
sirius::PlanNode counted(const sirius::PlanNode& input)
{
  std::size_t keys[]      = {0};
  sirius::Measure count[] = {{sirius::AggregateFunction::count_star, 0, "cnt"}};
  return input.aggregate(sirius::AggregatePhase::single, keys, count).value();
}

/// An exchange source of @p port that receives `l_returnflag`.
sirius::PlanNode flags_from(const sirius::Port& port, std::uint32_t partition = 0)
{
  return sirius::PlanNode::exchange_source(
           flags({{"/data/a.parquet", 0, 1}}).schema(), port, partition)
    .value();
}

sirius::Port hash_port(std::uint32_t edge, std::uint32_t partitions, std::uint32_t senders = 1)
{
  return {
    edge, sirius::PartitionScheme::hash, sirius::HashFunction::murmur3, {0}, partitions, senders};
}

/// An exchange source of the single partition of edge @p edge that receives the counts.
sirius::PlanNode counts_from(std::uint32_t edge)
{
  sirius::Field fields[] = {{"l_returnflag", sirius::DataType::string, true},
                            {"cnt", sirius::DataType::int64, false}};
  return sirius::PlanNode::exchange_source(schema_of(fields), sirius::Port{edge}, 0).value();
}

/// The plans of one process that count the rows of lineitem by `l_returnflag`: the leaf sends
/// the flags of its splits on edge 3, the next counts them and sends the counts on edge 5, and
/// the root returns what arrives on edge 5.
struct count_plans {
  sirius::Plan leaf;
  sirius::Plan counting =
    plan_of(counted(flags_from(hash_port(3, 1))).exchange_sink(sirius::Port{5}).value());
  sirius::Plan root = plan_of(counts_from(5).output("result").value());

  explicit count_plans(std::vector<sirius::ScanSplit> splits)
    : leaf(plan_of(flags(std::move(splits)).exchange_sink(hash_port(3, 1)).value()))
  {
  }
};

/// Key to count, as a `(VARCHAR, BIGINT)` result holds them. A key in two rows fails the test.
std::map<std::string, std::int64_t> counts(duckdb::QueryResult& result)
{
  std::map<std::string, std::int64_t> rows;
  for (auto& chunk : result.Collection().Chunks()) {
    for (duckdb::idx_t row = 0; row < chunk.size(); ++row) {
      auto const key = chunk.GetValue(0, row).ToString();
      INFO("key " << key);
      REQUIRE(rows.emplace(key, std::stoll(chunk.GetValue(1, row).ToString())).second);
    }
  }
  return rows;
}

/// The value of a result of one BIGINT.
std::int64_t only_value(duckdb::QueryResult& result)
{
  REQUIRE(result.Collection().Count() == 1);
  for (auto& chunk : result.Collection().Chunks()) {
    return chunk.GetValue(0, 0).GetValue<std::int64_t>();
  }
  return 0;
}

std::int64_t total(const std::map<std::string, std::int64_t>& rows)
{
  std::int64_t sum = 0;
  for (auto const& [key, count] : rows) {
    sum += count;
  }
  return sum;
}

/// One engine, with a connection for the fragments and DuckDB's own answers on the CPU.
struct engine {
  duckdb::Connection con;
  duckdb::Connection reference;

  engine() : con(connection()), reference(connection())
  {
    REQUIRE_FALSE(reference.Query("SET gpu_execution = false")->HasError());
  }

  static duckdb::Connection connection()
  {
    REQUIRE(sirius::test::g_integration_env != nullptr);
    if (!sirius::test::g_integration_env->is_active()) {
      sirius::test::g_integration_env->resume();
    }
    return sirius::test::g_integration_env->make_connection();
  }

  [[nodiscard]] cucascade::memory::memory_space& gpu() const
  {
    auto ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    return *ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
  }

  /// DuckDB's rows for @p sql.
  duckdb::unique_ptr<duckdb::QueryResult> answer(const std::string& sql)
  {
    auto result = reference.Query(sql);
    REQUIRE_FALSE(result->HasError());
    return result;
  }

  /// Runs @p body in a transaction, as build() and run() need, and rolls it back.
  template <typename Body>
  void in_transaction(Body&& body)
  {
    con.BeginTransaction();
    try {
      body();
    } catch (...) {
      con.Rollback();
      throw;
    }
    con.Rollback();
  }

  /// The operators that @p plan lowers to.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> operators_of(const sirius::Plan& plan)
  {
    return spec_of(plan, execution_bindings{}).operators(*con.context);
  }
};

/// The rows that @p plan, which has no port, returns on @p one.
duckdb::unique_ptr<duckdb::QueryResult> result_of(engine& one, const sirius::Plan& plan)
{
  duckdb::unique_ptr<duckdb::QueryResult> result;
  one.in_transaction([&] {
    streaming_fragment fragment(*one.con.context, spec_of(plan, execution_bindings{}));
    fragment.build();
    fragment.run();
    result = fragment.take_result();
  });
  REQUIRE_FALSE(result->HasError());
  return result;
}

/// The rows of @p result, each as its values' text.
std::vector<std::vector<std::string>> rows_of(duckdb::QueryResult& result)
{
  std::vector<std::vector<std::string>> rows;
  for (auto& chunk : result.Collection().Chunks()) {
    for (duckdb::idx_t row = 0; row < chunk.size(); ++row) {
      auto& values = rows.emplace_back();
      for (duckdb::idx_t column = 0; column < chunk.ColumnCount(); ++column) {
        values.push_back(chunk.GetValue(column, row).ToString());
      }
    }
  }
  return rows;
}

/// A Parquet file of the rows of a query, written by DuckDB and removed with this object.
struct parquet_file {
  std::string path;

  parquet_file(engine& one, const std::string& name, const std::string& select)
    : path((std::filesystem::temp_directory_path() /
            ("sirius_prepare_" + std::to_string(::getpid()) + "_" + name + ".parquet"))
             .string())
  {
    one.answer("COPY (" + select + ") TO '" + path + "' (FORMAT parquet)");
  }
  parquet_file(const parquet_file&)            = delete;
  parquet_file& operator=(const parquet_file&) = delete;
  ~parquet_file() { std::filesystem::remove(path); }
};

/// Runs @p fragment. Should it still wait for its senders after a minute, aborts its execution on
/// @p service, so a lost row or end fails the test instead of hanging it.
void run_within_a_minute(streaming_fragment& fragment,
                         sirius::exchange::exchange_service& service,
                         std::uint64_t query)
{
  auto run = std::async(std::launch::async, [&] { fragment.run(); });
  if (run.wait_for(std::chrono::minutes{1}) != std::future_status::ready) {
    service.abort(query, "the test's fragment waited a minute for its senders");
  }
  run.get();
}

/// The bindings of rank @p rank of @p ranks for execution @p id.
execution_bindings bindings_of(loopback_workers& ranks,
                               sirius::exchange::worker_t rank,
                               std::string id,
                               std::map<std::uint32_t, std::vector<sirius::exchange::worker_t>> to)
{
  return {std::move(to), ranks.all[rank].service, std::move(id)};
}

/// The scan under the CONCAT and PARTITION that the planner puts under each side of a join.
const sirius::op::sirius_physical_operator& partitioned_scan(
  const sirius::op::sirius_physical_operator& side)
{
  REQUIRE(side.type == T::CONCAT);
  REQUIRE(side.children[0]->type == T::PARTITION);
  REQUIRE(side.children[0]->children[0]->type == T::GPU_SCAN);
  return *side.children[0]->children[0];
}

/// Split scans of customer and orders with the columns a join case needs.
struct join_inputs {
  sirius::PlanNode customer;
  sirius::PlanNode orders;

  join_inputs(std::span<const sirius::Field> customer_fields,
              std::span<const sirius::Field> order_fields)
    : customer(scan("customer", customer_fields)), orders(scan("orders", order_fields))
  {
  }

  static sirius::PlanNode scan(const char* table, std::span<const sirius::Field> fields)
  {
    sirius::ScanSplit splits[] = {{data_path(table), 0, 100}};
    return sirius::PlanNode::scan_parquet_splits(table, splits, schema_of(fields)).value();
  }
};

const sirius::Field custkey{"c_custkey", sirius::DataType::int64, true};
const sirius::Field name{"c_name", sirius::DataType::string, true};
const sirius::Field order_custkey{"o_custkey", sirius::DataType::int64, true};
const sirius::Field orderkey{"o_orderkey", sirius::DataType::int64, true};

}  // namespace

TEST_CASE("a plan's ports lower to the exchange edges of its fragment", "[plan][lower_plan]")
{
  using namespace sirius;
  auto const leaf = plan_of(
    flags({{"/data/a.parquet", 0, 100}, {"/data/b.parquet", 50, 10}, {"/data/a.parquet", 100, 8}})
      .exchange_sink(hash_port(3, 2))
      .value());
  execution_bindings bindings;
  bindings.edge_ranks[3] = {2, 0};
  bindings.execution_id  = "a";
  auto const sent        = spec_of(leaf, bindings);
  CHECK(sent.operators);
  CHECK_FALSE(sent.plan_source);
  REQUIRE(sent.exchange_output.has_value());
  CHECK(sent.exchange_output->exchange_id == 3);
  CHECK(sent.exchange_output->routing.routing == op::exchange_spec::mode::hash);
  CHECK(sent.exchange_output->routing.key_columns == std::vector<int>{0});
  // Partition p goes to edge_ranks[3][p].
  CHECK(sent.exchange_output->routing.targets == std::vector<exchange::worker_t>{2, 0});
  CHECK(sent.inputs.empty());

  // The exchange's number of the execution is the FNV-1a 64 hash of its id (0xaf63dc4c8601ec8c
  // for "a"), reduced to the numbers a stream id keeps: every process computes the same.
  REQUIRE(sent.edges.has_value());
  CHECK(sent.edges->query == 0xaf63dc4c8601ec8cULL % (exchange::distributed_query_limit - 1) + 1);
  bindings.edge_ranks[3] = {1, 3};
  CHECK(spec_of(leaf, bindings).edges->query == sent.edges->query);
  bindings.execution_id = "b";
  CHECK(spec_of(leaf, bindings).edges->query != sent.edges->query);

  // A source ends after the senders its port counts, and its stream is its edge.
  auto const reader = plan_of(counted(flags_from(hash_port(3, 2, 4), 1)).output("result").value());
  auto const read   = spec_of(reader, bindings);
  CHECK_FALSE(read.exchange_output.has_value());
  REQUIRE(read.inputs.contains(3));
  auto const& input = read.inputs.at(3);
  CHECK(input.names == std::vector<std::string>{"l_returnflag"});
  REQUIRE(input.exchange.has_value());
  CHECK(input.exchange->exchange_id == 3);
  CHECK(input.exchange->sender_count == 4);

  // A SINGLE port sends every row to the rank of its one partition, and a BROADCAST port every
  // row to the rank of each partition.
  auto const lines       = flags({{"/data/a.parquet", 0, 100}});
  bindings.edge_ranks[5] = {1};
  auto const gathered    = spec_of(plan_of(lines.exchange_sink(Port{5}).value()), bindings);
  CHECK(gathered.exchange_output->routing.routing == op::exchange_spec::mode::gather);
  CHECK(gathered.exchange_output->routing.target == 1);
  bindings.edge_ranks[6] = {0, 2, 1};
  auto const copied      = spec_of(
    plan_of(lines.exchange_sink(Port{6, PartitionScheme::broadcast, std::nullopt, {}, 3}).value()),
    bindings);
  CHECK(copied.exchange_output->routing.routing == op::exchange_spec::mode::broadcast);
  CHECK(copied.exchange_output->routing.targets == std::vector<exchange::worker_t>{0, 2, 1});

  // A plan without ports needs neither an execution id nor edges.
  CHECK_FALSE(spec_of(plan_of(lines), execution_bindings{}).edges.has_value());
}

TEST_CASE("prepare() throws on bindings and sets of plans that the caller got wrong",
          "[plan][lower_plan]")
{
  using namespace sirius;
  using invalid          = sirius::invalid_input_exception;
  auto const lines       = flags({{"/data/a.parquet", 0, 100}});
  auto const leaf        = plan_of(lines.exchange_sink(hash_port(3, 2)).value());
  auto const prepare_one = [](const Plan& plan, const execution_bindings& bindings) {
    const sirius_plan* one[] = {plan.c_plan()};
    return prepare(one, bindings);
  };
  auto const prepare_two =
    [](const Plan& first, const Plan& second, const execution_bindings& bindings) {
      const sirius_plan* two[] = {first.c_plan(), second.c_plan()};
      return prepare(two, bindings);
    };
  execution_bindings bindings;
  bindings.execution_id = "q";

  CHECK_THROWS_AS(prepare({}, bindings), invalid);

  // A sink needs a rank for each partition of its edge.
  CHECK_THROWS_AS(prepare_one(leaf, bindings), invalid);
  bindings.edge_ranks[3] = {1};
  CHECK_THROWS_WITH(prepare_one(leaf, bindings), ContainsSubstring("edge 3 has 2 partitions"));
  bindings.edge_ranks[3] = {1, 2, 3};
  CHECK_THROWS_AS(prepare_one(leaf, bindings), invalid);
  bindings.edge_ranks[3] = {1, 2};
  CHECK_NOTHROW(prepare_one(leaf, bindings));

  // Ports name streams of the execution, which its id numbers.
  bindings.execution_id.clear();
  CHECK_THROWS_WITH(prepare_one(leaf, bindings), ContainsSubstring("the id of their execution"));
  bindings.execution_id = "q";

  // One fragment has one result and one sender per edge.
  auto const result = plan_of(lines.output("result").value());
  CHECK_THROWS_WITH(prepare_two(result, plan_of(lines), bindings),
                    ContainsSubstring("two plans have a result"));
  CHECK_THROWS_WITH(prepare_two(leaf, leaf, bindings),
                    ContainsSubstring("two plans send on edge 3"));

  // Two plans that each read what the other sends.
  bindings.edge_ranks = {{1, {0}}, {2, {0}}};
  auto const there    = plan_of(flags_from(Port{1}).exchange_sink(Port{2}).value());
  auto const back     = plan_of(flags_from(Port{2}).exchange_sink(Port{1}).value());
  CHECK_THROWS_AS(prepare_two(there, back, bindings), invalid);
  CHECK_THROWS_WITH(prepare_two(there, back, bindings), ContainsSubstring("in a circle"));
  // The circle is refused beside a plan with a result as well.
  const sirius_plan* three[] = {there.c_plan(), back.c_plan(), result.c_plan()};
  CHECK_THROWS_WITH(prepare(three, bindings), ContainsSubstring("in a circle"));
  // A plan that reads the edge it sends on is a circle of one.
  auto const self = plan_of(flags_from(Port{1}).exchange_sink(Port{1}).value());
  CHECK_THROWS_WITH(prepare_one(self, bindings), ContainsSubstring("in a circle"));
  CHECK_THROWS_WITH(prepare_two(self, result, bindings), ContainsSubstring("in a circle"));
}

TEST_CASE("prepare() returns the node that the engine cannot run, and why", "[plan][lower_plan]")
{
  using namespace sirius;
  auto const lines  = flags({{"/data/a.parquet", 0, 100}});
  std::size_t key[] = {0};

  auto refused =
    refusal_of(PlanNode::scan_parquet("s3://bucket/lineitem.parquet", lines.schema()).value());
  CHECK(refused.node == "ParquetScan");
  CHECK_THAT(refused.reason, ContainsSubstring("S3 object"));

  refused = refusal_of(lines.runtime_filter_sink(7, 0).value());
  CHECK(refused.node == "RuntimeFilterSink");
  refused = refusal_of(counted(lines.runtime_filter_source(7, 0, FilterWait::never).value()));
  CHECK(refused.node == "RuntimeFilterSource");

  // The engine builds a join from its right input.
  auto const others = flags({{"/data/b.parquet", 0, 100}});
  for (auto const side : {JoinBuildSide::auto_, JoinBuildSide::left}) {
    auto const expected = side == JoinBuildSide::auto_ ? "AUTO" : "LEFT";
    refused = refusal_of(lines.hash_join(others, JoinType::left_semi, side, key, key).value());
    CHECK(refused.node == "HashJoin");
    CHECK_THAT(refused.reason, ContainsSubstring(expected));
    Field other[] = {{"flag", DataType::string, true}};
    refused =
      refusal_of(lines
                   .nested_loop_join(
                     PlanNode::scan_parquet_splits(
                       "other", std::vector<ScanSplit>{{"/data/b.parquet", 0, 9}}, schema_of(other))
                       .value(),
                     side)
                   .value());
    CHECK(refused.node == "NestedLoopJoin");
    CHECK_THAT(refused.reason, ContainsSubstring(expected));
  }

  // An edge is a stream of the execution, and a stream id numbers 2^20 of them.
  auto const wide = std::uint32_t{1} << exchange::query_stream_bits;
  execution_bindings bindings;
  bindings.execution_id     = "q";
  bindings.edge_ranks[wide] = {0};
  refused                   = refusal_of(lines.exchange_sink(Port{wide}).value(), bindings);
  CHECK(refused.node == "ExchangeSink");
  CHECK_THAT(refused.reason, ContainsSubstring("does not fit a stream id"));
  refused = refusal_of(flags_from(Port{wide}), bindings);
  CHECK(refused.node == "ExchangeSource");
  CHECK_THAT(refused.reason, ContainsSubstring("does not fit a stream id"));

  // The engine sends a partition of an edge to a rank of its own.
  bindings.edge_ranks[3] = {1, 1};
  refused                = refusal_of(lines.exchange_sink(hash_port(3, 2)).value(), bindings);
  CHECK(refused.node == "ExchangeSink");
  CHECK_THAT(refused.reason, ContainsSubstring("two partitions to one rank"));

  // A process reads an edge with one source.
  refused = refusal_of(
    flags_from(hash_port(3, 2), 0)
      .hash_join(
        flags_from(hash_port(3, 2), 1), JoinType::left_semi, JoinBuildSide::right, key, key)
      .value(),
    bindings);
  CHECK(refused.node == "ExchangeSource");
  CHECK_THAT(refused.reason, ContainsSubstring("edge 3 is read by two exchange sources"));

  // Two plans that only send, and that no edge joins, are not one fragment: the first has no
  // exchange source of a later plan to run under.
  bindings.edge_ranks      = {{3, {1}}, {4, {1}}};
  auto const first         = plan_of(lines.exchange_sink(Port{3}).value());
  auto const second        = plan_of(others.exchange_sink(Port{4}).value());
  const sirius_plan* two[] = {first.c_plan(), second.c_plan()};
  refused                  = refusal_of(two, bindings);
  CHECK(refused.node == "ExchangeSink");
  CHECK_THAT(refused.reason, ContainsSubstring("edge 3 is read by no plan of this process"));
}

TEST_CASE("a prepared fragment builds without an error that its plans cause", "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  loopback_workers ranks(2, one.gpu());
  Field fields[]     = {{"l_shipdate", DataType::date32, true},
                        {"l_discount", DataType::float64, true},
                        {"l_returnflag", DataType::string, true}};
  ScanSplit splits[] = {{data_path("lineitem"), 0, 100}};
  auto const lines   = PlanNode::scan_parquet_splits("lineitem", splits, schema_of(fields)).value();

  // Every column type of a plan is a hash key of a port: build() refuses none.
  one.in_transaction([&] {
    for (std::size_t const key : {0, 1, 2}) {
      INFO("hash key " << fields[key].name);
      auto const sink =
        lines.exchange_sink({3, PartitionScheme::hash, HashFunction::murmur3, {key}, 2, 1}).value();
      streaming_fragment fragment(
        *one.con.context, spec_of(plan_of(sink), bindings_of(ranks, 0, "keys", {{3, {0, 1}}})));
      CHECK_NOTHROW(fragment.build());
    }
  });

  // A rank that is not in the exchange's world is the caller's error, and prepare() throws it.
  auto const gathered        = plan_of(lines.exchange_sink(Port{3}).value());
  const sirius_plan* plans[] = {gathered.c_plan()};
  CHECK_THROWS_WITH(prepare(plans, bindings_of(ranks, 0, "keys", {{3, {2}}})),
                    ContainsSubstring("rank 2, which is not one of the 2 ranks"));

  // A source ends when one sender per rank has ended its edge. An edge with more senders than
  // the exchange has ranks is refused by prepare(), where build() would throw.
  auto const refused =
    refusal_of(flags_from(hash_port(3, 2, 3)), bindings_of(ranks, 1, "keys", {}));
  CHECK(refused.node == "ExchangeSource");
  CHECK_THAT(refused.reason, ContainsSubstring("edge 3 has 3 senders"));
}

TEST_CASE("a scan of one local Parquet file reads the whole file", "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  auto const path  = data_path("lineitem");
  auto const whole = counts(*one.answer("SELECT l_returnflag, count(*) FROM read_parquet('" + path +
                                        "') GROUP BY l_returnflag"));
  REQUIRE(whole.size() > 1);

  Field fields[] = {{"l_returnflag", DataType::string, true}};
  // The root is the aggregate itself: its rows are the result, as an output's are.
  auto const plan = plan_of(counted(PlanNode::scan_parquet(path, schema_of(fields)).value()));
  one.in_transaction([&] {
    streaming_fragment fragment(*one.con.context, spec_of(plan, execution_bindings{}));
    fragment.build();
    fragment.run();
    auto result = fragment.take_result();
    REQUIRE_FALSE(result->HasError());
    CHECK(counts(*result) == whole);
  });
}

TEST_CASE("a sum goes to the node above it in the type its plan states", "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  parquet_file const numbers(
    one, "numbers", "SELECT * FROM (VALUES (7::BIGINT, 1::BIGINT), (7, 2)) AS t(k, v)");
  Field fields[]  = {{"k", DataType::int64, true}, {"v", DataType::int64, true}};
  auto const scan = PlanNode::scan_parquet(numbers.path, schema_of(fields)).value();

  // The engine adds Int64 values up in 128 bits. The outer sum reads the inner one's result,
  // which is the Int64 the plan states.
  Measure of_values[] = {{AggregateFunction::sum, 1, "total"}};
  Measure of_sums[]   = {{AggregateFunction::sum, 0, "total"}};
  auto const twice    = scan.aggregate(AggregatePhase::single, {}, of_values)
                       .value()
                       .aggregate(AggregatePhase::single, {}, of_sums)
                       .value();
  auto result = result_of(one, plan_of(twice));
  CHECK(result->GetTypes() == duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::BIGINT});
  CHECK(rows_of(*result) == std::vector<std::vector<std::string>>{{"3"}});

  // By key as well.
  std::size_t key[]    = {0};
  Measure of_grouped[] = {{AggregateFunction::sum, 1, "total"}};
  auto const by_key    = scan.aggregate(AggregatePhase::single, key, of_values)
                        .value()
                        .aggregate(AggregatePhase::single, key, of_grouped)
                        .value();
  result = result_of(one, plan_of(by_key));
  CHECK(result->GetTypes() == duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::BIGINT,
                                                                  duckdb::LogicalType::BIGINT});
  CHECK(rows_of(*result) == std::vector<std::vector<std::string>>{{"7", "3"}});
}

TEST_CASE("the states of a partial aggregate cross a port to the final aggregate",
          "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  auto const path = data_path("lineitem");
  auto const size = static_cast<std::uint64_t>(std::filesystem::file_size(path));
  auto const half = size / 2;
  auto const expected =
    rows_of(*one.answer("SELECT l_returnflag, count(*), min(l_orderkey), max(l_orderkey), "
                        "count(l_orderkey), sum(l_linenumber)::BIGINT FROM read_parquet('" +
                        path + "') GROUP BY l_returnflag ORDER BY l_returnflag"));
  REQUIRE(expected.size() > 1);

  Field fields[]     = {{"l_returnflag", DataType::string, true},
                        {"l_orderkey", DataType::int64, true},
                        {"l_linenumber", DataType::int64, true}};
  std::size_t keys[] = {0};
  Measure measures[] = {{AggregateFunction::count_star, 0, "rows"},
                        {AggregateFunction::min, 1, "least"},
                        {AggregateFunction::max, 1, "most"},
                        {AggregateFunction::count, 1, "keys"},
                        {AggregateFunction::sum, 2, "lines"}};
  auto const partial = [&](ScanSplit split) {
    ScanSplit splits[] = {std::move(split)};
    return PlanNode::scan_parquet_splits("lineitem", splits, schema_of(fields))
      .value()
      .aggregate(AggregatePhase::partial, keys, measures)
      .value();
  };
  // A sink over a partial aggregate sends its states; the source states them, one per measure.
  Port const port{3, PartitionScheme::hash, HashFunction::murmur3, {0}, 1, 2};
  auto reading      = port;
  reading.states    = {{AggregateFunction::count_star},
                       {AggregateFunction::min, DataType::int64},
                       {AggregateFunction::max, DataType::int64},
                       {AggregateFunction::count, DataType::int64},
                       {AggregateFunction::sum, DataType::int64}};
  auto const first  = partial({path, 0, half});
  auto const second = partial({path, half, size - half});
  // Each measure of the final phase reads the column of its state.
  Measure merged[]   = {{AggregateFunction::count_star, 1, "rows"},
                        {AggregateFunction::min, 2, "least"},
                        {AggregateFunction::max, 3, "most"},
                        {AggregateFunction::count, 4, "keys"},
                        {AggregateFunction::sum, 5, "lines"}};
  SortKey in_order[] = {{0}};
  auto const reader  = plan_of(PlanNode::exchange_source(first.schema(), reading, 0)
                                .value()
                                .aggregate(AggregatePhase::final, keys, merged)
                                .value()
                                .sort(in_order)
                                .value());

  loopback_workers ranks(3, one.gpu());
  one.in_transaction([&] {
    auto read_spec   = spec_of(reader, bindings_of(ranks, 2, "phases", {}));
    auto const query = read_spec.edges->query;
    streaming_fragment merging(*one.con.context, std::move(read_spec));
    merging.build();
    for (sirius::exchange::worker_t rank = 0; rank < 2; ++rank) {
      auto spec = spec_of(plan_of((rank == 0 ? first : second).exchange_sink(port).value()),
                          bindings_of(ranks, rank, "phases", {{3, {2}}}));
      // The sender runs the phase its plan names: the local half alone, and no merge half.
      spec.operators = [operators = std::move(spec.operators)](duckdb::ClientContext& context) {
        auto body = operators(context);
        CHECK(body->type == T::HASH_GROUP_BY);
        REQUIRE(body->children.size() == 1);
        CHECK(body->children[0]->type == T::GPU_SCAN);
        return body;
      };
      streaming_fragment sending(*one.con.context, std::move(spec));
      sending.build();
      sending.run();
    }
    run_within_a_minute(merging, *ranks.all[2].service, query);
    auto result = merging.take_result();
    REQUIRE_FALSE(result->HasError());
    CHECK(rows_of(*result) == expected);
  });
}

TEST_CASE("a final aggregate reduces a batch that holds a group more than once",
          "[plan][lower_plan]")
{
  using namespace sirius;
  using rows = std::vector<std::vector<std::string>>;
  engine one;
  // The counts that two senders made of one group, as they are when both arrive in one batch.
  parquet_file const states(
    one, "states", "SELECT * FROM (VALUES (7::BIGINT, 1::BIGINT), (7, 2)) AS t(k, cnt)");
  Field key_field[]   = {{"k", DataType::int64, true}};
  Field count_field[] = {{"cnt", DataType::int64, false}};
  Field both_fields[] = {key_field[0], count_field[0]};
  std::size_t key[]   = {0};
  Measure by_key[]    = {{AggregateFunction::count_star, 1, "cnt"}};
  Measure in_all[]    = {{AggregateFunction::count_star, 0, "cnt"}};
  Port const sent{3};
  Port counted_states   = sent;
  counted_states.states = {{AggregateFunction::count_star}};

  /// What rank 1 returns for @p reader over the columns @p fields of the file, sent by rank 0.
  auto const merged = [&](std::span<const Field> fields, const PlanNode& reader, const char* id) {
    loopback_workers ranks(2, one.gpu());
    rows result;
    one.in_transaction([&] {
      auto read_spec   = spec_of(plan_of(reader), bindings_of(ranks, 1, id, {}));
      auto const query = read_spec.edges->query;
      streaming_fragment reading(*one.con.context, std::move(read_spec));
      reading.build();
      streaming_fragment sending(
        *one.con.context,
        spec_of(plan_of(PlanNode::scan_parquet(states.path, schema_of(fields))
                          .value()
                          .exchange_sink(sent)
                          .value()),
                bindings_of(ranks, 0, id, {{3, {1}}})));
      sending.build();
      sending.run();
      run_within_a_minute(reading, *ranks.all[1].service, query);
      auto returned = reading.take_result();
      REQUIRE_FALSE(returned->HasError());
      result = rows_of(*returned);
    });
    return result;
  };

  // By key: one row per group.
  CHECK(merged(both_fields,
               PlanNode::exchange_source(schema_of(both_fields), counted_states, 0)
                 .value()
                 .aggregate(AggregatePhase::final, key, by_key)
                 .value(),
               "by key") == rows{{"7", "3"}});
  // Without keys: one row.
  CHECK(merged(count_field,
               PlanNode::exchange_source(schema_of(count_field), counted_states, 0)
                 .value()
                 .aggregate(AggregatePhase::final, {}, in_all)
                 .value(),
               "in all") == rows{{"3"}});
  // With keys and no measure the final phase gives the distinct rows of any input.
  CHECK(rows_of(*result_of(one,
                           plan_of(PlanNode::scan_parquet(states.path, schema_of(key_field))
                                     .value()
                                     .aggregate(AggregatePhase::final, key, {})
                                     .value()))) == rows{{"7"}});
}

TEST_CASE("a prepared plan sends through its port to the prepared plan that reads the edge",
          "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  // 5 row groups.
  auto const path  = data_path("lineitem");
  auto const size  = static_cast<std::uint64_t>(std::filesystem::file_size(path));
  auto const half  = size / 2;
  auto const whole = counts(*one.answer("SELECT l_returnflag, count(*) FROM read_parquet('" + path +
                                        "') GROUP BY l_returnflag"));
  REQUIRE(whole.size() > 1);

  /// Sends @p splits from rank 0 on edge 3, hashed to ranks 1 and 2, and returns the counts
  /// that each of those ranks makes of its partition.
  auto const run = [&](std::vector<ScanSplit> splits, const std::string& id) {
    loopback_workers ranks(3, one.gpu());
    std::vector<std::map<std::string, std::int64_t>> parts;
    one.in_transaction([&] {
      auto const port   = hash_port(3, 2);
      auto const sender = plan_of(flags(std::move(splits)).exchange_sink(port).value());
      streaming_fragment sending(*one.con.context,
                                 spec_of(sender, bindings_of(ranks, 0, id, {{3, {1, 2}}})));
      std::vector<std::unique_ptr<streaming_fragment>> receiving;
      std::uint64_t query = 0;
      for (std::uint32_t partition = 0; partition < 2; ++partition) {
        auto const reader = plan_of(counted(flags_from(port, partition)).output("result").value());
        auto spec         = spec_of(reader, bindings_of(ranks, partition + 1, id, {}));
        query             = spec.edges->query;
        receiving.push_back(
          std::make_unique<streaming_fragment>(*one.con.context, std::move(spec)));
        // Built before the sender runs, so its source is attached before the first batch.
        receiving.back()->build();
      }
      sending.build();
      // run() returns once the exchange holds none of the batches the plan sent.
      sending.run();
      for (std::uint32_t partition = 0; partition < 2; ++partition) {
        run_within_a_minute(*receiving[partition], *ranks.all[partition + 1].service, query);
        auto result = receiving[partition]->take_result();
        REQUIRE_FALSE(result->HasError());
        parts.push_back(counts(*result));
      }
    });
    return parts;
  };

  // Two splits that cover the file: every row is counted once, and each key on one rank.
  auto const both = run({{path, 0, half}, {path, half, size - half}}, "whole");
  auto merged     = both[0];
  for (auto const& [key, count] : both[1]) {
    INFO("key " << key);
    CHECK(merged.emplace(key, count).second);
  }
  CHECK(merged == whole);
  // One split: only the row groups that start in it.
  auto const first = run({{path, 0, half}}, "first");
  auto const rows  = total(first[0]) + total(first[1]);
  CHECK(rows > 0);
  CHECK(rows < total(whole));
  auto const second = run({{path, half, size - half}}, "second");
  CHECK(rows + total(second[0]) + total(second[1]) == total(whole));
}

TEST_CASE("a prepared plan joins two edges that arrive from other ranks", "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  auto const orders_path = data_path("orders");
  auto const lines_path  = data_path("lineitem");
  auto const pairs = only_value(*one.answer("SELECT count(*) FROM read_parquet('" + orders_path +
                                            "') JOIN read_parquet('" + lines_path +
                                            "') ON o_orderkey = l_orderkey"));
  REQUIRE(pairs > 0);

  Field order_fields[] = {orderkey};
  Field line_fields[]  = {{"l_orderkey", DataType::int64, true}};
  auto const scan      = [](const char* table, const std::string& path, const Schema& schema) {
    ScanSplit splits[] = {{path, 0, static_cast<std::uint64_t>(std::filesystem::file_size(path))}};
    return PlanNode::scan_parquet_splits(table, splits, schema).value();
  };
  // Ranks 0 and 2 send a table each to rank 1, which joins them.
  auto const orders =
    plan_of(scan("orders", orders_path, schema_of(order_fields)).exchange_sink(Port{1}).value());
  auto const lines =
    plan_of(scan("lineitem", lines_path, schema_of(line_fields)).exchange_sink(Port{2}).value());
  std::size_t key[] = {0};
  Measure count[]   = {{AggregateFunction::count_star, 0, "pairs"}};
  auto const joined =
    PlanNode::exchange_source(schema_of(order_fields), Port{1}, 0)
      .value()
      .hash_join(PlanNode::exchange_source(schema_of(line_fields), Port{2}, 0).value(),
                 JoinType::inner,
                 JoinBuildSide::right,
                 key,
                 key)
      .value();
  auto const reader = plan_of(joined.aggregate(AggregatePhase::single, {}, count).value());

  loopback_workers ranks(3, one.gpu());
  one.in_transaction([&] {
    auto read_spec   = spec_of(reader, bindings_of(ranks, 1, "join", {}));
    auto const query = read_spec.edges->query;
    streaming_fragment reading(*one.con.context, std::move(read_spec));
    streaming_fragment sending_orders(*one.con.context,
                                      spec_of(orders, bindings_of(ranks, 0, "join", {{1, {1}}})));
    streaming_fragment sending_lines(*one.con.context,
                                     spec_of(lines, bindings_of(ranks, 2, "join", {{2, {1}}})));
    reading.build();
    sending_orders.build();
    sending_lines.build();
    sending_orders.run();
    sending_lines.run();
    run_within_a_minute(reading, *ranks.all[1].service, query);
    auto result = reading.take_result();
    REQUIRE_FALSE(result->HasError());
    CHECK(only_value(*result) == pairs);
  });
}

TEST_CASE("a prepared plan that fails aborts its execution, which ends when its host ends it",
          "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  loopback_workers ranks(2, one.gpu());
  auto const reader = plan_of(counted(flags_from(Port{3})).output("result").value());

  one.in_transaction([&] {
    // The scan fails when it runs: the file is not there.
    auto const sender =
      plan_of(flags({{"/no/such/lineitem.parquet", 0, 100}}).exchange_sink(Port{3}).value());
    auto read_spec   = spec_of(reader, bindings_of(ranks, 1, "failing", {}));
    auto const query = read_spec.edges->query;
    streaming_fragment reading(*one.con.context, std::move(read_spec));
    streaming_fragment sending(*one.con.context,
                               spec_of(sender, bindings_of(ranks, 0, "failing", {{3, {1}}})));
    reading.build();
    sending.build();
    CHECK_THROWS(sending.run());
    // The reader does not wait for the edge of a plan that failed.
    CHECK_THROWS_WITH(run_within_a_minute(reading, *ranks.all[1].service, query),
                      ContainsSubstring("failed on worker 0"));
  });

  one.in_transaction([&] {
    // An execution that has ended on a rank is not read again there: what arrives for it is
    // dropped, so a reader would wait for an end that never comes.
    auto const sender =
      plan_of(flags({{data_path("lineitem"), 0, 100}}).exchange_sink(Port{3}).value());
    auto send_spec   = spec_of(sender, bindings_of(ranks, 0, "ended", {{3, {1}}}));
    auto const query = send_spec.edges->query;
    streaming_fragment sending(*one.con.context, std::move(send_spec));
    sending.build();
    sending.run();
    exchange::end_query(*ranks.all[0].service, query);
    exchange::end_query(*ranks.all[1].service, query);
    CHECK_THROWS_WITH(
      streaming_fragment(*one.con.context, spec_of(reader, bindings_of(ranks, 1, "ended", {}))),
      ContainsSubstring("has ended on this worker"));
  });
}

TEST_CASE("plans are put in the order of the edges they send on and read", "[plan][lower_plan]")
{
  using namespace sirius;
  using sirius::plan::in_dependency_order;
  using order = std::vector<const sirius_plan*>;
  count_plans const plans({{"/data/a.parquet", 0, 100}});
  auto const leaf     = plans.leaf.c_plan();
  auto const counting = plans.counting.c_plan();
  auto const root     = plans.root.c_plan();

  // A plan is after the plan that sends on an edge it reads.
  CHECK(in_dependency_order(order{root, counting, leaf}) == order{leaf, counting, root});
  CHECK(in_dependency_order(order{counting, root, leaf}) == order{leaf, counting, root});
  CHECK(in_dependency_order(order{leaf, counting, root}) == order{leaf, counting, root});

  // Plans that no shared edge orders stay as they were given: another process counts, so
  // nothing here joins the leaves and the root.
  auto const again = plan_of(flags({{"/data/b.parquet", 0, 100}}).exchange_sink(Port{4}).value());
  auto const other = again.c_plan();
  CHECK(in_dependency_order(order{other, leaf, root}) == order{other, leaf, root});
  CHECK(in_dependency_order(order{root, leaf, other}) == order{root, leaf, other});
  // A plan that an edge orders moves, and the others keep their places around it.
  CHECK(in_dependency_order(order{counting, other, leaf}) == order{other, leaf, counting});

  // Two plans that each read what the other sends.
  auto const there  = plan_of(flags_from(Port{1}).exchange_sink(Port{2}).value());
  auto const back   = plan_of(flags_from(Port{2}).exchange_sink(Port{1}).value());
  auto const circle = order{there.c_plan(), back.c_plan(), root};
  CHECK_THROWS_AS(in_dependency_order(circle), sirius::invalid_input_exception);
  CHECK_THROWS_WITH(in_dependency_order(circle), ContainsSubstring("in a circle"));
  // One plan that reads the edge it sends on.
  auto const self = plan_of(flags_from(Port{1}).exchange_sink(Port{1}).value());
  CHECK_THROWS_WITH(in_dependency_order(order{root, self.c_plan()}),
                    ContainsSubstring("in a circle"));
}

TEST_CASE("the plans of one process run as one fragment in whatever order they are given",
          "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  auto const path  = data_path("lineitem");
  auto const whole = counts(*one.answer("SELECT l_returnflag, count(*) FROM read_parquet('" + path +
                                        "') GROUP BY l_returnflag"));
  count_plans const plans(
    {{path, 0, static_cast<std::uint64_t>(std::filesystem::file_size(path))}});
  auto const leaf     = plans.leaf.c_plan();
  auto const counting = plans.counting.c_plan();
  auto const root     = plans.root.c_plan();

  // Each plan's sink is under the source of the plan that reads its edge, all on rank 0.
  loopback_workers alone(1, one.gpu());
  auto const run = [&](std::vector<const sirius_plan*> given, const std::string& id) {
    std::map<std::string, std::int64_t> rows;
    one.in_transaction([&] {
      auto spec        = spec_of(given, bindings_of(alone, 0, id, {{3, {0}}, {5, {0}}}));
      auto const query = spec.edges->query;
      spec.operators   = [operators = std::move(spec.operators)](duckdb::ClientContext& context) {
        auto body = operators(context);
        REQUIRE(body->type == T::EXCHANGE_SOURCE);
        REQUIRE(body->children.size() == 1);
        CHECK(body->children[0]->type == T::EXCHANGE_SINK);
        return body;
      };
      streaming_fragment fragment(*one.con.context, std::move(spec));
      fragment.build();
      run_within_a_minute(fragment, *alone.all[0].service, query);
      auto result = fragment.take_result();
      REQUIRE_FALSE(result->HasError());
      rows = counts(*result);
      exchange::end_query(*alone.all[0].service, query);
    });
    return rows;
  };
  CHECK(run({leaf, counting, root}, "given") == whole);
  CHECK(run({root, counting, leaf}, "reversed") == whole);
  CHECK(run({counting, root, leaf}, "shuffled") == whole);

  // Three plans of this rank that plans of another rank join: one between the leaf and the
  // relay, one between the relay and the result. Each goes under the source of the next.
  auto const relay  = plan_of(counts_from(5).exchange_sink(Port{6}).value());
  auto const sorted = plan_of(counts_from(7).output("result").value());
  loopback_workers pair(2, one.gpu());
  auto const bindings = bindings_of(pair, 0, "chains", {{3, {1}}, {6, {1}}});
  one.in_transaction([&] {
    const sirius_plan* handed_over[] = {leaf, relay.c_plan(), sorted.c_plan()};
    auto spec                        = spec_of(handed_over, bindings);
    spec.operators = [operators = std::move(spec.operators)](duckdb::ClientContext& context) {
      auto body = operators(context);
      // The result's source over the relay's sink, whose source is over the leaf's sink.
      REQUIRE(body->type == T::EXCHANGE_SOURCE);
      REQUIRE(body->children.size() == 1);
      auto const& relayed = *body->children[0];
      REQUIRE(relayed.type == T::EXCHANGE_SINK);
      REQUIRE(relayed.children[0]->type == T::EXCHANGE_SOURCE);
      REQUIRE(relayed.children[0]->children.size() == 1);
      auto const& sent = *relayed.children[0]->children[0];
      REQUIRE(sent.type == T::EXCHANGE_SINK);
      CHECK(sent.children[0]->type == T::GPU_SCAN);
      return body;
    };
    streaming_fragment fragment(*one.con.context, std::move(spec));
    CHECK_NOTHROW(fragment.build());
  });
  // No edge of this rank orders the three, so the order they are handed over in decides: given
  // the relay first, the leaf takes the result's source and the relay has none to run under.
  const sirius_plan* relay_first[] = {relay.c_plan(), leaf, sorted.c_plan()};
  auto const refused               = refusal_of(relay_first, bindings);
  CHECK(refused.node == "ExchangeSink");
  CHECK_THAT(refused.reason, ContainsSubstring("edge 6 is read by no plan of this process"));
}

TEST_CASE("a lowered left outer join is a LEFT join whose left input probes", "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  Field customer_fields[] = {custkey};
  Field order_fields[]    = {order_custkey, orderkey};
  join_inputs in(customer_fields, order_fields);
  std::size_t key[] = {0};
  auto const plan =
    plan_of(in.customer.hash_join(in.orders, JoinType::left, JoinBuildSide::right, key, key)
              .value()
              .output("result")
              .value());

  one.in_transaction([&] {
    auto const body = one.operators_of(plan);
    REQUIRE(body->type == T::HASH_JOIN);
    auto const& join = body->Cast<sirius::op::sirius_physical_hash_join>();
    CHECK(join.join_type == duckdb::JoinType::LEFT);
    // The left input's column, then the right's two.
    CHECK(join.types.size() == 3);
    CHECK_FALSE(join.publishes_dynamic_filters());
    // Customer probes and orders builds.
    REQUIRE(join.children.size() == 2);
    CHECK(partitioned_scan(*join.children[0]).types.size() == 1);
    CHECK(partitioned_scan(*join.children[1]).types.size() == 2);
  });
}

TEST_CASE("a lowered right semi or right anti join keeps its build rows", "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  Field customer_fields[] = {custkey, name};
  Field order_fields[]    = {order_custkey};
  join_inputs in(customer_fields, order_fields);
  std::size_t key[] = {0};

  one.in_transaction([&] {
    for (auto const [type, lowered] :
         {std::pair{JoinType::right_semi, duckdb::JoinType::RIGHT_SEMI},
          std::pair{JoinType::right_anti, duckdb::JoinType::RIGHT_ANTI}}) {
      auto const body = one.operators_of(
        plan_of(in.orders.hash_join(in.customer, type, JoinBuildSide::right, key, key).value()));
      REQUIRE(body->type == T::HASH_JOIN);
      auto const& join = body->Cast<sirius::op::sirius_physical_hash_join>();
      CHECK(join.join_type == lowered);
      // Its build rows stay and its probe rows stream through them.
      CHECK(join.kept_build_streaming());
      // The right input's two columns.
      CHECK(join.types.size() == 2);
      CHECK_FALSE(join.publishes_dynamic_filters());
      // Orders probes and customer builds.
      REQUIRE(join.children.size() == 2);
      CHECK(partitioned_scan(*join.children[0]).types.size() == 1);
      CHECK(partitioned_scan(*join.children[1]).types.size() == 2);
    }
  });
}

TEST_CASE("a lowered right outer join is a RIGHT join whose left input probes",
          "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  Field customer_fields[] = {custkey};
  Field order_fields[]    = {order_custkey, orderkey};
  join_inputs in(customer_fields, order_fields);
  std::size_t key[] = {0};
  auto const plan   = plan_of(
    in.orders.hash_join(in.customer, JoinType::right, JoinBuildSide::right, key, key).value());

  one.in_transaction([&] {
    auto const body = one.operators_of(plan);
    REQUIRE(body->type == T::HASH_JOIN);
    auto const& join = body->Cast<sirius::op::sirius_physical_hash_join>();
    CHECK(join.join_type == duckdb::JoinType::RIGHT);
    // Only a join that returns the right input's columns alone keeps its build rows.
    CHECK_FALSE(join.kept_build_streaming());
    // The left input's two columns, then the right's.
    CHECK(join.types.size() == 3);
    CHECK_FALSE(join.publishes_dynamic_filters());
    // Orders probes and customer builds.
    REQUIRE(join.children.size() == 2);
    CHECK(partitioned_scan(*join.children[0]).types.size() == 2);
    CHECK(partitioned_scan(*join.children[1]).types.size() == 1);
  });
}

TEST_CASE("a lowered null-aware left anti join is a MARK join under a FILTER and a PROJECTION",
          "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  Field customer_fields[] = {custkey, name};
  Field order_fields[]    = {order_custkey};
  join_inputs in(customer_fields, order_fields);
  std::size_t key[] = {0};
  auto const plan   = plan_of(
    in.customer.hash_join(in.orders, JoinType::null_aware_left_anti, JoinBuildSide::right, key, key)
      .value());

  one.in_transaction([&] {
    auto const body = one.operators_of(plan);
    // The left input's two columns, without the mark.
    REQUIRE(body->type == T::PROJECTION);
    CHECK(body->types.size() == 2);
    // The rows whose mark is false: a NOT of the join's last column.
    REQUIRE(body->children[0]->type == T::FILTER);
    auto const& filter  = body->children[0]->Cast<sirius::op::sirius_physical_filter>();
    auto const* negated = std::get_if<sirius::ast::unary_op>(&filter.expression->v);
    REQUIRE(negated != nullptr);
    CHECK(negated->op == sirius::ast::unary_op::kind::op_not);
    auto const* mark = std::get_if<sirius::ast::reference>(&negated->child->v);
    REQUIRE(mark != nullptr);
    CHECK(mark->column_index == 2);
    REQUIRE(filter.children[0]->type == T::HASH_JOIN);
    auto const& join = filter.children[0]->Cast<sirius::op::sirius_physical_hash_join>();
    CHECK(join.join_type == duckdb::JoinType::MARK);
    // Not a correlated MARK: its NULL rule is the join's, not a group's.
    CHECK(join.delim_types.empty());
    REQUIRE(join.types.size() == 3);
    CHECK(join.types[2].id() == sirius::type_id::BOOLEAN);
    CHECK_FALSE(join.publishes_dynamic_filters());
    // Customer probes and orders builds.
    REQUIRE(join.children.size() == 2);
    CHECK(partitioned_scan(*join.children[0]).types.size() == 2);
    CHECK(partitioned_scan(*join.children[1]).types.size() == 1);
  });
}

TEST_CASE("a lowered nested-loop join is a cross product, under a FILTER where it has a condition",
          "[plan][lower_plan]")
{
  using namespace sirius;
  engine one;
  Field customer_fields[] = {custkey, name};
  Field order_fields[]    = {order_custkey};
  join_inputs in(customer_fields, order_fields);
  auto const pairs = in.customer.nested_loop_join(in.orders, JoinBuildSide::right).value();
  auto const above = plan_of(
    pairs
      .filter(pairs.column(0).value().compare(Comparison::greater, pairs.column(2).value()).value())
      .value());

  one.in_transaction([&] {
    // Without a condition there is no FILTER: the join is the planner's cross product.
    auto const body = one.operators_of(plan_of(pairs));
    REQUIRE(body->type == T::NESTED_LOOP_JOIN);
    auto const& join = body->Cast<sirius::op::sirius_physical_nested_loop_join>();
    CHECK(join.join_type == duckdb::JoinType::INNER);
    CHECK(join.conditions.empty());
    // The left input's two columns, then the right's one.
    CHECK(join.types.size() == 3);
    // Customer probes and orders builds.
    REQUIRE(join.children.size() == 2);
    CHECK(partitioned_scan(*join.children[0]).types.size() == 2);
    CHECK(partitioned_scan(*join.children[1]).types.size() == 1);

    // The condition is the filter node above the join: a FILTER over the pairs' columns.
    auto const kept = one.operators_of(above);
    REQUIRE(kept->type == T::FILTER);
    auto const& filter   = kept->Cast<sirius::op::sirius_physical_filter>();
    auto const* compared = std::get_if<sirius::ast::comparison>(&filter.expression->v);
    REQUIRE(compared != nullptr);
    CHECK(compared->op == sirius::comparison_type::gt);
    auto const* left  = std::get_if<sirius::ast::reference>(&compared->left->v);
    auto const* right = std::get_if<sirius::ast::reference>(&compared->right->v);
    REQUIRE(left != nullptr);
    REQUIRE(right != nullptr);
    CHECK(left->column_index == 0);
    CHECK(right->column_index == 2);
    REQUIRE(filter.children[0]->type == T::NESTED_LOOP_JOIN);
    CHECK(
      filter.children[0]->Cast<sirius::op::sirius_physical_nested_loop_join>().conditions.empty());
  });
}
