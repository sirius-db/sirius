// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "plan/prepare.hpp"

#include "c_api/plan_internal.hpp"
#include "cucascade/utils/overloaded.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/fragment_edges.hpp"
#include "exchange/transport.hpp"
#include "exec/stream_bind_catalog.hpp"
#include "expression/ast/node.hpp"
#include "helper/type_conversions.hpp"
#include "op/partition/consumer_partition_policy.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_nested_loop_join.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_partition.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_top_n.hpp"
#include "op/sirius_physical_top_n_merge.hpp"
#include "op/sirius_physical_ungrouped_aggregate.hpp"
#include "op/sirius_physical_ungrouped_aggregate_merge.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/sirius_plan_join_utils.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"
#include "transparent/read_view_registry.hpp"

#include <duckdb/main/client_context.hpp>
#include <duckdb/planner/bound_result_modifier.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/operator/logical_dummy_scan.hpp>

#include <algorithm>
#include <array>
#include <concepts>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>

namespace sirius::plan {
namespace {

namespace ir = sirius::c_api::plan;

using operator_ptr = duckdb::unique_ptr<op::sirius_physical_operator>;

sirius::logical_type logical_type(sirius_data_type type)
{
  switch (type) {
    case SIRIUS_TYPE_BOOLEAN: return sirius::logical_type::make(sirius::type_id::BOOLEAN);
    case SIRIUS_TYPE_INT64: return sirius::logical_type::make(sirius::type_id::BIGINT);
    case SIRIUS_TYPE_FLOAT64: return sirius::logical_type::make(sirius::type_id::DOUBLE);
    case SIRIUS_TYPE_DATE32: return sirius::logical_type::make(sirius::type_id::DATE);
    case SIRIUS_TYPE_INT32: return sirius::logical_type::make(sirius::type_id::INTEGER);
    case SIRIUS_TYPE_STRING: return sirius::logical_type::make(sirius::type_id::VARCHAR);
  }
  // The builder gives a column or an expression no other type.
  throw sirius::internal_exception("prepare: {} is not the type id of a plan", type);
}

duckdb::vector<sirius::logical_type> logical_types(const sirius_schema& schema)
{
  duckdb::vector<sirius::logical_type> types;
  for (const auto& field : schema.fields) {
    types.push_back(logical_type(field.type));
  }
  return types;
}

std::unique_ptr<ast::node> column(const sirius_schema& schema, std::size_t index)
{
  return std::make_unique<ast::node>(
    ast::reference{static_cast<uint32_t>(index), logical_type(schema.fields[index].type)});
}

/// @p expression as the engine's own expression tree: the operators take no DuckDB expression.
std::unique_ptr<ast::node> to_ast(const sirius_expression& expression)
{
  auto type = logical_type(expression.type);
  if (auto reference = std::get_if<ir::column>(&expression.value)) {
    return std::make_unique<ast::node>(
      ast::reference{static_cast<uint32_t>(reference->index), std::move(type)});
  }
  if (auto compared = std::get_if<ir::comparison>(&expression.value)) {
    ast::comparison comparison;
    // sirius_comparison and comparison_type list the six comparisons in one order.
    comparison.op    = static_cast<sirius::comparison_type>(compared->operation);
    comparison.left  = to_ast(*compared->left);
    comparison.right = to_ast(*compared->right);
    return std::make_unique<ast::node>(std::move(comparison));
  }
  if (auto both = std::get_if<ir::logical>(&expression.value)) {
    ast::conjunction conjunction;
    conjunction.op = both->operation == SIRIUS_LOGICAL_AND ? ast::conjunction::kind::op_and
                                                           : ast::conjunction::kind::op_or;
    for (const auto& operand : both->operands) {
      conjunction.children.push_back(to_ast(*operand));
    }
    return std::make_unique<ast::node>(std::move(conjunction));
  }
  if (auto operation = std::get_if<ir::binary>(&expression.value)) {
    constexpr std::array functions{sirius::function_id::add,
                                   sirius::function_id::sub,
                                   sirius::function_id::mul,
                                   sirius::function_id::div};
    std::vector<std::unique_ptr<ast::node>> arguments;
    arguments.push_back(to_ast(*operation->left));
    arguments.push_back(to_ast(*operation->right));
    return std::make_unique<ast::node>(
      ast::function_call{functions[operation->operation], std::move(arguments), std::move(type)});
  }
  if (auto chosen = std::get_if<ir::choice>(&expression.value)) {
    std::vector<ast::case_expr::when_then> cases;
    for (const auto& branch : chosen->branches) {
      cases.push_back({to_ast(*branch.condition), to_ast(*branch.value)});
    }
    return std::make_unique<ast::node>(
      ast::case_expr{std::move(cases), to_ast(*chosen->otherwise), std::move(type)});
  }
  if (auto matched = std::get_if<ir::like>(&expression.value)) {
    // The pattern goes as stated; no optimizer turns 'PROMO%' into a prefix test.
    std::vector<std::unique_ptr<ast::node>> arguments;
    arguments.push_back(to_ast(*matched->input));
    arguments.push_back(std::make_unique<ast::node>(ast::constant{
      sirius::value{matched->pattern}, sirius::logical_type::make(sirius::type_id::VARCHAR)}));
    return std::make_unique<ast::node>(
      ast::function_call{sirius::function_id::like, std::move(arguments), std::move(type)});
  }
  if (auto tested = std::get_if<ir::is_not_null>(&expression.value)) {
    return std::make_unique<ast::node>(
      ast::unary_op{ast::unary_op::kind::op_is_not_null, to_ast(*tested->input)});
  }
  if (auto tested = std::get_if<ir::is_null>(&expression.value)) {
    return std::make_unique<ast::node>(
      ast::unary_op{ast::unary_op::kind::op_is_null, to_ast(*tested->input)});
  }
  if (auto negated = std::get_if<ir::negation>(&expression.value)) {
    return std::make_unique<ast::node>(
      ast::unary_op{ast::unary_op::kind::op_not, to_ast(*negated->input)});
  }
  if (auto extracted = std::get_if<ir::year>(&expression.value)) {
    std::vector<std::unique_ptr<ast::node>> arguments;
    arguments.push_back(to_ast(*extracted->input));
    return std::make_unique<ast::node>(
      ast::function_call{sirius::function_id::year, std::move(arguments), std::move(type)});
  }
  if (auto converted = std::get_if<ir::cast>(&expression.value)) {
    return std::make_unique<ast::node>(ast::cast{to_ast(*converted->input), std::move(type)});
  }
  if (auto sliced = std::get_if<ir::substring>(&expression.value)) {
    // The evaluator reads the two bounds as BIGINT constants, the start 1-based as the plan's.
    auto const bigint = sirius::logical_type::make(sirius::type_id::BIGINT);
    std::vector<std::unique_ptr<ast::node>> arguments;
    arguments.push_back(to_ast(*sliced->input));
    arguments.push_back(
      std::make_unique<ast::node>(ast::constant{sirius::value{int64_t{sliced->start}}, bigint}));
    arguments.push_back(
      std::make_unique<ast::node>(ast::constant{sirius::value{int64_t{sliced->length}}, bigint}));
    return std::make_unique<ast::node>(
      ast::function_call{sirius::function_id::substring, std::move(arguments), std::move(type)});
  }
  // A NULL literal has no value to take: the constant stays the NULL it starts as.
  sirius::value literal;
  if (auto value = std::get_if<int64_t>(&expression.value)) {
    literal = *value;
  } else if (auto value = std::get_if<int32_t>(&expression.value)) {
    literal = *value;
  } else if (auto value = std::get_if<bool>(&expression.value)) {
    literal = *value;
  } else if (auto value = std::get_if<double>(&expression.value)) {
    literal = *value;
  } else if (auto value = std::get_if<ir::date>(&expression.value)) {
    literal = sirius::date_value{value->days};
  } else if (auto value = std::get_if<std::string>(&expression.value)) {
    literal = *value;
  }
  return std::make_unique<ast::node>(ast::constant{std::move(literal), std::move(type)});
}

const char* node_name(const sirius_plan_node& node)
{
  // In the order of sirius_plan_node::value_type, as sirius_plan_describe() names them.
  constexpr std::array names{"ParquetScan",
                             "Filter",
                             "Scan",
                             "Aggregate",
                             "ExchangeSink",
                             "ExchangeSource",
                             "Output",
                             "Project",
                             "Sort",
                             "HashJoin",
                             "TopN",
                             "NestedLoopJoin",
                             "RuntimeFilterSink",
                             "RuntimeFilterSource"};
  return names[node.value.index()];
}

// ---- What prepare() decides before the fragment is built: the inputs, the place of each sink,
// ---- and a refusal of what the operators below cannot run.

using refusal = std::optional<unsupported>;

refusal refuse(const sirius_plan_node& node, std::string reason)
{
  return unsupported{node_name(node), std::move(reason)};
}

/// The exchange's number for the execution that @p id names: the FNV-1a 64 hash of its bytes,
/// reduced to the numbers a stream id keeps. std::hash can differ between two builds, and every
/// process of the execution must get this number.
std::uint64_t exchange_query(std::string_view id)
{
  std::uint64_t hash = 0xcbf29ce484222325ULL;
  for (unsigned char const byte : id) {
    hash ^= byte;
    hash *= 0x100000001b3ULL;
  }
  return hash % (exchange::distributed_query_limit - 1) + 1;
}

/// An edge is a stream of the execution, and a stream id numbers streams in its low bits.
refusal check_edge(const sirius_plan_node& node, const ir::port& port)
{
  auto const streams = std::uint64_t{1} << exchange::query_stream_bits;
  if (port.edge_id < streams) { return std::nullopt; }
  return refuse(node,
                "edge id " + std::to_string(port.edge_id) +
                  " does not fit a stream id: the engine numbers the edges of an execution below " +
                  std::to_string(streams));
}

const char* build_side_name(sirius_join_build_side side)
{
  return side == SIRIUS_JOIN_BUILD_AUTO ? "AUTO" : "LEFT";
}

/// Why the engine does not run a cast from @p from to @p to as the plan API states it; null
/// where it does. Every cast that the builder accepts and prepare() refuses is listed here.
const char* cast_refusal(sirius_data_type from, sirius_data_type to)
{
  if (from == SIRIUS_TYPE_FLOAT64 && to == SIRIUS_TYPE_INT64) {
    // The materialize and NVRTC strategies round a half to the even integer. The cuDF AST
    // strategies drop the fraction where they compute the cast in one AST with another
    // operation, as for an operand of a comparison or of an arithmetic operation.
    return "it casts a Float64 to an Int64, which the engine's expression strategies do not "
           "round alike: a cast to Int32 rounds a half to the even integer under each of them";
  }
  return nullptr;
}

/// The kinds of expression that compute from no other: the literals and a column.
template <typename T>
concept leaf =
  std::same_as<T, int64_t> || std::same_as<T, int32_t> || std::same_as<T, bool> ||
  std::same_as<T, double> || std::same_as<T, std::string> || std::same_as<T, ir::date> ||
  std::same_as<T, ir::null_literal> || std::same_as<T, ir::column>;

/// Refuses @p node for the first cast at or under @p expression that cast_refusal() names.
refusal check_expression(const sirius_plan_node& node, const sirius_expression& expression)
{
  if (auto converted = std::get_if<ir::cast>(&expression.value)) {
    if (auto* reason = cast_refusal(converted->input->type, expression.type)) {
      return refuse(node, reason);
    }
  }
  refusal refused;
  auto const check = [&](const ir::owner<sirius_expression>& operand) {
    if (!refused) { refused = check_expression(node, *operand); }
  };
  // An expression holds its operands under one of these names. A kind that is added with
  // operands under another name does not compile here.
  std::visit(
    [&](const auto& value) {
      if constexpr (requires { value.operands; }) {
        std::ranges::for_each(value.operands, check);
      } else if constexpr (requires { value.branches; }) {
        for (const auto& branch : value.branches) {
          check(branch.condition);
          check(branch.value);
        }
        check(value.otherwise);
      } else if constexpr (requires { value.left; }) {
        check(value.left);
        check(value.right);
      } else if constexpr (requires { value.input; }) {
        check(value.input);
      } else {
        static_assert(leaf<std::remove_cvref_t<decltype(value)>>);
      }
    },
    expression.value);
  return refused;
}

/// Refuses the first node at or under @p node that has no operator, and declares each exchange
/// source as an input of the fragment in @p inputs.
refusal check_node(const sirius_plan_node& node,
                   std::map<exec::stream_id_t, exec::stream_input_spec>& inputs)
{
  auto const join = [&](const auto& joined) -> refusal {
    if (joined.build_side != SIRIUS_JOIN_BUILD_RIGHT) {
      return refuse(node,
                    std::string("its build side is ") + build_side_name(joined.build_side) +
                      ", and the engine builds a join from its right input");
    }
    if (auto refused = check_node(*joined.right, inputs)) { return refused; }
    return check_node(*joined.left, inputs);
  };
  auto const input_of = [&](const auto& with_input) {
    return check_node(*with_input.input, inputs);
  };
  return std::visit(
    cucascade::utils::overloaded{
      [&](const ir::parquet_scan& scan) -> refusal {
        if (std::holds_alternative<ir::local_file>(scan.source())) { return std::nullopt; }
        return refuse(node, "it reads an S3 object, and the scan of a plan reads local files");
      },
      [](const ir::parquet_split_scan&) -> refusal { return std::nullopt; },
      [&](const ir::exchange_source& source) -> refusal {
        if (auto refused = check_edge(node, source.port)) { return refused; }
        exec::stream_input_spec input;
        for (const auto& field : node.schema->fields) {
          input.names.push_back(field.name);
        }
        input.types    = logical_types(*node.schema);
        input.exchange = exec::exchange_input{source.port.edge_id, source.port.sender_count};
        if (inputs.emplace(source.port.edge_id, std::move(input)).second) { return std::nullopt; }
        // An edge has one stream in a process, and a stream one receiver.
        return refuse(node,
                      "edge " + std::to_string(source.port.edge_id) +
                        " is read by two exchange sources of this process, and the engine reads "
                        "an edge with one source in a process");
      },
      [&](const ir::aggregate& aggregate) { return input_of(aggregate); },
      [&](const ir::filter& filter) {
        if (auto refused = check_expression(node, *filter.predicate)) { return refused; }
        return input_of(filter);
      },
      [&](const ir::project& project) {
        for (const auto& column : project.columns) {
          if (auto refused = check_expression(node, *column)) { return refused; }
        }
        return input_of(project);
      },
      [&](const ir::sort& sort) { return input_of(sort); },
      [&](const ir::top_n& top_n) { return input_of(top_n); },
      [&](const ir::hash_join& joined) { return join(joined); },
      [&](const ir::nested_loop_join& joined) { return join(joined); },
      [&](const ir::runtime_filter_sink&) {
        return refuse(node, "the engine does not run runtime filter nodes");
      },
      [&](const ir::runtime_filter_source&) {
        return refuse(node, "the engine does not run runtime filter nodes");
      },
      // The builder gives a terminal no node above it.
      [&](const ir::exchange_sink&) { return refuse(node, "it is not the root of its plan"); },
      [&](const ir::output&) { return refuse(node, "it is not the root of its plan"); }},
    node.value);
}

/// The ranks that @p bindings give the partitions of the edge that @p port sends on.
/// @throws sirius::invalid_input_exception unless they are one rank per partition, each a rank
///         of the exchange's world.
const std::vector<exchange::worker_t>& ranks_of(const ir::port& port,
                                                const execution_bindings& bindings)
{
  auto const ranks = bindings.edge_ranks.find(port.edge_id);
  if (ranks == bindings.edge_ranks.end() || ranks->second.size() != port.partition_count) {
    throw sirius::invalid_input_exception(
      "prepare: edge {} has {} partitions, which the bindings do not give a rank each",
      port.edge_id,
      port.partition_count);
  }
  if (bindings.service) {
    for (auto const rank : ranks->second) {
      if (rank >= bindings.service->world_size()) {
        throw sirius::invalid_input_exception(
          "prepare: edge {} sends to rank {}, which is not one of the {} ranks of the exchange",
          port.edge_id,
          rank,
          bindings.service->world_size());
      }
    }
  }
  return ranks->second;
}

/// Where a sink with @p port sends: partition p of its edge to @p ranks[p].
op::exchange_spec routing(const ir::port& port, const std::vector<exchange::worker_t>& ranks)
{
  op::exchange_spec spec;
  if (port.scheme == SIRIUS_PARTITION_SINGLE) {
    spec.routing = op::exchange_spec::mode::gather;
    spec.target  = ranks.front();
  } else if (port.scheme == SIRIUS_PARTITION_BROADCAST) {
    spec.routing = op::exchange_spec::mode::broadcast;
    spec.targets = ranks;
  } else {
    spec.key_columns.assign(port.keys.begin(), port.keys.end());
    spec.targets = ranks;
  }
  return spec;
}

/// A plan of this process whose exchange sink another of its plans reads, or runs under.
struct producer {
  std::shared_ptr<const sirius_plan_node> body;
  exec::exchange_output output;
};

/// By the edge a producer sends on.
using producers = std::map<std::uint32_t, producer>;

/// The edge of the producer whose sink goes under an exchange source, by the edge the source
/// reads.
using placement = std::map<std::uint32_t, std::uint32_t>;

/// Gives each producer the exchange source its sink runs under, as distribute_plan() puts a
/// worker's own sink: where a plan of this process sends on the edge a source reads, under that
/// source, so one fragment runs both plans and the source still reads what other processes send.
///
/// A source that only other processes send to has no such producer. It takes the last of
/// @p unread, the producers that no plan of this process reads: that sink sends to other
/// processes only, so the source gets no row from it and only keeps its pipeline open until the
/// sink has finished. The plans are in dependency order, so what goes under a source is before
/// the source's own plan, as a sink is before its reader.
///
/// Walks the sources at and under @p node in the order node_operator() builds them: the right
/// input of a join before its left input.
void place_producers(const sirius_plan_node& node,
                     const producers& senders,
                     std::vector<std::uint32_t>& unread,
                     placement& under)
{
  if (auto source = std::get_if<ir::exchange_source>(&node.value)) {
    auto sender = senders.find(source->port.edge_id);
    if (sender == senders.end() && !unread.empty()) {
      sender = senders.find(unread.back());
      unread.pop_back();
    }
    if (sender != senders.end()) {
      under.emplace(source->port.edge_id, sender->first);
      place_producers(*sender->second.body, senders, unread, under);
    }
    return;
  }
  if (auto* right = sirius_plan_node_right_input(&node)) {
    place_producers(*right, senders, unread, under);
  }
  if (auto* input = sirius_plan_node_input(&node)) {
    place_producers(*input, senders, unread, under);
  }
}

// ---- The operators, built when the fragment is.

struct build_state {
  duckdb::ClientContext& context;
  duckdb::SiriusContext& sirius;
  const producers& senders;
  const placement& under;
  exec::exchange_edges edges;
  /// The contracts of the scans.
  std::shared_ptr<transparent::read_view_registry> read_views =
    std::make_shared<transparent::read_view_registry>();
  uint64_t generation     = planner::reserve_standalone_plan_generation();
  uint64_t next_scan_node = 1;
};

operator_ptr scan_operator(const sirius_plan_node& node, build_state& build)
{
  auto info = std::make_unique<op::scan::parquet_ingestible_table_info>();
  if (auto scan = std::get_if<ir::parquet_split_scan>(&node.value)) {
    // One entry per file, holding all the ranges of it that this scan owns.
    std::map<std::string, std::size_t> file_of;
    for (const auto& split : scan->splits) {
      auto [file, first] = file_of.try_emplace(split.path, info->resolved_file_paths.size());
      if (first) {
        info->resolved_file_paths.push_back(split.path);
        info->resolved_file_ranges.emplace_back();
      }
      info->resolved_file_ranges[file->second].emplace_back(split.offset, split.length);
    }
  } else {
    // A file without ranges is read whole.
    auto const& source = std::get<ir::parquet_scan>(node.value).source();
    info->resolved_file_paths.push_back(std::get<ir::local_file>(source).path);
  }
  for (std::size_t i = 0; i < node.schema->fields.size(); ++i) {
    info->names.push_back(node.schema->fields[i].name);
    info->column_ids.emplace_back(i);
    // A scan without a projection reads the file's columns by position. With one it reads
    // these names, wherever the file has them.
    info->projection_ids.push_back(i);
  }
  info->returned_types         = logical_types(*node.schema);
  info->projected_output_count = node.schema->fields.size();
  // The size of a scan batch is the engine's setting, as for a planned scan.
  info->approximate_batch_size =
    build.sirius.get_config().get_operator_params().scan_task_batch_size;

  // The scan validates each split against a contract. A planned scan gets it from DuckDB's bind
  // of the table function; this one states it from the plan's schema, with no bound read view.
  op::scan::column_requirements columns;
  columns.column_ids = info->column_ids;
  op::scan::predicate_contract predicates;
  auto const contract =
    op::scan::allocate_scan_contract(*build.read_views,
                                     std::nullopt,
                                     build.generation,
                                     build.next_scan_node++,
                                     nullptr,
                                     std::move(columns),
                                     std::move(predicates),
                                     {op::scan::materializer_kind::parquet, "sirius.plan.v1"},
                                     sirius::to_duckdb_vec(info->returned_types));
  op::scan::certification_result supported;
  supported.verdict      = op::scan::eligibility_verdict::supported;
  supported.later_checks = op::scan::check_bit(op::scan::later_check::footer_per_file);
  build.read_views->record_verdict(contract, supported);
  info->contract_id                = contract;
  info->read_views                 = build.read_views;
  info->profiles                   = build.read_views->profiles;
  info->physical_contract          = build.read_views->entry(contract).contract;
  info->physical_contract.profiles = info->profiles;
  // A fragment publishes cuDF batches directly; it has no DuckDB host exporter.
  info->physical_contract.host_export_available = false;

  return duckdb::make_uniq<op::scan::sirius_gpu_scan_operator>(
    logical_types(*node.schema),
    0,
    op::scan::make_ingestible(std::move(info)),
    contract,
    &build.sirius,
    build.read_views);
}

/// The types of @p node's columns as the engine's aggregate gives them. It adds Int32 and Int64
/// values up in 128 bits, as DuckDB does, so their sum is a HUGEINT where the plan states an
/// Int64. The columns of a PARTIAL aggregate are states, which stay as the plan states them.
duckdb::vector<sirius::logical_type> aggregated_types(const sirius_plan_node& node,
                                                      const ir::aggregate& aggregate)
{
  auto types = logical_types(*node.schema);
  if (aggregate.phase == SIRIUS_AGGREGATE_PARTIAL) { return types; }
  auto output = aggregate.keys.size();
  for (const auto& measure : aggregate.measures) {
    if (measure.function == SIRIUS_AGGREGATE_SUM &&
        node.schema->fields[output].type == SIRIUS_TYPE_INT64) {
      types[output] = sirius::logical_type::make(sirius::type_id::HUGEINT);
    }
    ++output;
  }
  return types;
}

/// A PARTIAL aggregate is the local half alone, whose output is the states. A FINAL one is the
/// merge half over its PARTITION, as the planner puts above a local half in the same process. A
/// SINGLE one is both halves, as the planner wraps a GROUP BY. With keys and no measure they give
/// the distinct keys, as the planner lowers a DISTINCT. @p types are aggregated_types().
operator_ptr aggregate_halves(const sirius_plan_node& node,
                              const ir::aggregate& aggregate,
                              duckdb::vector<sirius::logical_type> types,
                              operator_ptr input,
                              build_state& build)
{
  const auto& in = *aggregate.input->schema;
  duckdb::vector<std::unique_ptr<ast::node>> groups;
  for (auto key : aggregate.keys) {
    groups.push_back(column(in, key));
  }
  // The states of a PARTIAL aggregate, whose layout says how many columns each takes. A measure
  // of another phase gives one column.
  auto const states = ir::states_of(node);
  duckdb::vector<std::unique_ptr<ast::node>> measures;
  auto output = aggregate.keys.size();
  for (std::size_t i = 0; i < aggregate.measures.size(); ++i) {
    auto const& measure = aggregate.measures[i];
    std::vector<std::unique_ptr<ast::node>> arguments;
    constexpr std::array functions{sirius::aggregate_id::count_star,
                                   sirius::aggregate_id::sum,
                                   sirius::aggregate_id::avg,
                                   sirius::aggregate_id::min,
                                   sirius::aggregate_id::max,
                                   sirius::aggregate_id::count};
    auto function = functions[measure.function - SIRIUS_AGGREGATE_COUNT_STAR];
    if (measure.function != SIRIUS_AGGREGATE_COUNT_STAR) {
      arguments.push_back(column(in, measure.column));
    }
    measures.push_back(std::make_unique<ast::node>(
      ast::aggregate{function, std::move(arguments), types[output], false, {}}));
    output += states ? ir::state_column_types({states->states[i]}).size() : 1;
  }
  const auto& params = build.sirius.get_config().get_operator_params();
  if (aggregate.keys.empty()) {
    // Without keys the two halves are UNGROUPED_AGGREGATE and MERGE_AGGREGATE, with no
    // PARTITION between them.
    constexpr auto nulls = duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES;
    if (aggregate.phase != SIRIUS_AGGREGATE_FINAL) {
      auto local = duckdb::make_uniq<op::sirius_physical_ungrouped_aggregate>(
        std::move(types), std::move(measures), 0, nulls);
      local->children.push_back(std::move(input));
      if (aggregate.phase == SIRIUS_AGGREGATE_PARTIAL) {
        local->types = local->get_local_output_types();
        return local;
      }
      // The merge copies the final schema of the local half, so it is built before that half
      // takes the schema of its states.
      auto merge   = duckdb::make_uniq<op::sirius_physical_ungrouped_aggregate_merge>(local.get());
      local->types = local->get_local_output_types();
      merge->children.push_back(std::move(local));
      return merge;
    }
    auto merge = duckdb::make_uniq<op::sirius_physical_ungrouped_aggregate_merge>(
      std::move(types), std::move(measures), 0, nulls);
    // The states are not those of a local half of this merge: one batch can hold several rows.
    merge->set_merges_lone_batch(true);
    merge->children.push_back(std::move(input));
    return merge;
  }
  if (aggregate.phase != SIRIUS_AGGREGATE_FINAL) {
    auto local = duckdb::make_uniq<op::sirius_physical_grouped_aggregate>(
      std::move(types), std::move(measures), std::move(groups), 0);
    local->children.push_back(std::move(input));
    if (aggregate.phase == SIRIUS_AGGREGATE_PARTIAL) { return local; }
    // The merge copies the final schema of the local half. A wide integer sum's states are
    // INT64 or DECIMAL128, batch by batch, until the merge reconciles them.
    auto merge = duckdb::make_uniq<op::sirius_physical_grouped_aggregate_merge>(
      local.get(), params.hash_partition_bytes);
    auto alternate_types = local->wide_integer_sum_partial_types();
    local->set_alternate_physical_types(alternate_types);
    auto partition = duckdb::make_uniq<op::sirius_physical_partition>(
      local->types,
      0,
      op::partition_spec{local->get_output_grouping_indices(), {}, true},
      op::MemoryBarrierType::FULL,
      &build.sirius,
      params.enable_runtime_size_estimation);
    partition->set_alternate_physical_types(std::move(alternate_types));
    partition->children.push_back(std::move(local));
    op::bind_partition_input(*merge, *partition);
    merge->children.push_back(std::move(partition));
    return merge;
  }
  auto partition = duckdb::make_uniq<op::sirius_physical_partition>(
    input->types,
    0,
    op::partition_spec{std::vector<int>(aggregate.keys.begin(), aggregate.keys.end()), {}, true},
    op::MemoryBarrierType::FULL,
    &build.sirius,
    params.enable_runtime_size_estimation);
  partition->children.push_back(std::move(input));
  auto merge = duckdb::make_uniq<op::sirius_physical_grouped_aggregate_merge>(
    std::move(types), std::move(measures), std::move(groups), 0);
  // The states are not those of a local half of this merge: one batch can hold a group more
  // than once, as the states of several senders do.
  merge->set_merges_lone_batch(true);
  op::bind_partition_input(*merge, *partition);
  merge->children.push_back(std::move(partition));
  return merge;
}

/// The operators of @p aggregate under a PROJECTION that casts each sum the engine widened to
/// the type the plan states, so the node above reads the columns of @p node's schema. Without
/// such a sum there is no PROJECTION.
operator_ptr aggregate_operator(const sirius_plan_node& node,
                                const ir::aggregate& aggregate,
                                operator_ptr input,
                                build_state& build)
{
  auto const types  = aggregated_types(node, aggregate);
  auto const stated = logical_types(*node.schema);
  auto aggregated   = aggregate_halves(node, aggregate, types, std::move(input), build);
  if (types == stated) { return aggregated; }
  duckdb::vector<std::unique_ptr<ast::node>> columns;
  for (std::size_t i = 0; i < types.size(); ++i) {
    auto value = std::make_unique<ast::node>(ast::reference{static_cast<uint32_t>(i), types[i]});
    if (types[i] != stated[i]) {
      value = std::make_unique<ast::node>(ast::cast{std::move(value), stated[i]});
    }
    columns.push_back(std::move(value));
  }
  auto projected = duckdb::make_uniq<op::sirius_physical_projection>(stated, std::move(columns), 0);
  projected->children.push_back(std::move(aggregated));
  return projected;
}

/// The keys of a sort or a top-N over @p schema, as references to its columns.
duckdb::vector<duckdb::BoundOrderByNode> order_keys(const sirius_schema& schema,
                                                    const std::vector<ir::sort_key>& keys)
{
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  for (const auto& key : keys) {
    orders.emplace_back(
      key.descending ? duckdb::OrderType::DESCENDING : duckdb::OrderType::ASCENDING,
      key.nulls_first ? duckdb::OrderByNullType::NULLS_FIRST : duckdb::OrderByNullType::NULLS_LAST,
      duckdb::make_uniq<duckdb::BoundReferenceExpression>(
        sirius::to_duckdb(logical_type(schema.fields[key.column].type)), key.column));
  }
  return orders;
}

operator_ptr node_operator(const sirius_plan_node& node, build_state& build);

/// The source of edge @p id, over the sink that place_producers() put under it.
operator_ptr source_operator(std::uint32_t id, build_state& build)
{
  auto source =
    exchange::make_fragment_source(build.context, *exec::catalog_for(build.context), id, 0);
  if (auto placed = build.under.find(id); placed != build.under.end()) {
    auto const& from = build.senders.at(placed->second);
    exec::fragment_spec sender;
    sender.exchange_output = from.output;
    sender.edges           = build.edges;
    source->children.push_back(
      exchange::make_fragment_sink(sender, node_operator(*from.body, build)));
  }
  return source;
}

operator_ptr node_operator(const sirius_plan_node& node, build_state& build)
{
  if (std::holds_alternative<ir::parquet_split_scan>(node.value) ||
      std::holds_alternative<ir::parquet_scan>(node.value)) {
    return scan_operator(node, build);
  }
  if (auto source = std::get_if<ir::exchange_source>(&node.value)) {
    return source_operator(source->port.edge_id, build);
  }
  if (auto filter = std::get_if<ir::filter>(&node.value)) {
    auto kept = duckdb::make_uniq<op::sirius_physical_filter>(
      logical_types(*node.schema), to_ast(*filter->predicate), 0);
    kept->children.push_back(node_operator(*filter->input, build));
    return kept;
  }
  if (auto project = std::get_if<ir::project>(&node.value)) {
    duckdb::vector<std::unique_ptr<ast::node>> columns;
    for (const auto& expression : project->columns) {
      columns.push_back(to_ast(*expression));
    }
    auto projected = duckdb::make_uniq<op::sirius_physical_projection>(
      logical_types(*node.schema), std::move(columns), 0);
    projected->children.push_back(node_operator(*project->input, build));
    return projected;
  }
  if (auto sort = std::get_if<ir::sort>(&node.value)) {
    duckdb::vector<std::size_t> every_column(node.schema->fields.size());
    std::iota(every_column.begin(), every_column.end(), std::size_t{0});
    auto order = duckdb::make_uniq<op::sirius_physical_order>(logical_types(*node.schema),
                                                              order_keys(*node.schema, sort->keys),
                                                              std::move(every_column),
                                                              0);
    order->children.push_back(node_operator(*sort->input, build));
    return planner::make_total_sort(std::move(order),
                                    build.sirius.get_config().get_operator_params());
  }
  if (auto top_n = std::get_if<ir::top_n>(&node.value)) {
    // TOP_N keeps the first rows of each batch and MERGE_TOP_N the first of them all, as the
    // planner wraps a top-N.
    auto first = duckdb::make_uniq<op::sirius_physical_top_n>(logical_types(*node.schema),
                                                              order_keys(*node.schema, top_n->keys),
                                                              top_n->limit,
                                                              0,
                                                              nullptr,
                                                              0);
    first->children.push_back(node_operator(*top_n->input, build));
    auto merge = duckdb::make_uniq<op::sirius_physical_top_n_merge>(first.get());
    merge->children.push_back(std::move(first));
    return merge;
  }
  if (auto join = std::get_if<ir::hash_join>(&node.value)) {
    // The join takes its output types from a logical operator and nothing else from it. A
    // left semi join's are the left input's columns and a right semi and a right anti join's
    // the right input's, which is the node's schema. A null-aware left anti join is the engine's
    // MARK join, whose are the left input's columns and then the mark: true for a left row with
    // a match, false for one without, and NULL for one without where its key or any right key
    // is NULL.
    const bool not_in = join->type == SIRIUS_JOIN_NULL_AWARE_LEFT_ANTI;
    auto joined_types = logical_types(*node.schema);
    if (not_in) { joined_types.push_back(sirius::logical_type::make(sirius::type_id::BOOLEAN)); }
    duckdb::LogicalDummyScan output(duckdb::TableIndex(0));
    output.types = sirius::to_duckdb_vec(joined_types);
    duckdb::vector<sirius::join_condition> conditions;
    for (std::size_t i = 0; i < join->left_keys.size(); ++i) {
      sirius::join_condition condition;
      condition.left  = column(*join->left->schema, join->left_keys[i]);
      condition.right = column(*join->right->schema, join->right_keys[i]);
      conditions.push_back(std::move(condition));
    }
    const auto& params = build.sirius.get_config().get_operator_params();
    // The right input, which builds, is lowered before the left: place_producers() gives the
    // producers that no plan of this process reads to the sources in this order.
    auto built = node_operator(*join->right, build);
    auto probe = node_operator(*join->left, build);
    constexpr std::array types{duckdb::JoinType::INNER,
                               duckdb::JoinType::SEMI,
                               duckdb::JoinType::LEFT,
                               duckdb::JoinType::RIGHT_SEMI,
                               duckdb::JoinType::RIGHT_ANTI,
                               duckdb::JoinType::MARK,
                               duckdb::JoinType::RIGHT};
    // children[0] probes and children[1] builds: the inputs stay as the plan states them.
    auto joined = planner::make_hash_join(
      output,
      std::move(probe),
      std::move(built),
      std::move(conditions),
      types[join->type - SIRIUS_JOIN_INNER],
      params,
      {.dynamic_filter_stats_sink = &build.sirius.get_dynamic_filter_stats()});
    // A right semi and a right anti join keep their build rows and stream their probe rows
    // through them, whatever the sizes of the two: the planner's wrapping reads this, so it is
    // set first. A RIGHT join has the probe rows of a partition whole.
    if (join->type == SIRIUS_JOIN_RIGHT_SEMI || join->type == SIRIUS_JOIN_RIGHT_ANTI) {
      joined->set_kept_build_streaming(true);
    }
    auto partitioned = planner::make_partitioned_join(std::move(joined), params, &build.sirius);
    if (!not_in) { return partitioned; }
    // NOT IN keeps the left rows whose mark is false, as DuckDB states it: a filter drops a
    // row whose predicate is NULL, and the projection drops the mark.
    const auto mark = static_cast<uint32_t>(node.schema->fields.size());
    auto unmatched  = duckdb::make_uniq<op::sirius_physical_filter>(
      joined_types,
      std::make_unique<ast::node>(
        ast::unary_op{ast::unary_op::kind::op_not,
                      std::make_unique<ast::node>(ast::reference{mark, joined_types.back()})}),
      0);
    unmatched->children.push_back(std::move(partitioned));
    duckdb::vector<std::unique_ptr<ast::node>> columns;
    for (std::size_t i = 0; i < mark; ++i) {
      columns.push_back(column(*node.schema, i));
    }
    auto projected = duckdb::make_uniq<op::sirius_physical_projection>(
      logical_types(*node.schema), std::move(columns), 0);
    projected->children.push_back(std::move(unmatched));
    return projected;
  }
  if (auto join = std::get_if<ir::nested_loop_join>(&node.value)) {
    // The planner's cross product: a nested-loop join without conditions, which takes its
    // output types from a logical operator and nothing else from it.
    duckdb::LogicalDummyScan output(duckdb::TableIndex(0));
    output.types       = sirius::to_duckdb_vec(logical_types(*node.schema));
    const auto& params = build.sirius.get_config().get_operator_params();
    // The right input is lowered before the left, as a hash join's is.
    auto built = node_operator(*join->right, build);
    auto probe = node_operator(*join->left, build);
    // children[0] probes and children[1] builds: the inputs stay as the plan states them.
    auto pairs = duckdb::make_uniq<op::sirius_physical_nested_loop_join>(
      output,
      std::move(probe),
      std::move(built),
      duckdb::vector<sirius::join_condition>{},
      duckdb::JoinType::INNER,
      0);
    // The output of each task aims for cross_join_task_bytes.
    pairs->set_cross_join_task_bytes(params.cross_join_task_bytes);
    return planner::make_partitioned_join(std::move(pairs), params, &build.sirius);
  }
  // prepare() refused every other node.
  const auto& aggregate = std::get<ir::aggregate>(node.value);
  return aggregate_operator(node, aggregate, node_operator(*aggregate.input, build), build);
}

/// The edges that @p node and what is under it read.
void reads_of(const sirius_plan_node& node, std::set<std::uint32_t>& edges)
{
  if (auto source = std::get_if<ir::exchange_source>(&node.value)) {
    edges.insert(source->port.edge_id);
  }
  if (auto* right = sirius_plan_node_right_input(&node)) { reads_of(*right, edges); }
  if (auto* input = sirius_plan_node_input(&node)) { reads_of(*input, edges); }
}

}  // namespace

std::vector<const sirius_plan*> in_dependency_order(std::span<const sirius_plan* const> plans)
{
  struct ends {
    std::optional<std::uint32_t> sends;
    std::set<std::uint32_t> reads;
  };
  std::vector<ends> of(plans.size());
  for (std::size_t i = 0; i < plans.size(); ++i) {
    if (auto sink = std::get_if<ir::exchange_sink>(&plans[i]->root->value)) {
      of[i].sends = sink->port.edge_id;
    }
    reads_of(*plans[i]->root, of[i].reads);
  }
  // A plan that reads the edge it sends on is before itself, so it is never placed.
  auto const before = [&](std::size_t first, std::size_t second) {
    return of[first].sends && of[second].reads.contains(*of[first].sends);
  };
  // The first plan, in the order given, that has every plan before it placed: plans that
  // nothing orders stay as they were given.
  std::vector<const sirius_plan*> ordered;
  std::vector<bool> placed(plans.size(), false);
  while (ordered.size() < plans.size()) {
    std::size_t next = 0;
    for (; next < plans.size(); ++next) {
      if (placed[next]) { continue; }
      bool ready = true;
      for (std::size_t other = 0; other < plans.size() && ready; ++other) {
        ready = placed[other] || !before(other, next);
      }
      if (ready) { break; }
    }
    if (next == plans.size()) {
      throw sirius::invalid_input_exception(
        "in_dependency_order: the plans feed one another in a circle");
    }
    placed[next] = true;
    ordered.push_back(plans[next]);
  }
  return ordered;
}

std::variant<prepared, unsupported> prepare(std::span<const sirius_plan* const> plans,
                                            const execution_bindings& bindings)
{
  if (plans.empty()) { throw sirius::invalid_input_exception("prepare: no plan"); }
  prepared result;
  auto senders = std::make_shared<producers>();
  // The edges the plans send on, in the order of the plans.
  std::vector<std::uint32_t> sent;
  std::shared_ptr<const sirius_plan_node> root;
  for (const auto* plan : in_dependency_order(plans)) {
    const sirius_plan_node* body = plan->root.get();
    std::optional<exec::exchange_output> output;
    if (auto sink = std::get_if<ir::exchange_sink>(&body->value)) {
      if (auto refused = check_edge(*body, sink->port)) { return *refused; }
      auto const& ranks = ranks_of(sink->port, bindings);
      if (std::set<exchange::worker_t>(ranks.begin(), ranks.end()).size() != ranks.size()) {
        return *refuse(*body,
                       "edge " + std::to_string(sink->port.edge_id) +
                         " sends two partitions to one rank, and the engine sends one partition "
                         "of an edge to a rank");
      }
      output = exec::exchange_output{sink->port.edge_id, routing(sink->port, ranks)};
      body   = sink->input.get();
    } else if (auto named = std::get_if<ir::output>(&body->value)) {
      body = named->input.get();
    }
    if (auto refused = check_node(*body, result.spec.inputs)) { return *refused; }
    auto owned = std::shared_ptr<const sirius_plan_node>(ir::acquire(body));
    if (!output) {
      if (root) { throw sirius::invalid_input_exception("prepare: two plans have a result"); }
      root = std::move(owned);
    } else if (!senders->emplace(output->exchange_id, producer{std::move(owned), *output}).second) {
      throw sirius::invalid_input_exception("prepare: two plans send on edge {}",
                                            output->exchange_id);
    } else {
      sent.push_back(output->exchange_id);
    }
  }
  // An exchange source counts the ranks that have ended its edge.
  if (bindings.service) {
    for (const auto& [edge, input] : result.spec.inputs) {
      if (input.exchange->sender_count > bindings.service->world_size()) {
        return unsupported{
          "ExchangeSource",
          "edge " + std::to_string(edge) + " has " + std::to_string(input.exchange->sender_count) +
            " senders, and the engine takes one sender of an edge from each of "
            "the " +
            std::to_string(bindings.service->world_size()) + " ranks of the exchange"};
      }
    }
  }
  // The root is the plan with the result; else the last plan that no plan of this process
  // reads, whose sink is the fragment's exchange output. Any other plan that no plan of this
  // process reads goes under an exchange source (place_producers()).
  std::vector<std::uint32_t> unread;
  for (auto id : sent) {
    if (!result.spec.inputs.contains(id)) { unread.push_back(id); }
  }
  if (!root && !unread.empty()) {
    auto last                   = senders->extract(unread.back());
    root                        = last.mapped().body;
    result.spec.exchange_output = last.mapped().output;
    unread.pop_back();
  }
  // The plans feed one another in no circle, so one of them is read by none of them.
  auto under = std::make_shared<placement>();
  place_producers(*root, *senders, unread, *under);
  if (!unread.empty()) {
    return unsupported{
      "ExchangeSink",
      "edge " + std::to_string(unread.back()) +
        " is read by no plan of this process, and no plan after its sender has an exchange "
        "source that only other processes send to, which the sink could run under"};
  }
  if (result.spec.exchange_output || !result.spec.inputs.empty()) {
    if (bindings.execution_id.empty()) {
      throw sirius::invalid_input_exception(
        "prepare: plans with ports need the id of their execution");
    }
    result.spec.edges =
      exec::exchange_edges{bindings.service, exchange_query(bindings.execution_id)};
  }
  auto edges = result.spec.edges.value_or(exec::exchange_edges{});
  // The spec outlives the caller's plan handles.
  result.spec.operators = [root, senders, under, edges](duckdb::ClientContext& context) {
    auto sirius = context.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    if (!sirius) {
      throw sirius::invalid_input_exception("prepare: Sirius is not registered on this connection");
    }
    build_state build{context, *sirius, *senders, *under, edges};
    return node_operator(*root, build);
  };
  return result;
}

}  // namespace sirius::plan
