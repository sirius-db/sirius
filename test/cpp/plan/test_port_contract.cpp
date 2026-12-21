// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

// What port_difference() reports for a sink and a source of one edge: nothing where they state
// one contract, and each field of the contract that they can state differently.

#include "c_api/plan_internal.hpp"
#include "plan/port_contract.hpp"

#include <catch.hpp>
#include <sirius/plan/plan.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using sirius::plan::port_difference;

namespace {

namespace ir = sirius::c_api::plan;
using namespace sirius;  // NOLINT

const Field flag{"flag", DataType::string, true};
const Field mode{"mode", DataType::string, true};
const Field price{"price", DataType::float64, true};

/// Rows of @p fields. No file is read.
Relation rows_of(std::vector<Field> fields)
{
  std::vector<ScanSplit> splits{{"/data/a.parquet", 0, 100}};
  return Relation::scan_parquet_splits("rows", splits, Schema::create(fields).value()).value();
}

/// An edge of 2 partitions that 2 plans send on, by the hash of column 0.
Port hashed() { return {7, PartitionScheme::hash, HashFunction::murmur3, {0}, 2, 2}; }

/// A plan whose root is the sink of @p port over @p rows.
Plan sink_of(const Relation& rows, const Port& port)
{
  return Plan::from_root(rows.exchange_sink(port).value()).value();
}

/// A plan whose root is the source of partition 0 of @p port, which reads @p fields.
Plan source_of(std::vector<Field> fields, const Port& port)
{
  return Plan::from_root(Relation::exchange_source(Schema::create(fields).value(), port, 0)
                           .value()
                           .output("result")
                           .value())
    .value();
}

std::optional<std::string> difference(const Plan& sink, const Plan& source)
{
  return port_difference(*sink.c_plan()->root,
                         *std::get<ir::output>(source.c_plan()->root->value).input);
}

}  // namespace

TEST_CASE("a sink and a source that state one contract do not differ", "[plan][port_contract]")
{
  auto const sink = sink_of(rows_of({flag, mode, price}), hashed());
  CHECK_FALSE(difference(sink, source_of({flag, mode, price}, hashed())).has_value());
  // Each end names the columns for its own plan, and the edge matches them by position.
  CHECK_FALSE(difference(sink,
                         source_of({{"f", DataType::string, false},
                                    {"m", DataType::string, false},
                                    {"p", DataType::float64, false}},
                                   hashed()))
                .has_value());
}

TEST_CASE("a sink and a source differ in the columns that cross their edge",
          "[plan][port_contract]")
{
  auto const sink = sink_of(rows_of({flag, mode, price}), hashed());
  auto found      = difference(sink, source_of({flag, mode}, hashed()));
  REQUIRE(found.has_value());
  CHECK_THAT(*found, ContainsSubstring("3 columns") && ContainsSubstring("reads 2"));

  found = difference(sink, source_of({flag, mode, {"price", DataType::int64, true}}, hashed()));
  REQUIRE(found.has_value());
  CHECK_THAT(
    *found,
    ContainsSubstring("column 2") && ContainsSubstring("Float64") && ContainsSubstring("Int64"));
}

TEST_CASE("a sink and a source differ in how their edge is partitioned", "[plan][port_contract]")
{
  auto const sink = sink_of(rows_of({flag, mode, price}), hashed());
  auto const read = [&](const Port& port) {
    auto found = difference(sink, source_of({flag, mode, price}, port));
    REQUIRE(found.has_value());
    return *found;
  };

  CHECK_THAT(read(Port{7, PartitionScheme::broadcast, std::nullopt, {}, 2, 2}),
             ContainsSubstring("partition scheme") && ContainsSubstring("HASH") &&
               ContainsSubstring("BROADCAST"));

  auto other_key = hashed();
  other_key.keys = {1};
  CHECK_THAT(
    read(other_key),
    ContainsSubstring("key columns") && ContainsSubstring("[0]") && ContainsSubstring("[1]"));
  auto more_keys = hashed();
  more_keys.keys = {0, 1};
  CHECK_THAT(read(more_keys), ContainsSubstring("key columns") && ContainsSubstring("[0, 1]"));

  auto more_partitions            = hashed();
  more_partitions.partition_count = 3;
  CHECK_THAT(read(more_partitions),
             ContainsSubstring("2 partitions") && ContainsSubstring("source 3"));

  auto fewer_senders         = hashed();
  fewer_senders.sender_count = 1;
  CHECK_THAT(read(fewer_senders), ContainsSubstring("2 senders") && ContainsSubstring("source 1"));
}

TEST_CASE("a sink and a source differ in the hash function of their edge", "[plan][port_contract]")
{
  auto const sink   = sink_of(rows_of({flag, mode, price}), hashed());
  auto const source = source_of({flag, mode, price}, hashed());
  // The plan builder knows one hash function, so the second is stated here.
  auto const& made = *std::get<ir::output>(source.c_plan()->root->value).input;
  auto reads       = std::get<ir::exchange_source>(made.value);
  reads.port.hash  = SIRIUS_HASH_MURMUR3 + 1;
  const sirius_plan_node other(ir::acquire(made.schema.get()), std::move(reads), made.depth);

  auto const found = port_difference(*sink.c_plan()->root, other);
  REQUIRE(found.has_value());
  CHECK_THAT(*found, ContainsSubstring("hash function") && ContainsSubstring("MURMUR3"));
}

TEST_CASE("a sink and a source differ in the aggregate states that cross their edge",
          "[plan][port_contract]")
{
  std::size_t keys[] = {0};
  Measure sum[]      = {{AggregateFunction::sum, 1, "total"}};
  auto const partial = rows_of({flag, price}).aggregate(AggregatePhase::partial, keys, sum).value();
  auto port          = hashed();
  auto const sink    = sink_of(partial, port);
  auto const fields  = std::vector<Field>{flag, {"total", DataType::float64, true}};

  port.states = {{AggregateFunction::sum, DataType::float64}};
  CHECK_FALSE(difference(sink, source_of(fields, port)).has_value());

  // One Float64 column either way, so only the states tell the two ends apart.
  port.states = {{AggregateFunction::min, DataType::float64}};
  auto found  = difference(sink, source_of(fields, port));
  REQUIRE(found.has_value());
  CHECK_THAT(*found,
             ContainsSubstring("aggregate state 0") && ContainsSubstring("sum(Float64)") &&
               ContainsSubstring("min(Float64)"));

  port.states.clear();
  found = difference(sink, source_of(fields, port));
  REQUIRE(found.has_value());
  CHECK_THAT(*found, ContainsSubstring("1 aggregate states") && ContainsSubstring("reads 0"));
}
