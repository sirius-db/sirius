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

#include "catch.hpp"
#include "exec/fragment_edges.hpp"
#include "sirius/exception.hpp"

#include <cstdint>
#include <optional>
#include <set>
#include <utility>
#include <variant>
#include <vector>

namespace {

using namespace sirius::exchange;
using Catch::Matchers::ContainsSubstring;
using sirius::invalid_input_exception;
using sirius::logical_type;
using sirius::type_id;
using sirius::exec::final_result;
using sirius::exec::fragment_edges;
using sirius::exec::ordinary_output;

// One recorded Q6 shape, with synthetic logical workers. i1 and i3 shared a process.
// The translated FP64 column says nothing about the accuracy of the partial SUM.
constexpr execution_id attempt{0x8123456789abcdefULL, 0xfedcba9876543210ULL};
constexpr worker_t i1 = 7, i2 = 42, i3 = 13;
constexpr inbox_key inbox{attempt, 3, i1};

exchange_schema partial_sum() { return {{18, logical_type::make(type_id::DOUBLE), true}}; }

fragment_edges receiver()
{
  return {attempt, i1, {{.edge = 3, .schema = partial_sum(), .expected_count = 2}}, final_result{}};
}

fragment_edges producer(worker_t worker, worker_t slot)
{
  return {attempt,
          worker,
          {},
          exchange_output{.edge = 3, .slot = slot, .schema = partial_sum(), .targets = {i1}}};
}

resolved_members mapping() { return {inbox, {{0, i2}, {1, i3}}}; }

TEST_CASE("Q6 Gather resolves two independent senders to one inbox", "[exchange][fragment_edges]")
{
  auto root = receiver();
  REQUIRE_NOTHROW(validate_fragment_edges(root));
  auto const first  = producer(i2, 0);
  auto const second = producer(i3, 1);
  CHECK_NOTHROW(validate_fragment_edges(first));
  CHECK_NOTHROW(validate_fragment_edges(second));

  // The receiver's first request only gave a count. Even two plausible arrivals prove nothing.
  CHECK_FALSE(match_fragment_edge(first, root));
  CHECK_FALSE(match_fragment_edge(second, root));
  CHECK_FALSE(match_fragment_edge(producer(0, 0), root));
  CHECK_FALSE(match_fragment_edge(producer(1, 1), root));

  root.inputs.front().logical_slots = std::vector<worker_t>{0, 1};
  CHECK_FALSE(match_fragment_edge(first, root));
  CHECK_FALSE(match_fragment_edge(second, root));
  CHECK_THROWS_WITH(match_fragment_edge(producer(i3, 2), root), ContainsSubstring("slot 2"));

  auto const members = mapping();
  auto const b       = match_fragment_edge(second, root, &members);
  auto const a       = match_fragment_edge(first, root, &members);
  REQUIRE(a);
  REQUIRE(b);
  CHECK(*a == stream_key{attempt, 3, i2, i1});
  CHECK(*b == stream_key{attempt, 3, i3, i1});
  CHECK(a->inbox() == inbox);
  CHECK(b->inbox() == inbox);
}

TEST_CASE("a fragment can gather multiple inputs and send its output", "[exchange][fragment_edges]")
{
  auto middle                         = receiver();
  middle.inputs.front().logical_slots = std::vector<worker_t>{91, 12};
  middle.inputs.insert(middle.inputs.begin(),
                       exchange_input{.edge = 4, .schema = partial_sum(), .expected_count = 1});
  middle.output = exchange_output{.edge = 5, .slot = 6, .schema = partial_sum(), .targets = {9}};
  resolved_members const upstream{inbox, {{12, i3}, {91, i2}}};
  CHECK(match_fragment_edge(producer(i2, 91), middle, &upstream) == stream_key{attempt, 3, i2, i1});

  auto last                          = receiver();
  last.worker                        = 9;
  last.inputs.front().edge           = 5;
  last.inputs.front().expected_count = 1;
  resolved_members const downstream{{attempt, 5, 9}, {{6, i1}}};
  CHECK(match_fragment_edge(middle, last, &downstream) == stream_key{attempt, 5, i1, 9});

  middle.inputs.push_back(middle.inputs.back());
  CHECK_THROWS_WITH(validate_fragment_edges(middle), ContainsSubstring("duplicate input"));
}

TEST_CASE("a fragment sending to its own inbox checks both declarations locally",
          "[exchange][fragment_edges]")
{
  auto both                         = receiver();
  both.inputs.front().logical_slots = std::vector<worker_t>{0, 1};
  both.output                       = producer(i1, 1).output;
  auto& out                         = std::get<exchange_output>(both.output);
  SECTION("compatible local sender still needs a trusted mapping")
  {
    CHECK_NOTHROW(validate_fragment_edges(both));
    CHECK_FALSE(match_fragment_edge(both, both));
    resolved_members const members{inbox, {{0, i2}, {1, i1}}};
    CHECK(match_fragment_edge(both, both, &members) == stream_key{attempt, 3, i1, i1});
  }
  SECTION("schema conflicts even when only the count is known")
  {
    both.inputs.front().logical_slots.reset();
    out.schema.front().type = logical_type::make(type_id::BIGINT);
    CHECK_THROWS_WITH(validate_fragment_edges(both), ContainsSubstring("column"));
    CHECK_THROWS_WITH(match_fragment_edge(producer(i2, 0), both), ContainsSubstring("column"));
  }
  SECTION("slot outside the declared layout")
  {
    out.slot = 9;
    CHECK_THROWS_WITH(validate_fragment_edges(both), ContainsSubstring("slot 9"));
  }
}

TEST_CASE("a self-send respects either view's inbox layout in both directions",
          "[exchange][fragment_edges][shared_inbox]")
{
  auto count_only                     = receiver();
  count_only.output                   = producer(i1, 0).output;
  auto layout                         = count_only;
  layout.inputs.front().logical_slots = std::vector<worker_t>{0, 9};

  CHECK_FALSE(match_fragment_edge(layout, count_only));
  CHECK_FALSE(match_fragment_edge(count_only, layout));
  resolved_members members{inbox, {{0, i1}, {1, i2}}};
  CHECK_THROWS_AS(validate_fragment_members(layout, members), invalid_input_exception);
  CHECK_THROWS_AS(match_fragment_edge(layout, count_only, &members), invalid_input_exception);
  CHECK_THROWS_AS(match_fragment_edge(count_only, layout, &members), invalid_input_exception);

  members.senders.back().slot = 9;
  stream_key const key{attempt, 3, i1, i1};
  CHECK(match_fragment_edge(layout, count_only, &members) == key);
  CHECK(match_fragment_edge(count_only, layout, &members) == key);

  // The more detailed layout cannot replace the other view's schema check.
  count_only.output                                 = final_result{};
  count_only.inputs.front().schema.front().nullable = false;
  CHECK_THROWS_AS(match_fragment_edge(layout, count_only, &members), invalid_input_exception);
}

TEST_CASE("two declarations of one inbox must agree before a roster arrives",
          "[exchange][fragment_edges][shared_inbox]")
{
  auto a   = receiver();
  a.output = producer(i1, 0).output;
  auto b   = a;
  SECTION("different counts")
  {
    b.inputs.front().expected_count = 3;
    CHECK_THROWS_AS(match_fragment_edge(a, b), invalid_input_exception);
    CHECK_THROWS_AS(match_fragment_edge(b, a), invalid_input_exception);
  }
  SECTION("only the set of slots matters")
  {
    a.inputs.front().logical_slots = std::vector<worker_t>{0, 9};
    b.inputs.front().logical_slots = std::vector<worker_t>{0, 1};
    CHECK_THROWS_AS(match_fragment_edge(a, b), invalid_input_exception);
    CHECK_THROWS_AS(match_fragment_edge(b, a), invalid_input_exception);

    b.inputs.front().logical_slots = std::vector<worker_t>{9, 0};
    CHECK_FALSE(match_fragment_edge(a, b));
    CHECK_FALSE(match_fragment_edge(b, a));
    resolved_members const members{inbox, {{0, i1}, {9, i2}}};
    CHECK(match_fragment_edge(a, b, &members) == stream_key{attempt, 3, i1, i1});
    CHECK(match_fragment_edge(b, a, &members) == stream_key{attempt, 3, i1, i1});
  }
}

TEST_CASE("a producer's other inboxes do not constrain the receiver",
          "[exchange][fragment_edges][shared_inbox]")
{
  auto sender   = producer(i1, 0);
  sender.inputs = {{.edge = 3, .schema = partial_sum(), .expected_count = 1}};
  SECTION("same edge on another worker") { sender.worker = i2; }
  SECTION("different edge on the same worker") { sender.inputs.front().edge = 4; }
  resolved_members const members{inbox, {{0, sender.worker}, {1, i3}}};
  CHECK(match_fragment_edge(sender, receiver(), &members) ==
        stream_key{attempt, 3, sender.worker, i1});
}

TEST_CASE("known senders to one inbox must agree before and after resolution",
          "[exchange][fragment_edges][sender_claims]")
{
  auto both                         = receiver();
  both.inputs.front().logical_slots = std::vector<worker_t>{0, 1};
  both.output                       = producer(i1, 1).output;
  auto const left                   = producer(i2, 0);
  auto const right                  = producer(i3, 1);
  auto const normal                 = mapping();
  resolved_members const with_self{inbox, {{0, i2}, {1, i1}}};
  resolved_members const swapped{inbox, {{0, i1}, {1, i2}}};

  CHECK_FALSE(match_fragment_edge(left, both));
  CHECK(match_fragment_edge(left, both, &with_self) == stream_key{attempt, 3, i2, i1});
  CHECK(match_fragment_edge(both, both, &with_self) == stream_key{attempt, 3, i1, i1});
  CHECK_THROWS_AS(match_fragment_edge(right, both), invalid_input_exception);
  CHECK_THROWS_AS(match_fragment_edge(right, both, &normal), invalid_input_exception);
  CHECK_THROWS_AS(match_fragment_edge(producer(i2, 1), both, &swapped), invalid_input_exception);
  CHECK_THROWS_AS(match_fragment_edge(producer(i1, 0), both), invalid_input_exception);

  // The peer matches slot 0. Only the receiver's own sender is missing from this mapping.
  CHECK_THROWS_AS(match_fragment_edge(left, both, &normal), invalid_input_exception);
  both.inputs.front().logical_slots.reset();
  CHECK_THROWS_AS(match_fragment_edge(right, both), invalid_input_exception);
  CHECK_FALSE(match_fragment_edge(left, both));
  both.inputs.front().expected_count = 1;
  CHECK_THROWS_AS(match_fragment_edge(left, both), invalid_input_exception);

  // Two copies of the same claim still name just one sender.
  resolved_members const alone{inbox, {{1, i1}}};
  CHECK_FALSE(match_fragment_edge(producer(i1, 1), both));
  CHECK(match_fragment_edge(producer(i1, 1), both, &alone) == stream_key{attempt, 3, i1, i1});
}

TEST_CASE("a mapping must assign the receiver's sender to its declared slot",
          "[exchange][fragment_edges][sender_claims]")
{
  auto both                          = receiver();
  both.inputs.front().expected_count = 3;
  both.inputs.front().logical_slots  = std::vector<worker_t>{0, 1, 2};
  both.output                        = producer(i1, 1).output;
  auto const left                    = producer(i2, 0);
  resolved_members members{inbox, {{0, i2}, {1, i1}, {2, i3}}};
  REQUIRE(match_fragment_edge(left, both, &members) == stream_key{attempt, 3, i2, i1});
  // Keep the peer, legal slots and worker set unchanged. Only the other assignments move.
  std::swap(members.senders[1].worker, members.senders[2].worker);
  CHECK_THROWS_WITH(match_fragment_edge(left, both, &members), ContainsSubstring("sender 7"));
}

TEST_CASE("an output for a different inbox imposes no sender claim on this input",
          "[exchange][fragment_edges][sender_claims]")
{
  auto root          = receiver();
  auto const right   = producer(i3, 1);
  auto const members = mapping();
  root.output        = producer(i1, 1).output;
  auto& out          = std::get<exchange_output>(root.output);
  SECTION("different edge") { out.edge = 4; }
  SECTION("different receiver") { out.targets = {9}; }
  CHECK_FALSE(match_fragment_edge(right, root));
  CHECK(match_fragment_edge(right, root, &members) == stream_key{attempt, 3, i3, i1});
}

TEST_CASE("a receiver can check its own assignment without a producer plan",
          "[exchange][fragment_edges][inbox_members]")
{
  auto root          = receiver();
  auto const members = mapping();
  CHECK(validate_fragment_members(root, members) == std::set<worker_t>{i2, i3});
  root.output = producer(i1, 1).output;
  CHECK_THROWS_AS(validate_fragment_members(root, members), invalid_input_exception);
  resolved_members const with_self{inbox, {{0, i2}, {1, i1}}};
  CHECK(validate_fragment_members(root, with_self) == std::set<worker_t>{i1, i2});
  std::get<exchange_output>(root.output).targets = {9};
  CHECK(validate_fragment_members(root, members) == std::set<worker_t>{i2, i3});
  root.inputs.front().edge = 4;
  CHECK_THROWS_AS(validate_fragment_members(root, members), invalid_input_exception);
}

TEST_CASE("invalid sender counts and layouts fail before resolution", "[exchange][fragment_edges]")
{
  auto root   = receiver();
  auto& input = root.inputs.front();
  SECTION("zero senders cannot supply a Gather") { input.expected_count = 0; }
  SECTION("empty layout is not an unknown layout") { input.logical_slots.emplace(); }
  SECTION("layout size") { input.logical_slots = std::vector<worker_t>{0}; }
  SECTION("duplicate slot in the layout") { input.logical_slots = std::vector<worker_t>{0, 0}; }
  CHECK_THROWS_AS(validate_fragment_edges(root), invalid_input_exception);
  CHECK_THROWS_AS(match_fragment_edge(producer(i2, 0), root), invalid_input_exception);
}

TEST_CASE("resolved members must cover the declared layout exactly", "[exchange][fragment_edges]")
{
  auto root         = receiver();
  auto members      = mapping();
  auto const sender = producer(i2, 0);
  SECTION("incomplete mapping") { members.senders.pop_back(); }
  SECTION("two members claim slot zero") { members.senders[1].slot = 0; }
  SECTION("one member fills two slots") { members.senders[1].worker = i2; }
  SECTION("even an unrelated slot must fit the layout")
  {
    root.inputs.front().logical_slots = std::vector<worker_t>{0, 9};
  }
  SECTION("a member may not claim another slot")
  {
    std::swap(members.senders[0].worker, members.senders[1].worker);
  }
  SECTION("unlisted member") { members.senders[0].worker = 99; }
  CHECK_THROWS_AS(match_fragment_edge(sender, root, &members), invalid_input_exception);
}

TEST_CASE("both halves of the attempt must match before resolution", "[exchange][fragment_edges]")
{
  auto root = receiver();
  SECTION("different high half") { root.execution.hi ^= 1; }
  SECTION("different low half") { root.execution.lo ^= 1; }
  CHECK_THROWS_WITH(match_fragment_edge(producer(i2, 0), root), ContainsSubstring("attempt"));
}

TEST_CASE("edge and target conflicts are rejected even while membership is unresolved",
          "[exchange][fragment_edges]")
{
  auto root         = receiver();
  auto const sender = producer(i2, 0);
  SECTION("edge") { root.inputs.front().edge = 4; }
  SECTION("target") { root.worker = 17; }
  CHECK_THROWS_AS(match_fragment_edge(sender, root), invalid_input_exception);
}

TEST_CASE("a Gather checks both ends and the scope of its mapping", "[exchange][fragment_edges]")
{
  auto sender  = producer(i2, 0);
  auto root    = receiver();
  auto members = mapping();
  SECTION("reserved attempt") { sender.execution = root.execution = members.inbox.execution = {}; }
  SECTION("different high half") { sender.execution.hi ^= 1; }
  SECTION("different low half") { sender.execution.lo ^= 1; }
  SECTION("undeclared edge") { root.inputs.front().edge = 4; }
  SECTION("wrong receiver") { root.worker = 17; }
  SECTION("mapping from another attempt") { members.inbox.execution.lo ^= 1; }
  SECTION("mapping from another edge") { members.inbox.edge = 4; }
  SECTION("mapping for another receiver") { members.inbox.receiver = 17; }
  CHECK_THROWS_AS(match_fragment_edge(sender, root, &members), invalid_input_exception);
}

TEST_CASE("schema checks use ordered column identities, exact logical types and nullability",
          "[exchange][fragment_edges]")
{
  auto sender                = producer(i2, 0);
  auto root                  = receiver();
  auto& columns              = std::get<exchange_output>(sender.output).schema;
  columns                    = {{8, logical_type::make_decimal(38, 4), true},
                                {9, logical_type::make_decimal(38, 4), true}};
  root.inputs.front().schema = columns;
  auto const members         = mapping();
  REQUIRE(match_fragment_edge(sender, root, &members));
  SECTION("column order with identical types") { std::swap(columns[0], columns[1]); }
  SECTION("column count") { columns.pop_back(); }
  SECTION("type") { columns[0].type = logical_type::make(type_id::BIGINT); }
  SECTION("nullable") { columns[0].nullable = false; }
  SECTION("precision") { columns[0].type = logical_type::make_decimal(37, 4); }
  SECTION("scale") { columns[0].type = logical_type::make_decimal(38, 3); }
  CHECK_THROWS_WITH(match_fragment_edge(sender, root), ContainsSubstring("column"));
}

TEST_CASE("a nullable FP64 partial sum cannot satisfy DECIMAL(38,4)", "[exchange][fragment_edges]")
{
  auto root                               = receiver();
  root.inputs.front().schema.front().type = logical_type::make_decimal(38, 4);
  auto const members                      = mapping();
  CHECK_THROWS_WITH(match_fragment_edge(producer(i2, 0), root, &members),
                    ContainsSubstring("DECIMAL(38,4)"));
}

TEST_CASE("invalid or underspecified columns fail at declaration", "[exchange][fragment_edges]")
{
  auto root     = receiver();
  auto& columns = root.inputs.front().schema;
  SECTION("empty schema") { columns.clear(); }
  SECTION("duplicate column") { columns.push_back(columns.front()); }
  SECTION("placeholder") { columns.front().type = {}; }
  SECTION("unrecognized type")
  {
    columns.front().type = logical_type::make(static_cast<type_id>(255));
  }
  SECTION("nested type") { columns.front().type = logical_type::make(type_id::STRUCT); }
  SECTION("missing precision") { columns.front().type = logical_type::make_decimal(0, 0); }
  SECTION("too wide") { columns.front().type = logical_type::make_decimal(39, 0); }
  SECTION("scale exceeds precision") { columns.front().type = logical_type::make_decimal(4, 5); }
  CHECK_THROWS_AS(validate_fragment_edges(root), invalid_input_exception);
}

TEST_CASE("an open input preserves unknown, zero and positive row estimates",
          "[exchange][fragment_edges]")
{
  auto root          = receiver();
  auto const members = mapping();
  for (auto rows : std::vector<std::optional<std::uint64_t>>{std::nullopt, 0, 123}) {
    root.inputs.front().estimated_rows = rows;
    auto const copy                    = root;
    CHECK(match_fragment_edge(producer(i2, 0), copy, &members));
    CHECK(copy.inputs.front().estimated_rows == rows);
  }
}

TEST_CASE("only an Exchange output can serve as a producer", "[exchange][fragment_edges]")
{
  auto sender = producer(i2, 0);
  REQUIRE(std::holds_alternative<exchange_output>(sender.output));
  SECTION("ordinary stream") { sender.output = ordinary_output{}; }
  SECTION("final result") { sender.output = final_result{}; }
  CHECK_NOTHROW(validate_fragment_edges(sender));
  CHECK_THROWS_WITH(match_fragment_edge(sender, receiver()), ContainsSubstring("Exchange output"));
}

TEST_CASE("unsupported routing, ordering and targets never default to Gather",
          "[exchange][fragment_edges]")
{
  auto sender = producer(i2, 0);
  auto& out   = std::get<exchange_output>(sender.output);
  SECTION("empty targets") { out.targets.clear(); }
  SECTION("repeated target")
  {
    out.targets = {9, 4, 9};
    CHECK_THROWS_WITH(validate_fragment_edges(sender), ContainsSubstring("duplicate target 9"));
  }
  SECTION("multiple Gather targets") { out.targets = {9, 4}; }
  SECTION("broadcast") { out.routing = exchange_routing::broadcast; }
  SECTION("range") { out.routing = exchange_routing::range; }
  SECTION("hash") { out.routing = exchange_routing::hash; }
  SECTION("ordered output") { out.ordered = true; }
  SECTION("ordered input")
  {
    sender.inputs = {{.edge = 1, .schema = partial_sum(), .expected_count = 2, .ordered = true}};
  }
  auto const original = out.targets;
  CHECK_THROWS_AS(validate_fragment_edges(sender), invalid_input_exception);
  CHECK(out.targets == original);
}

}  // namespace
