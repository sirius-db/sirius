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
#include "exchange/exchange_contract.hpp"
#include "sirius/exception.hpp"

#include <array>
#include <set>
#include <utility>
#include <vector>

namespace {

using namespace sirius::exchange;
using sirius::invalid_input_exception;
using sirius::logical_type;
using sirius::type_id;

constexpr execution_id attempt{11, 22};
constexpr inbox_key inbox{attempt, 3, 7};

exchange_input input()
{
  return {
    .edge = 3, .schema = {{18, logical_type::make(type_id::DOUBLE), true}}, .expected_count = 2};
}

exchange_output output()
{
  return {.edge = 3, .slot = 0, .schema = input().schema, .targets = {7}};
}

TEST_CASE("an inbox can validate a complete roster without an output port",
          "[exchange][exchange_contract]")
{
  auto in = input();
  input_port const receiver{attempt, 7, in};
  resolved_members const members{inbox, {{91, 42}, {12, 13}}};
  REQUIRE_NOTHROW(validate_input(receiver));
  CHECK(validate_members(receiver, members) == std::set<worker_t>{13, 42});
  in.logical_slots = std::vector<worker_t>{12, 91};
  CHECK(validate_members(receiver, members) == std::set<worker_t>{13, 42});
  in.expected_count = 0;
  CHECK_THROWS_AS(validate_members(receiver, members), invalid_input_exception);
}

TEST_CASE("inbox validation checks identity, completeness and layout before projecting workers",
          "[exchange][exchange_contract]")
{
  auto in          = input();
  in.logical_slots = std::vector<worker_t>{0, 1};
  resolved_members members{inbox, {{0, 42}, {1, 13}}};
  SECTION("execution high half") { members.inbox.execution.hi ^= 1; }
  SECTION("execution low half") { members.inbox.execution.lo ^= 1; }
  SECTION("edge") { members.inbox.edge = 4; }
  SECTION("receiver") { members.inbox.receiver = 8; }
  SECTION("missing member") { members.senders.pop_back(); }
  SECTION("empty roster") { members.senders.clear(); }
  SECTION("slot used twice") { members.senders[1].slot = 0; }
  SECTION("identical assignments are still duplicate roster entries")
  {
    members.senders[1] = members.senders[0];
  }
  SECTION("worker used twice") { members.senders[1].worker = 42; }
  SECTION("wrong layout") { members.senders[1].slot = 9; }
  SECTION("malformed input with a matching roster") { in.schema.clear(); }
  CHECK_THROWS_AS(validate_members({attempt, 7, in}, members), invalid_input_exception);
}

TEST_CASE("a roster rejects identical assignments without a slot layout",
          "[exchange][exchange_contract]")
{
  auto in        = input();
  auto const out = output();
  in.logical_slots.reset();
  input_port const receiver{attempt, 7, in};
  output_port const sender{attempt, 42, out};
  resolved_members members{inbox, {{0, 42}, {1, 13}}};
  REQUIRE(validate_members(receiver, members) == std::set<worker_t>{13, 42});
  REQUIRE(match_exchange(sender, receiver, &members) == stream_key{attempt, 3, 42, 7});

  // Keep the count and the producer's assignment valid so only the duplicate can fail.
  members.senders[1] = members.senders[0];
  CHECK_THROWS_AS(validate_members(receiver, members), invalid_input_exception);
  CHECK_THROWS_AS(match_exchange(sender, receiver, &members), invalid_input_exception);
}

TEST_CASE("an inbox checks every known claim independently of producer plans",
          "[exchange][exchange_contract]")
{
  auto in           = input();
  in.expected_count = 3;
  input_port const receiver{attempt, 7, in};
  resolved_members const members{inbox, {{0, 42}, {1, 7}, {2, 13}}};
  std::array claims{sender_claim{1, 7}, sender_claim{2, 13}};
  CHECK(validate_members(receiver, members, claims) == std::set<worker_t>{7, 13, 42});
  std::swap(claims[0].worker, claims[1].worker);
  CHECK_THROWS_AS(validate_members(receiver, members, claims), invalid_input_exception);
}

TEST_CASE("independent ports check both identities and their schema without resolving senders",
          "[exchange][exchange_contract]")
{
  auto in  = input();
  auto out = output();
  input_port receiver{attempt, 7, in};
  output_port sender{attempt, 42, out};
  REQUIRE_NOTHROW(validate_output(sender));
  REQUIRE_FALSE(match_exchange(sender, receiver));
  SECTION("attempt") { sender.execution.hi ^= 1; }
  SECTION("edge") { out.edge = 4; }
  SECTION("target") { receiver.receiver = 9; }
  SECTION("type") { out.schema.front().type = logical_type::make_decimal(38, 4); }
  SECTION("unsupported routing") { out.routing = exchange_routing::hash; }
  SECTION("reserved execution") { sender.execution = receiver.execution = {}; }
  CHECK_THROWS_AS(match_exchange(sender, receiver), invalid_input_exception);
}

TEST_CASE("a valid roster alone cannot certify a peer schema", "[exchange][exchange_contract]")
{
  auto in  = input();
  auto out = output();
  input_port const receiver{attempt, 7, in};
  output_port const sender{attempt, 42, out};
  resolved_members const members{inbox, {{0, 42}, {1, 13}}};
  REQUIRE(validate_members(receiver, members) == std::set<worker_t>{13, 42});
  REQUIRE(match_exchange(sender, receiver, &members) == stream_key{attempt, 3, 42, 7});
  out.schema.front().nullable = false;
  CHECK_THROWS_AS(match_exchange(sender, receiver, &members), invalid_input_exception);
}

TEST_CASE("independent sender claims are scoped to one inbox and never establish membership",
          "[exchange][exchange_contract]")
{
  auto in  = input();
  auto out = output();
  input_port const receiver{attempt, 7, in};
  output_port const sender{attempt, 42, out};
  resolved_members const members{inbox, {{0, 42}, {1, 13}}};
  std::array claims{sender_claim{1, 13}, sender_claim{0, 42}, sender_claim{1, 13}};
  CHECK_FALSE(match_exchange(sender, receiver, nullptr, claims));
  CHECK(match_exchange(sender, receiver, &members, claims) == stream_key{attempt, 3, 42, 7});
  SECTION("different workers claim one slot") { claims[2] = {1, 7}; }
  SECTION("one worker claims different slots") { claims[2] = {2, 13}; }
  SECTION("more workers than expected") { claims[2] = {2, 7}; }
  SECTION("known sender outside a proven layout")
  {
    in.logical_slots = std::vector<worker_t>{0, 9};
  }
  CHECK_THROWS_AS(match_exchange(sender, receiver, nullptr, claims), invalid_input_exception);
  CHECK_THROWS_AS(match_exchange(sender, receiver, &members, claims), invalid_input_exception);
}

}  // namespace
