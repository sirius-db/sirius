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

#include "dynamic_filter_accumulation_test_utils.hpp"
#include "op/dynamic_filter/build_input_certification.hpp"
#include "op/dynamic_filter/complete_build_inventory.hpp"
#include "op/dynamic_filter/dynamic_filter_stats.hpp"
#include "partitioned_join_test_utils.hpp"
#include "utils/host_allocation_fault.hpp"
#include "utils/log_test_utils.hpp"
#include "utils/test_physical_operator.hpp"

#include <catch.hpp>

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace {

using decision  = sirius::op::build_input_port_decision;
using ledger    = sirius::op::build_arrival_ledger;
using port_info = sirius::op::build_input_port_facts;
using reason    = sirius::op::build_input_decline_reason;
namespace acc   = sirius::test::accumulation;
namespace op    = sirius::op;
namespace util  = sirius::test::operator_utils;

static_assert(!std::is_copy_constructible_v<sirius::op::build_input_certification>);
static_assert(std::is_nothrow_move_constructible_v<sirius::op::build_input_certification>);

static_assert(sirius::op::evaluate_build_input_ports(port_info{
                                                       .data_port_count        = 1,
                                                       .single_port_is_default = true,
                                                       .repository_partitions  = 1,
                                                       .barrier = op::MemoryBarrierType::FULL,
                                                       .has_source_pipeline      = true,
                                                       .has_port_directive       = false,
                                                       .source_pipeline_finished = true})
                .is_ready_to_certify());
static_assert(sirius::op::certification_decline_counter(reason::PIPELINE_BARRIER) ==
              &op::dynamic_filter_stats_snapshot::accumulations_declined_pipeline_barrier);
static_assert(!sirius::op::describe_build_input_decline(reason::COMPRESSED_ARRIVAL).empty());

}  // namespace

TEST_CASE("build input port policy evaluates conditions in priority order",
          "[dynamic_filter][multi_partition][inventory]")
{
  using barrier = op::MemoryBarrierType;

  port_info const valid_finished{.data_port_count          = 1,
                                 .single_port_is_default   = true,
                                 .repository_partitions    = 1,
                                 .barrier                  = barrier::FULL,
                                 .has_source_pipeline      = true,
                                 .has_port_directive       = false,
                                 .source_pipeline_finished = true};

  SECTION("ready to certify when single-partition FULL default port has finished source")
  {
    auto const result = op::evaluate_build_input_ports(valid_finished);
    REQUIRE(result.is_ready_to_certify());
    REQUIRE_FALSE(result.is_pending());
    REQUIRE_FALSE(result.is_declined());
  }

  SECTION("pending only when otherwise certifiable FULL source is unfinished")
  {
    auto facts                     = valid_finished;
    facts.source_pipeline_finished = false;
    auto const result              = op::evaluate_build_input_ports(facts);
    REQUIRE(result.is_pending());
    REQUIRE_FALSE(result.is_ready_to_certify());
    REQUIRE_FALSE(result.is_declined());
  }

  SECTION("row 1: invalid data port count, non-default port, or non-unit repository partitions")
  {
    for (auto const bad_ports : std::array<std::size_t, 2>{0, 2}) {
      auto facts            = valid_finished;
      facts.data_port_count = bad_ports;
      REQUIRE(op::evaluate_build_input_ports(facts) == decision::declined(reason::INPUT_SHAPE));
    }
    {
      auto facts                   = valid_finished;
      facts.single_port_is_default = false;
      REQUIRE(op::evaluate_build_input_ports(facts) == decision::declined(reason::INPUT_SHAPE));
    }
    for (auto const bad_parts : std::array<std::size_t, 2>{0, 2}) {
      auto facts                  = valid_finished;
      facts.repository_partitions = bad_parts;
      REQUIRE(op::evaluate_build_input_ports(facts) == decision::declined(reason::INPUT_SHAPE));
    }
  }

  SECTION("row 2: PIPELINE barrier declines for PIPELINE_BARRIER")
  {
    auto facts                     = valid_finished;
    facts.barrier                  = barrier::PIPELINE;
    facts.source_pipeline_finished = false;
    REQUIRE(op::evaluate_build_input_ports(facts) == decision::declined(reason::PIPELINE_BARRIER));
  }

  SECTION("row 3: other non-FULL barrier or missing source pipeline declines for INPUT_SHAPE")
  {
    for (auto const other : std::array<std::optional<barrier>, 2>{std::nullopt, barrier::PARTIAL}) {
      auto facts    = valid_finished;
      facts.barrier = other;
      REQUIRE(op::evaluate_build_input_ports(facts) == decision::declined(reason::INPUT_SHAPE));
    }
    auto facts                = valid_finished;
    facts.has_source_pipeline = false;
    REQUIRE(op::evaluate_build_input_ports(facts) == decision::declined(reason::INPUT_SHAPE));
  }

  SECTION("row 4: port directive declines before waiting for unfinished source")
  {
    auto facts                     = valid_finished;
    facts.has_port_directive       = true;
    facts.source_pipeline_finished = false;
    REQUIRE(op::evaluate_build_input_ports(facts) == decision::declined(reason::PORT_DIRECTIVE));
  }

  SECTION("priority order resolves conflicting reasons deterministically")
  {
    // Shape (row 1) beats PIPELINE (row 2), missing source (row 3), and directive (row 4).
    {
      auto facts                     = valid_finished;
      facts.data_port_count          = 2;
      facts.barrier                  = barrier::PIPELINE;
      facts.has_source_pipeline      = false;
      facts.has_port_directive       = true;
      facts.source_pipeline_finished = false;
      REQUIRE(op::evaluate_build_input_ports(facts) == decision::declined(reason::INPUT_SHAPE));
    }
    // PIPELINE (row 2) beats missing source (row 3), directive (row 4), and unfinished (row 5).
    {
      auto facts                     = valid_finished;
      facts.barrier                  = barrier::PIPELINE;
      facts.has_source_pipeline      = false;
      facts.has_port_directive       = true;
      facts.source_pipeline_finished = false;
      REQUIRE(op::evaluate_build_input_ports(facts) ==
              decision::declined(reason::PIPELINE_BARRIER));
    }
    // PARTIAL / missing source (row 3) beats directive (row 4) and unfinished (row 5).
    {
      auto facts                     = valid_finished;
      facts.barrier                  = barrier::PARTIAL;
      facts.has_port_directive       = true;
      facts.source_pipeline_finished = false;
      REQUIRE(op::evaluate_build_input_ports(facts) == decision::declined(reason::INPUT_SHAPE));
    }
    {
      auto facts                     = valid_finished;
      facts.has_source_pipeline      = false;
      facts.has_port_directive       = true;
      facts.source_pipeline_finished = false;
      REQUIRE(op::evaluate_build_input_ports(facts) == decision::declined(reason::INPUT_SHAPE));
    }
  }
}

TEST_CASE("certification decline counters map, aggregate, and reset through dynamic_filter_stats",
          "[dynamic_filter][multi_partition][inventory]")
{
  op::dynamic_filter_stats stats;
  for (auto const r : op::all_build_input_decline_reasons) {
    op::dynamic_filter_stats_snapshot delta;
    op::record_certification_decline(delta, r);
    stats.add(delta);
  }
  auto const snap = stats.snapshot();
  REQUIRE(snap.accumulations_skipped_inventory == 2);
  REQUIRE(snap.accumulations_declined_pipeline_barrier == 1);
  REQUIRE(snap.accumulations_declined_port_directive == 1);
  REQUIRE(snap.accumulations_declined_unreadable_arrival == 1);
  REQUIRE(snap.accumulations_declined_compressed_arrival == 1);

  stats.reset();
  acc::require_zero_certification_counters(stats.snapshot());
}

#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_INFO
TEST_CASE("certification decline survives a host allocation failure in INFO logging",
          "[.][host_allocation_fault]")
{
  using sirius::test::scoped_host_allocation_fault;
  REQUIRE(scoped_host_allocation_fault::available());
  acc::fixture fixture;
  op::dynamic_filter_publication_session session{fixture.make_plan(256 * acc::mib), &fixture.stats};
  op::test_physical_operator op_node{
    op::SiriusPhysicalOperatorType::PROJECTION, duckdb::vector<sirius::logical_type>{}, 0};
  ledger arrivals;
  sirius::test::scoped_recording_log_sink logs{"info"};

  // With no ports, the first allocation is formatting the input-shape decline.
  scoped_host_allocation_fault fault{scoped_host_allocation_fault::every_allocation_scope, 1};
  auto const result =
    op::decide_build_input_accumulation(op_node, arrivals, session, "[test] op", "declined");
  (void)fault.stop();
  REQUIRE(fault.fired());
  REQUIRE(result == op::build_input_decision::DECLINED);
  acc::require_single_decline_counter(fixture.stats.snapshot(), reason::INPUT_SHAPE);
  session.cancel();
}
#endif

TEST_CASE("decide_build_input_accumulation rejects an already-certified ledger without abandoning",
          "[dynamic_filter][multi_partition][inventory]")
{
  acc::fixture fixture;
  fixture.session = std::make_unique<op::dynamic_filter_publication_session>(
    fixture.make_plan(256 * acc::mib), &fixture.stats);

  op::test_physical_operator op_node{
    op::SiriusPhysicalOperatorType::PROJECTION, duckdb::vector<sirius::logical_type>{}, 0};
  cucascade::shared_data_repository repo;
  auto source        = std::make_shared<util::controllable_pipeline>(true);
  auto port          = std::make_unique<op::sirius_physical_operator::port>();
  port->type         = op::MemoryBarrierType::FULL;
  port->repo         = &repo;
  port->src_pipeline = source;
  op_node.add_port("default", std::move(port));

  auto const batch = fixture.make_batch(0, 0, 16);
  ledger arrivals;
  arrivals.record(*batch);
  repo.add_data_batch(batch);

  REQUIRE(op::decide_build_input_accumulation(
            op_node, arrivals, *fixture.session, "[test] op", "declined") ==
          op::build_input_decision::ACCUMULATING);
  auto const after_first = fixture.stats.snapshot();
  REQUIRE(after_first.accumulations_started == 1);
  REQUIRE(after_first.accumulations_skipped_inventory == 0);

  // Calling decide_build_input_accumulation again on the already-certified ledger throws instead of
  // silently returning DECLINED or incrementing any decline counter.
  REQUIRE_THROWS_AS(op::decide_build_input_accumulation(
                      op_node, arrivals, *fixture.session, "[test] op", "declined"),
                    std::logic_error);
  REQUIRE(fixture.stats.snapshot().accumulations_skipped_inventory == 0);
  // Late-arrival enforcement on the certified ledger remains intact.
  REQUIRE_THROWS_AS(arrivals.record(*fixture.make_batch(0, 100, 4)), std::logic_error);
  fixture.session->cancel();
}
