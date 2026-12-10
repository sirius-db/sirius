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

// Streaming fragments whose edges go through the exchange: fragments of one query on the workers of
// one process, each worker with its own exchange service over a loopback fabric, all in one engine.

#include "exchange/exchange_service.hpp"
#include "exchange/loopback_fabric.hpp"
#include "exec/streaming_fragment.hpp"
#include "helper/type_conversions.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/pipeline_conversion_test_utils.hpp>
#include <utils/sirius_test_env.hpp>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using Catch::Matchers::ContainsSubstring;

namespace {

using namespace sirius::exec;
using sirius::exchange::exchange_service;
using sirius::op::exchange_spec;
using sirius::test::exchange_utils::frame_ring;
using sirius::test::exchange_utils::loopback_hub;
using sirius::test::exchange_utils::worker_t;

constexpr std::size_t KiB = std::size_t{1} << 10;

/// Workers in one process, each with an exchange service over the loopback fabric. Declare it
/// before the fragments that hold its services, so it outlives them.
struct workers {
  struct one {
    std::unique_ptr<frame_ring> send;
    std::unique_ptr<frame_ring> recv;
    std::unique_ptr<sirius::exchange::fabric> fab;
    std::shared_ptr<exchange_service> service;
  };
  loopback_hub hub;
  std::vector<one> all;

  workers(worker_t world, cucascade::memory::memory_space& gpu) : hub(world), all(world)
  {
    for (worker_t r = 0; r < world; ++r) {
      auto& o   = all[r];
      o.send    = std::make_unique<frame_ring>(4, 64 * KiB);
      o.recv    = std::make_unique<frame_ring>(8, 64 * KiB);
      o.fab     = hub.attach(r, *o.send, *o.recv);
      o.service = std::make_shared<exchange_service>(*o.fab, *o.send, *o.recv, gpu, nullptr);
    }
  }
  ~workers()
  {
    for (auto& o : all) {
      o.service.reset();
    }
  }
};

/// One engine, and `lineitem`: about 150,000 rows of (l_orderkey BIGINT, l_linenumber BIGINT,
/// l_extendedprice DECIMAL(15,2)) read from Parquet.
struct fixture {
  std::unique_ptr<duckdb::Connection> con;
  std::string lineitem;

  fixture()
  {
    REQUIRE(sirius::test::g_integration_env != nullptr);
    if (!sirius::test::g_integration_env->is_active()) {
      sirius::test::g_integration_env->resume();
    }
    con = std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection());
    auto const parquet = std::filesystem::path(SIRIUS_PROJECT_ROOT) /
                         "test/cpp/integration/data/parquet/lineitem.parquet";
    REQUIRE(std::filesystem::exists(parquet));
    lineitem = "(SELECT l_orderkey, l_linenumber, l_extendedprice FROM read_parquet('" +
               parquet.string() + "') WHERE l_orderkey % 4 = 0)";
  }

  [[nodiscard]] cucascade::memory::memory_space& gpu() const
  {
    auto ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    return *ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
  }

  /// The three lineitem columns as an input read from exchange @p exchange_id.
  [[nodiscard]] static stream_input_spec lineitem_input(std::uint32_t exchange_id,
                                                        std::size_t sender_count)
  {
    stream_input_spec input;
    input.names = {"l_orderkey", "l_linenumber", "l_extendedprice"};
    input.types = sirius::from_duckdb_vec(
      duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::BIGINT,
                                          duckdb::LogicalType::BIGINT,
                                          duckdb::LogicalType::DECIMAL(15, 2)});
    input.exchange = exchange_input{exchange_id, sender_count};
    return input;
  }
};

exchange_spec gather_to(worker_t target)
{
  exchange_spec spec;
  spec.routing = exchange_spec::mode::gather;
  spec.target  = target;
  return spec;
}

}  // namespace

TEST_CASE_METHOD(fixture,
                 "a fragment spec with malformed exchange edges is rejected",
                 "[exchange][fragment_edges]")
{
  workers c(1, gpu());
  auto const source  = sirius::test::sql_plan_source("SELECT * FROM " + lineitem);
  auto const refused = [&](auto change, std::string const& why) {
    fragment_spec spec;
    spec.plan_source = source;
    spec.edges       = exchange_edges{c.all[0].service, 1};
    change(spec);
    CHECK_THROWS_MATCHES(streaming_fragment(*con->context, std::move(spec)),
                         sirius::invalid_input_exception,
                         Catch::Matchers::MessageMatches(ContainsSubstring(why)));
  };
  refused(
    [](auto& spec) {
      spec.exchange_output = exchange_output{1, gather_to(0)};
      spec.edges.reset();
    },
    "needs the fragment's exchange edges");
  refused(
    [](auto& spec) {
      spec.inputs[0] = fixture::lineitem_input(1, 1);
      spec.edges.reset();
    },
    "needs the fragment's exchange edges");
  refused(
    [](auto& spec) {
      spec.exchange_output = exchange_output{1, gather_to(0)};
      spec.outputs         = {0};
    },
    "excludes output streams");
  refused(
    [](auto& spec) {
      spec.exchange_output = exchange_output{1, gather_to(0)};
      spec.partitioning    = sirius::op::partition_spec{};
    },
    "takes no partition spec");
  refused([](auto& spec) { spec.edges->service.reset(); }, "need an exchange service");
  refused([](auto& spec) { spec.edges->query = 0; }, "is not between 1 and");
  refused([](auto& spec) { spec.edges->query = std::uint64_t{1} << 44; }, "is not between 1 and");
}
