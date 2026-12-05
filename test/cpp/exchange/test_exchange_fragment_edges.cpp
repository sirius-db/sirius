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
#include "exchange/fragment_edges.hpp"
#include "exchange/loopback_fabric.hpp"
#include "exec/streaming_fragment.hpp"
#include "helper/type_conversions.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/main/query_result.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/pipeline_conversion_test_utils.hpp>
#include <utils/sirius_test_env.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using Catch::Matchers::ContainsSubstring;

namespace {

using namespace sirius::exec;
using sirius::exchange::exchange_service;
using sirius::exchange::make_stream_id;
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

std::vector<std::string> sorted_rows(duckdb::QueryResult& result)
{
  std::vector<std::string> rows;
  for (auto& chunk : result.Collection().Chunks()) {
    for (duckdb::idx_t row = 0; row < chunk.size(); ++row) {
      std::string line;
      for (duckdb::idx_t column = 0; column < chunk.ColumnCount(); ++column) {
        line += chunk.GetValue(column, row).ToString() + "|";
      }
      rows.push_back(std::move(line));
    }
  }
  std::sort(rows.begin(), rows.end());
  return rows;
}

/// A connection to one engine, the shared one unless given another, and `lineitem`: about 150,000
/// rows of (l_orderkey BIGINT, l_linenumber BIGINT, l_extendedprice DECIMAL(15,2)) read from
/// Parquet.
struct fixture {
  std::unique_ptr<duckdb::Connection> con;
  std::string lineitem;

  fixture() : fixture(shared_engine()) {}

  explicit fixture(duckdb::DuckDB& engine) : con(std::make_unique<duckdb::Connection>(engine))
  {
    auto const parquet = std::filesystem::path(SIRIUS_PROJECT_ROOT) /
                         "test/cpp/integration/data/parquet/lineitem.parquet";
    REQUIRE(std::filesystem::exists(parquet));
    lineitem = "(SELECT l_orderkey, l_linenumber, l_extendedprice FROM read_parquet('" +
               parquet.string() + "') WHERE l_orderkey % 4 = 0)";
  }

  [[nodiscard]] static duckdb::DuckDB& shared_engine()
  {
    REQUIRE(sirius::test::g_integration_env != nullptr);
    if (!sirius::test::g_integration_env->is_active()) {
      sirius::test::g_integration_env->resume();
    }
    return sirius::test::g_integration_env->database();
  }

  [[nodiscard]] duckdb::SiriusContext& engine() const
  {
    return *con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  }

  [[nodiscard]] cucascade::memory::memory_space& gpu() const
  {
    return *engine().get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
  }

  /// What @p sql returns in one process, for the fragments' answer to equal.
  [[nodiscard]] std::vector<std::string> answer(std::string const& sql) const
  {
    auto result = con->Query(sql);
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->RowCount() > 0);
    return sorted_rows(*result);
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

  /// A fragment on worker @p worker that sends @p sql's rows through exchange @p exchange_id.
  [[nodiscard]] std::unique_ptr<streaming_fragment> sender(std::string const& sql,
                                                           workers& c,
                                                           worker_t worker,
                                                           std::uint64_t query,
                                                           std::uint32_t exchange_id,
                                                           exchange_spec routing) const
  {
    fragment_spec spec;
    spec.plan_source     = sirius::test::sql_plan_source(sql);
    spec.exchange_output = exchange_output{exchange_id, std::move(routing)};
    spec.edges           = exchange_edges{c.all[worker].service, query};
    return std::make_unique<streaming_fragment>(*con->context, std::move(spec));
  }

  /// A result fragment on worker @p worker that returns every row of exchange @p exchange_id.
  [[nodiscard]] std::unique_ptr<streaming_fragment> receiver(workers& c,
                                                             worker_t worker,
                                                             std::uint64_t query,
                                                             std::uint32_t exchange_id,
                                                             std::size_t sender_count) const
  {
    fragment_spec spec;
    spec.plan_source = sirius::test::sql_plan_source("SELECT * FROM sirius_stream_source(0)");
    spec.inputs[0]   = lineitem_input(exchange_id, sender_count);
    spec.edges       = exchange_edges{c.all[worker].service, query};
    return std::make_unique<streaming_fragment>(*con->context, std::move(spec));
  }

  /// Runs @p body in a transaction, as build() and run() need, and rolls it back.
  template <typename Body>
  void in_transaction(Body&& body)
  {
    con->BeginTransaction();
    try {
      body();
    } catch (...) {
      con->Rollback();
      throw;
    }
    con->Rollback();
  }
};

/// Starts @p fragment, which reads from the exchange, on another thread. Should it still wait for
/// its senders after a minute, aborts @p query on @p worker, so a lost row or end fails the test
/// instead of hanging it.
std::future<void> start_receiver(streaming_fragment& fragment,
                                 workers& c,
                                 worker_t worker,
                                 std::uint64_t query)
{
  return std::async(std::launch::async, [&fragment, &c, worker, query] {
    auto run = std::async(std::launch::async, [&] { fragment.run(); });
    if (run.wait_for(std::chrono::minutes{1}) != std::future_status::ready) {
      c.all[worker].service->abort(query, "the test's fragment waited a minute for its senders");
    }
    run.get();
  });
}

void run_receiver(streaming_fragment& fragment, workers& c, worker_t worker, std::uint64_t query)
{
  start_receiver(fragment, c, worker, query).get();
}

exchange_spec gather_to(worker_t target)
{
  exchange_spec spec;
  spec.routing = exchange_spec::mode::gather;
  spec.target  = target;
  return spec;
}

exchange_spec hash_to(std::vector<int> keys, std::vector<worker_t> targets)
{
  exchange_spec spec;
  spec.key_columns = std::move(keys);
  spec.targets     = std::move(targets);
  return spec;
}

}  // namespace

TEST_CASE_METHOD(
  fixture,
  "a fragment's exchange output reaches the fragment that reads it on another worker",
  "[exchange][fragment_edges]")
{
  auto const expected = answer("SELECT * FROM " + lineitem);
  workers c(2, gpu());
  in_transaction([&] {
    // Built first: its source is attached before the sender's first batch.
    auto to   = receiver(c, 1, /*query=*/7, /*exchange_id=*/3, /*sender_count=*/1);
    auto from = sender("SELECT * FROM " + lineitem, c, 0, 7, 3, hash_to({0}, {1}));
    to->build();
    from->build();
    from->run();
    CHECK_THROWS_AS(from->take_result(), sirius::invalid_input_exception);
    run_receiver(*to, c, 1, 7);
    auto result = to->take_result();
    REQUIRE_FALSE(result->HasError());
    CHECK(sorted_rows(*result) == expected);
  });
}

TEST_CASE("a fragment that waits for its exchange input runs while its sender is built and run",
          "[exchange][fragment_edges]")
{
  // The shared engine admits one query at a time. The receiver holds its permit while it waits,
  // so its sender needs a second one.
  sirius::test::scratch_dir scratch("fragment_edges_receiver_first");
  auto const engine = sirius::test::open_sirius_db(
    nullptr,
    sirius::test::write_config_admitting(
      sirius::test::integration_config_path(), 2, scratch.path() / "two_queries.yaml"));
  fixture receiving(*engine);
  fixture sending(*engine);
  auto const expected = sending.answer("SELECT * FROM " + sending.lineitem);
  workers c(2, sending.gpu());
  receiving.in_transaction([&] {
    auto to = receiving.receiver(c, 1, /*query=*/7, /*exchange_id=*/3, /*sender_count=*/1);
    to->build();
    auto received          = start_receiver(*to, c, 1, 7);
    auto const admitted_by = std::chrono::steady_clock::now() + std::chrono::seconds{30};
    while (receiving.engine().admission_counts().active_queries == 0 &&
           std::chrono::steady_clock::now() < admitted_by) {
      std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    REQUIRE(receiving.engine().admission_counts().active_queries == 1);

    sending.in_transaction([&] {
      auto from =
        sending.sender("SELECT * FROM " + sending.lineitem, c, 0, 7, 3, hash_to({0}, {1}));
      from->build();
      from->run();
    });
    received.get();
    auto result = to->take_result();
    REQUIRE_FALSE(result->HasError());
    CHECK(sorted_rows(*result) == expected);
  });
}

TEST_CASE_METHOD(fixture,
                 "fragments of one query run one after another on a worker without ending it",
                 "[exchange][fragment_edges]")
{
  auto const expected = answer("SELECT * FROM " + lineitem);
  workers c(3, gpu());
  in_transaction([&] {
    // Worker 1 sends to itself between the other two, and its receiver is built last: were its
    // sender's end to forget the query, worker 1 would drop what worker 0 sent and what worker 2
    // sends.
    for (worker_t const r : {worker_t{0}, worker_t{1}, worker_t{2}}) {
      auto from =
        sender("SELECT * FROM " + lineitem + " WHERE l_orderkey % 3 = " + std::to_string(r),
               c,
               r,
               /*query=*/9,
               /*exchange_id=*/1,
               gather_to(1));
      from->build();
      from->run();
    }
    auto to = receiver(c, 1, 9, 1, /*sender_count=*/3);
    to->build();
    run_receiver(*to, c, 1, 9);
    auto result = to->take_result();
    REQUIRE_FALSE(result->HasError());
    CHECK(sorted_rows(*result) == expected);
  });
}

TEST_CASE_METHOD(fixture,
                 "a hash exchange output on a DECIMAL key sends each key to one of its targets",
                 "[exchange][fragment_edges]")
{
  auto const expected = answer("SELECT * FROM " + lineitem);
  workers c(3, gpu());
  in_transaction([&] {
    auto first  = receiver(c, 1, /*query=*/4, /*exchange_id=*/2, 1);
    auto second = receiver(c, 2, 4, 2, 1);
    first->build();
    second->build();
    auto from = sender("SELECT * FROM " + lineitem, c, 0, 4, 2, hash_to({2}, {1, 2}));
    from->build();
    from->run();

    std::vector<std::string> rows;
    std::vector<std::set<std::string>> keys;
    for (worker_t const r : {worker_t{1}, worker_t{2}}) {
      auto* to = r == 1 ? first.get() : second.get();
      run_receiver(*to, c, r, 4);
      auto result = to->take_result();
      REQUIRE_FALSE(result->HasError());
      CHECK(result->RowCount() > 0);
      auto& seen = keys.emplace_back();
      for (auto& chunk : result->Collection().Chunks()) {
        for (duckdb::idx_t row = 0; row < chunk.size(); ++row) {
          seen.insert(chunk.GetValue(2, row).ToString());
        }
      }
      auto const part = sorted_rows(*result);
      rows.insert(rows.end(), part.begin(), part.end());
    }
    std::sort(rows.begin(), rows.end());
    CHECK(rows == expected);
    CHECK(std::ranges::none_of(keys[0], [&](auto const& key) { return keys[1].contains(key); }));
  });
}

TEST_CASE_METHOD(fixture,
                 "a fragment joins two inputs that both arrive through the exchange",
                 "[exchange][fragment_edges]")
{
  auto const left     = "SELECT * FROM " + lineitem + " WHERE l_linenumber = 1";
  auto const right    = "SELECT * FROM " + lineitem + " WHERE l_linenumber = 2";
  auto const expected = answer("SELECT a.*, b.l_linenumber, b.l_extendedprice FROM (" + left +
                               ") a JOIN (" + right + ") b ON a.l_orderkey = b.l_orderkey");
  workers c(2, gpu());
  in_transaction([&] {
    auto build_side = sender(left, c, 0, /*query=*/5, /*exchange_id=*/1, hash_to({0}, {1}));
    auto probe_side = sender(right, c, 0, 5, /*exchange_id=*/2, hash_to({0}, {1}));
    for (auto* from : {build_side.get(), probe_side.get()}) {
      from->build();
      from->run();
    }
    fragment_spec spec;
    // Every column of both inputs: a stream read takes no projection.
    spec.plan_source = sirius::test::sql_plan_source(
      "SELECT a.*, b.l_linenumber, b.l_extendedprice FROM sirius_stream_source(0) a "
      "JOIN sirius_stream_source(1) b ON a.l_orderkey = b.l_orderkey");
    spec.inputs[0] = lineitem_input(1, 1);
    spec.inputs[1] = lineitem_input(2, 1);
    spec.edges     = exchange_edges{c.all[1].service, 5};
    streaming_fragment join(*con->context, std::move(spec));
    join.build();
    run_receiver(join, c, 1, 5);
    auto result = join.take_result();
    REQUIRE_FALSE(result->HasError());
    CHECK(sorted_rows(*result) == expected);
  });
}

TEST_CASE_METHOD(fixture,
                 "a fragment that fails aborts its query, and the fragment waiting for it fails",
                 "[exchange][fragment_edges]")
{
  workers c(2, gpu());
  in_transaction([&] {
    auto to   = receiver(c, 1, /*query=*/6, /*exchange_id=*/1, 1);
    auto from = sender("SELECT * FROM " + lineitem, c, 0, 6, 1, gather_to(1));
    to->build();
    from->build();
    // The sender's first task finds the connection interrupted.
    con->Interrupt();
    CHECK_THROWS(from->run());
    con->context->ClearInterrupt();

    // Without the abort this would wait for a sender that never ends the stream.
    auto const started = std::chrono::steady_clock::now();
    CHECK_THROWS_WITH(run_receiver(*to, c, 1, 6), ContainsSubstring("query 6 failed on worker 0"));
    CHECK(std::chrono::steady_clock::now() - started < std::chrono::seconds{30});

    // A fragment of the query built after the abort fails the same way.
    auto late = receiver(c, 1, 6, /*exchange_id=*/2, 1);
    late->build();
    CHECK_THROWS_WITH(run_receiver(*late, c, 1, 6),
                      ContainsSubstring("query 6 failed on worker 0"));
  });
}

TEST_CASE_METHOD(fixture,
                 "ending an exchange query drops what arrives for it afterwards",
                 "[exchange][fragment_edges]")
{
  auto const expected = answer("SELECT * FROM " + lineitem + " WHERE l_linenumber = 7");
  auto const scan     = "SELECT * FROM " + lineitem + " WHERE l_linenumber = 7";
  workers c(2, gpu());
  in_transaction([&] {
    auto run_pair = [&](std::uint64_t query) {
      auto to   = receiver(c, 1, query, /*exchange_id=*/1, 1);
      auto from = sender(scan, c, 0, query, 1, gather_to(1));
      to->build();
      from->build();
      from->run();
      run_receiver(*to, c, 1, query);
      auto result = to->take_result();
      REQUIRE_FALSE(result->HasError());
      CHECK(sorted_rows(*result) == expected);
    };
    run_pair(11);
    sirius::exchange::end_query(*c.all[0].service, 11);
    sirius::exchange::end_query(*c.all[1].service, 11);
    CHECK(c.all[0].service->wait_sent(11, std::chrono::milliseconds{0}));

    // Worker 0 still sends for the ended query, on an exchange nothing on worker 1 has read.
    auto late = sender(scan, c, 0, 11, /*exchange_id=*/2, gather_to(1));
    late->build();
    late->run();
    // One sender's batches land in order: once the next query's rows are in, the late ones were.
    run_pair(12);

    auto fresh = sirius::op::sirius_physical_exchange_source::with_sender_count(
      lineitem_input(2, 1).types, 0, c.all[1].service, make_stream_id(11, 2), 1, false);
    CHECK(fresh->get_next_task_hint().value().hint != sirius::op::TaskCreationHint::READY);
    CHECK_FALSE(fresh->all_ports_empty());

    // A fragment that would read the ended query's exchange is refused: it could only see what
    // arrives after it attached.
    CHECK_THROWS_MATCHES(
      receiver(c, 1, 11, /*exchange_id=*/2, 1),
      sirius::invalid_input_exception,
      Catch::Matchers::MessageMatches(ContainsSubstring("has ended on this worker")));
  });
}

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
