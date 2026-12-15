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

#include "exchange/distributed_session.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <unistd.h>
#include <utils/sirius_test_env.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

using window = duckdb::SiriusContext::StandaloneQueryScope;

TEST_CASE("distributed queries are numbered on one connection and tied to their window",
          "[exchange][query_windows]")
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  auto owner =
    std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection());
  auto other =
    std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection());
  auto ctx = owner->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);

  // Planned before its window opens, as transparent execution does: the window adopts it.
  auto const first = ctx->next_distributed_query(*owner->context);
  sirius::query_id_t first_window{};
  {
    window w(*ctx, *owner->context, "distributed_first");
    first_window = w.query_id();
    CHECK(ctx->distributed_query_of(first_window) == first);
  }
  CHECK(ctx->distributed_query_of(first_window) == 0);

  // sirius_worker_info() names the distributed query that runs, on any connection: a gateway
  // asks on a second one.
  auto const running = [&] {
    auto result = other->Query("SELECT query FROM sirius_worker_info()");
    REQUIRE_FALSE(result->HasError());
    auto chunk = result->Fetch();
    REQUIRE(chunk);
    REQUIRE(chunk->size() == 1);
    return chunk->GetValue(0, 0);
  };
  CHECK(running().IsNull());

  // Planned while its window is open: tied to that window at once.
  {
    window w(*ctx, *owner->context, "distributed_second");
    auto const second = ctx->next_distributed_query(*owner->context);
    CHECK(second == first + 1);
    CHECK(ctx->distributed_query_of(w.query_id()) == second);
    CHECK(running().GetValue<uint64_t>() == second);
  }
  CHECK(running().IsNull());

  // Another connection's statements would number differently on each worker.
  CHECK_THROWS_AS(ctx->next_distributed_query(*other->context), sirius::invalid_input_exception);

  // Closing the connection hands the role on; numbering continues where it stopped.
  owner.reset();
  auto const third = ctx->next_distributed_query(*other->context);
  CHECK(third == first + 2);
  auto later =
    std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection());
  CHECK_THROWS_AS(ctx->next_distributed_query(*later->context), sirius::invalid_input_exception);
}

TEST_CASE("a gateway-assigned query number is used and must increase", "[exchange][query_windows]")
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  auto conn = sirius::test::g_integration_env->make_connection();
  auto ctx  = conn.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);

  auto const last = ctx->next_distributed_query(*conn.context);
  // Gaps are fine: statements that never plan a distributed query still use up a number.
  CHECK(ctx->next_distributed_query(*conn.context, last + 10) == last + 10);
  CHECK_THROWS_AS(ctx->next_distributed_query(*conn.context, last + 10),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(ctx->next_distributed_query(*conn.context, last + 5),
                  sirius::invalid_input_exception);
  // Without one, numbering continues after the assigned number.
  CHECK(ctx->next_distributed_query(*conn.context) == last + 11);
}

TEST_CASE("a distributed session keeps a plan description for the query of its number",
          "[exchange][query_windows]")
{
  sirius::exchange::distributed_session session;
  CHECK_FALSE(session.take_plan(5));
  session.keep_plan(5, "five");
  // A gateway runs one statement at a time: the one kept before is of a query that never came.
  // Before: it stayed for the life of the process.
  session.keep_plan(7, "seven");
  CHECK_FALSE(session.take_plan(5));
  CHECK(session.take_plan(7) == std::optional<std::string>{"seven"});
  // Taken once: a statement that runs again is numbered again, and described again. The query
  // that it was kept for is not planned without it.
  CHECK_THROWS_WITH(session.take_plan(7),
                    Catch::Matchers::ContainsSubstring("does not plan the query alone"));
  // A gateway's numbers only rise: a query of a higher number drops what was kept for a lower.
  session.keep_plan(8, "eight");
  CHECK_FALSE(session.take_plan(9));
  CHECK_THROWS_WITH(session.take_plan(8),
                    Catch::Matchers::ContainsSubstring("does not plan the query alone"));
}

TEST_CASE("a statement holds its connection's number once, from its start to its end",
          "[exchange][query_windows]")
{
  sirius::exchange::distributed_session session;
  std::vector<std::uint64_t> interrupted;
  auto const cancel = [&](std::uint64_t query) {
    interrupted.clear();
    return session.interrupt(query,
                             [&](std::uint64_t connection) { interrupted.push_back(connection); });
  };
  // Connection 3 starts a statement while its number is 7: nothing of query 7 is planned yet.
  session.begin_statement(3, 7);
  CHECK_FALSE(cancel(6));
  CHECK(cancel(7));
  CHECK(interrupted == std::vector<std::uint64_t>{3});
  // A SET leaves the number to the statement after it.
  session.end_statement(3, false);
  CHECK_FALSE(cancel(7));
  session.begin_statement(3, 7);
  CHECK(cancel(7));
  session.end_statement(3);
  // The connection's next statement starts before the gateway sets the next number.
  session.begin_statement(3, 7);
  CHECK_FALSE(cancel(7));
  CHECK(interrupted.empty());
  session.end_statement(3);
  session.begin_statement(3, 8);
  CHECK(cancel(8));
  session.end_statement(3);

  // A query numbered without the setting has its window.
  auto const query = session.next_query(3);
  session.tie(40, query);
  CHECK(cancel(query));
  CHECK(interrupted == std::vector<std::uint64_t>{3});
  session.forget_window(40);
  CHECK_FALSE(cancel(query));
}

TEST_CASE("a SET holds its number until it ends, and is marked until then",
          "[exchange][query_windows]")
{
  sirius::exchange::distributed_session session;
  auto const cancel = [&](std::uint64_t query) {
    return session.interrupt(query, [](std::uint64_t) {});
  };
  session.begin_statement(3, 7);
  session.mark_setting(3);
  // The SET may run a query: a cancel of the number still finds it.
  CHECK(cancel(7));
  CHECK(session.is_setting(3));
  session.end_statement(3, false);
  CHECK_FALSE(session.is_setting(3));
  // The statement after it holds the number, and is no SET.
  session.begin_statement(3, 7);
  CHECK(cancel(7));
  CHECK_FALSE(session.is_setting(3));
  session.end_statement(3);
}

TEST_CASE("a describe leaves its number to the read after it, unless it was cancelled",
          "[exchange][query_windows]")
{
  sirius::exchange::distributed_session session;
  // The statement of connection 3 holds the number, and no other connection's does.
  session.begin_statement(3, 9);
  CHECK(session.held(3) == std::optional<std::uint64_t>{9});
  CHECK_FALSE(session.held(4));
  // The describe leaves the number while its statement runs, so the statement's end spends
  // nothing: the read holds it.
  session.end_statement(3, false);
  CHECK_FALSE(session.held(3));
  session.end_statement(3);
  session.begin_statement(3, 9);
  CHECK(session.held(3) == std::optional<std::uint64_t>{9});
  // A describe that was cancelled spends it. Before: the SET after it held the number again, and
  // a cancel that came late interrupted that SET.
  session.end_statement(3, true);
  session.end_statement(3);
  session.begin_statement(3, 9);
  CHECK_FALSE(session.held(3));
  CHECK_FALSE(session.interrupt(9, [](std::uint64_t) {}));
  // Nor does a later statement hold a lower number.
  session.begin_statement(3, 8);
  CHECK_FALSE(session.held(3));
}

TEST_CASE("sirius_worker_describe and sirius_worker_use_plan refuse what they cannot use",
          "[exchange][query_windows]")
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  auto conn        = sirius::test::g_integration_env->make_connection();
  auto const error = [&](std::string const& sql) {
    auto result = conn.Query(sql);
    return result->HasError() ? result->GetError() : std::string{};
  };
  // No unit test connects a real exchange: this connection runs no distributed queries.
  CHECK(error("FROM sirius_worker_describe('SELECT 1')").find("runs no distributed queries") !=
        std::string::npos);
  CHECK(error("FROM sirius_worker_use_plan(3, 'abc'::BLOB)").find("cut short") !=
        std::string::npos);
  CHECK(error("FROM sirius_worker_use_plan(0, ''::BLOB)").find("needs a query number") !=
        std::string::npos);
}

TEST_CASE("sirius_worker_cancel interrupts the connection that runs the query, and no other",
          "[exchange][query_windows]")
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  auto runs    = sirius::test::g_integration_env->make_connection();
  auto control = sirius::test::g_integration_env->make_connection();
  auto ctx     = runs.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  auto const cancel = [&](uint64_t query) {
    auto result =
      control.Query("SELECT cancelled FROM sirius_worker_cancel(" + std::to_string(query) + ")");
    REQUIRE_FALSE(result->HasError());
    auto chunk = result->Fetch();
    REQUIRE(chunk);
    REQUIRE(chunk->size() == 1);
    return chunk->GetValue(0, 0).GetValue<bool>();
  };
  // Above every number that an earlier test of this process gave a statement.
  auto const first  = ctx->next_distributed_query(*runs.context) + 10;
  auto const second = first + 10;
  // A gateway numbers each statement on the connection that runs it.
  REQUIRE_FALSE(
    runs.Query("SET sirius_distributed_query_id = " + std::to_string(first))->HasError());
  // The setting alone runs nothing.
  CHECK_FALSE(cancel(first));
  CHECK_FALSE(runs.context->IsInterrupted());
  // The statement of that number runs and ends.
  REQUIRE_FALSE(runs.Query("SELECT 42")->HasError());
  {
    // The next statement on that connection starts before the gateway sets its number (worker
    // 0's describe of the next read). Before: a cancel that came late for the statement that
    // had ended interrupted this one.
    window next(*ctx, *runs.context, "next_statement");
    CHECK_FALSE(cancel(first));
    CHECK_FALSE(runs.context->IsInterrupted());
  }
  {
    // A cancel during the window of a distributed query reaches the connection that runs it.
    window w(*ctx, *runs.context, "distributed");
    REQUIRE(ctx->next_distributed_query(*runs.context, second) == second);
    CHECK_FALSE(cancel(first));
    CHECK_FALSE(runs.context->IsInterrupted());
    CHECK(cancel(second));
    CHECK(runs.context->IsInterrupted());
  }
  // The next statement on that connection starts clean, and the window has ended. The setting
  // is left as it was found: other tests number their own queries from 0.
  REQUIRE_FALSE(runs.Query("RESET sirius_distributed_query_id")->HasError());
  CHECK_FALSE(runs.context->IsInterrupted());
  CHECK_FALSE(cancel(second));
  CHECK_FALSE(runs.context->IsInterrupted());
  CHECK(control.Query("SELECT * FROM sirius_worker_cancel(0)")->HasError());
}

TEST_CASE("sirius_worker_info names this process, one boot id for its life, and whether it joined",
          "[exchange][query_windows]")
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  auto conn       = sirius::test::g_integration_env->make_connection();
  auto const info = [&] {
    auto result = conn.Query("SELECT pid, boot_id, joined FROM sirius_worker_info()");
    REQUIRE_FALSE(result->HasError());
    auto chunk = result->Fetch();
    REQUIRE(chunk);
    REQUIRE(chunk->size() == 1);
    return std::tuple{chunk->GetValue(0, 0).GetValue<int64_t>(),
                      chunk->GetValue(1, 0).ToString(),
                      chunk->GetValue(2, 0).GetValue<bool>()};
  };
  auto const [pid, boot_id, joined] = info();
  CHECK(pid == static_cast<int64_t>(getpid()));
  CHECK(boot_id.size() == 32);
  // No unit test connects a real exchange.
  CHECK_FALSE(joined);
  // So this process, like any that runs alone, cannot be told to exit.
  auto const refused = conn.Query("CALL sirius_worker_exit()");
  REQUIRE(refused->HasError());
  CHECK(refused->GetError().find("has not joined an exchange") != std::string::npos);
  // A prepared statement binds once and runs many times: every run returns the row.
  REQUIRE_FALSE(
    conn.Query("PREPARE worker_info AS SELECT pid FROM sirius_worker_info()")->HasError());
  for (int run = 0; run < 2; ++run) {
    auto result = conn.Query("EXECUTE worker_info");
    REQUIRE_FALSE(result->HasError());
    auto chunk = result->Fetch();
    REQUIRE(chunk);
    CHECK(chunk->size() == 1);
  }
  // A gateway reuses a process that never joined; one that has must restart to join again.
  // Its only worker connects to no peer, and still counts as joined once it is set up as a worker.
  REQUIRE_FALSE(conn.Query("SET SESSION sirius_exchange_peers = '127.0.0.1:27000'")->HasError());
  REQUIRE_FALSE(conn.Query("SET SESSION sirius_exchange_worker = 0")->HasError());
  auto const after = info();
  CHECK(std::get<1>(after) == boot_id);
  CHECK(std::get<2>(after));
}
