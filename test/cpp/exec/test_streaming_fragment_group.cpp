/*
 * Copyright 2025, Sirius Contributors.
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

#include "../operator/operator_test_utils.hpp"
#include "exec/query_group.hpp"
#include "exec/streaming_fragment.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"

#include <catch.hpp>
#include <data/data_batch_utils.hpp>
#include <utils/pipeline_conversion_test_utils.hpp>
#include <utils/sirius_test_env.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using namespace sirius::exec;
using namespace std::chrono_literals;

namespace {

using query_window = duckdb::SiriusContext::StandaloneQueryScope;

template <class Predicate>
bool await(Predicate p)
{
  auto end = std::chrono::steady_clock::now() + 10s;
  while (!p() && std::chrono::steady_clock::now() < end)
    std::this_thread::sleep_for(1ms);
  return p();
}

// A leaf fragment on a connection of its own, as the fragments of one query on a worker have.
// Its transaction lasts from build() to the fixture's end.
struct leaf {
  explicit leaf(const std::string& query, std::optional<group_membership> group = std::nullopt)
    : con(std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection()))
  {
    fragment_spec spec;
    spec.plan_source = sirius::test::sql_plan_source(query);
    spec.outputs     = {0};
    spec.group       = std::move(group);
    con->BeginTransaction();
    fragment = std::make_unique<streaming_fragment>(*con->context, std::move(spec));
    fragment->build();
  }
  ~leaf()
  {
    fragment.reset();
    try {
      con->Rollback();
    } catch (...) {  // NOLINT(bugprone-empty-catch)
    }
  }

  std::vector<std::int32_t> values()
  {
    std::vector<std::int32_t> values;
    while (auto batch = fragment->pull(0)) {
      auto view = sirius::get_cudf_table_view(**batch);
      auto col  = sirius::test::operator_utils::copy_column_to_host<std::int32_t>(view.column(0));
      values.insert(values.end(), col.begin(), col.end());
    }
    std::sort(values.begin(), values.end());
    return values;
  }

  std::unique_ptr<duckdb::Connection> con;
  std::unique_ptr<streaming_fragment> fragment;
};

struct group_fixture {
  group_fixture()
  {
    REQUIRE(sirius::test::g_integration_env != nullptr);
    if (!sirius::test::g_integration_env->is_active()) {
      sirius::test::g_integration_env->resume();
    }
    con = std::make_unique<duckdb::Connection>(sirius::test::g_integration_env->make_connection());
    runtime = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    REQUIRE(runtime != nullptr);
    // The tests below need a limit of one permit to show what waits.
    REQUIRE(runtime->get_config().max_concurrent_queries() == 1);
  }

  // A number no other test's group has.
  static std::uint64_t next_group()
  {
    static std::atomic<std::uint64_t> next{900000};
    return ++next;
  }

  std::unique_ptr<duckdb::Connection> con;
  duckdb::shared_ptr<duckdb::SiriusContext> runtime;
};

constexpr const char* kFirst  = "SELECT a FROM (VALUES (1), (2), (3)) t(a)";
constexpr const char* kSecond = "SELECT a FROM (VALUES (4), (5), (6)) t(a)";

}  // namespace

TEST_CASE_METHOD(group_fixture,
                 "start() begins a run that wait() reports",
                 "[integration][streaming_fragment][query_group]")
{
  leaf one(kFirst);
  REQUIRE_THROWS_WITH(one.fragment->wait(), ContainsSubstring("wait() requires start()"));
  one.fragment->start();
  REQUIRE(one.fragment->wait() == fragment_outcome::completed);
  // The outcome stays.
  REQUIRE(one.fragment->wait() == fragment_outcome::completed);
  REQUIRE_THROWS_WITH(one.fragment->start(), ContainsSubstring("already run"));
  REQUIRE(one.values() == std::vector<std::int32_t>{1, 2, 3});
  REQUIRE(runtime->admission_counts().active_queries == 0);
}

TEST_CASE_METHOD(group_fixture,
                 "the fragments of one query group run under one permit",
                 "[integration][streaming_fragment][query_group]")
{
  const group_membership group{next_group(), query_group_options{2, 0ms}};
  leaf one(kFirst, group);
  leaf two(kSecond, group);
  {
    // Another query holds the engine's one permit: the group queues for it once, not once per
    // member.
    query_window holder(*runtime, *con->context, "group_test_holder");
    one.fragment->start();
    two.fragment->start();
    REQUIRE(await([&] { return runtime->admission_counts().queued_queries == 1; }));
    std::this_thread::sleep_for(50ms);
    REQUIRE(runtime->admission_counts().queued_queries == 1);
    REQUIRE(runtime->query_groups().live_groups() == 1);
    holder.finish();
  }
  REQUIRE(one.fragment->wait() == fragment_outcome::completed);
  REQUIRE(two.fragment->wait() == fragment_outcome::completed);
  REQUIRE(one.values() == std::vector<std::int32_t>{1, 2, 3});
  REQUIRE(two.values() == std::vector<std::int32_t>{4, 5, 6});
  REQUIRE(runtime->query_groups().live_groups() == 0);
  REQUIRE(runtime->admission_counts().active_queries == 0);

  // The group has ended: a fragment that names it is refused, and has failed.
  leaf late(kFirst, group);
  REQUIRE_THROWS_WITH(late.fragment->start(), ContainsSubstring("has ended"));
  REQUIRE_THROWS_WITH(late.fragment->wait(), ContainsSubstring("has ended"));
}

TEST_CASE_METHOD(group_fixture,
                 "a group keeps its permit between two members that do not overlap",
                 "[integration][streaming_fragment][query_group]")
{
  const group_membership group{next_group(), query_group_options{2, 0ms}};
  leaf one(kFirst, group);
  one.fragment->start();
  REQUIRE(one.fragment->wait() == fragment_outcome::completed);
  // The second member is still to come, so the group holds its permit.
  REQUIRE(runtime->admission_counts().active_queries == 1);
  leaf two(kSecond, group);
  two.fragment->start();
  REQUIRE(two.fragment->wait() == fragment_outcome::completed);
  REQUIRE(runtime->admission_counts().active_queries == 0);
  REQUIRE(runtime->query_groups().live_groups() == 0);
}

TEST_CASE_METHOD(group_fixture,
                 "a cancel stops every fragment of a group with one cause",
                 "[integration][streaming_fragment][query_group]")
{
  const group_membership group{next_group(), query_group_options{3, 0ms}};
  leaf one(kFirst, group);
  leaf two(kSecond, group);
  {
    query_window holder(*runtime, *con->context, "group_test_holder");
    one.fragment->start();
    two.fragment->start();
    REQUIRE(await([&] { return runtime->admission_counts().queued_queries == 1; }));
    one.fragment->cancel("the host gave up");
    REQUIRE_THROWS_WITH(one.fragment->wait(), ContainsSubstring("cancelled: the host gave up"));
    REQUIRE_THROWS_WITH(two.fragment->wait(), ContainsSubstring("cancelled: the host gave up"));
    REQUIRE(runtime->admission_counts().queued_queries == 0);
    REQUIRE(runtime->query_groups().live_groups() == 0);
    holder.finish();
  }
  REQUIRE_THROWS_WITH(one.fragment->pull(0), ContainsSubstring("cancelled: the host gave up"));
  // The engine admits the next query.
  leaf next(kFirst);
  next.fragment->run();
  REQUIRE(next.values() == std::vector<std::int32_t>{1, 2, 3});
}

TEST_CASE_METHOD(group_fixture,
                 "a normal end of the query cancels a fragment without a failure",
                 "[integration][streaming_fragment][query_group]")
{
  const group_membership group{next_group(), query_group_options{2, 0ms}};
  leaf one(kFirst, group);
  {
    query_window holder(*runtime, *con->context, "group_test_holder");
    one.fragment->start();
    REQUIRE(await([&] { return runtime->admission_counts().queued_queries == 1; }));
    runtime->query_groups().cancel(
      group.id, std::make_exception_ptr(sirius::invalid_input_exception("QUERY_FINISHED")), true);
    REQUIRE(one.fragment->wait() == fragment_outcome::cancelled);
    holder.finish();
  }
  REQUIRE(runtime->query_groups().live_groups() == 0);
  REQUIRE(runtime->admission_counts().active_queries == 0);
}

TEST_CASE_METHOD(group_fixture,
                 "the deadline of a group ends a fragment that waits",
                 "[integration][streaming_fragment][query_group]")
{
  const group_membership group{next_group(), query_group_options{2, 100ms}};
  leaf one(kFirst, group);
  {
    query_window holder(*runtime, *con->context, "group_test_holder");
    one.fragment->start();
    REQUIRE_THROWS_WITH(one.fragment->wait(), ContainsSubstring("reached its deadline of 100 ms"));
    holder.finish();
  }
  REQUIRE(runtime->query_groups().live_groups() == 0);
  REQUIRE(runtime->admission_counts().active_queries == 0);
}

TEST_CASE_METHOD(group_fixture,
                 "cancel() stops a fragment that is admitted alone",
                 "[integration][streaming_fragment][query_group]")
{
  leaf one(kFirst);
  {
    query_window holder(*runtime, *con->context, "group_test_holder");
    one.fragment->start();
    REQUIRE(await([&] { return runtime->admission_counts().queued_queries == 1; }));
    one.fragment->cancel("no longer needed");
    REQUIRE_THROWS_WITH(one.fragment->wait(), ContainsSubstring("cancelled: no longer needed"));
    REQUIRE(runtime->admission_counts().queued_queries == 0);
    holder.finish();
  }
  REQUIRE_THROWS_WITH(one.fragment->run(), ContainsSubstring("a previous run() failed"));
}
