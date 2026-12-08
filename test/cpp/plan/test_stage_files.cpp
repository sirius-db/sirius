// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0

// Runs the stages of one query that a host planned, one worker per process and GPU over NIXL.
// The stages are stage files (stage_files.hpp), which stages_from_description.py writes from a
// plan stated by hand and test/cpp/starrocks/stages_from_fragments.py from the fragments of a
// StarRocks frontend. Each process builds the plans of its own stages with the plan API, lowers
// them to one fragment (lower_worker_plans) and runs it. The process that has the query's output
// writes the rows to result.tsv in the stage folder.
//
//   SIRIUS_STAGE_DIR=<folder with query.json> TEST='[recorded_stages_nixl]' <launcher> 4
//
// [stage_check] builds and lowers the stages of every worker of such a folder in one process,
// without an exchange, the data or a run:
//
//   SIRIUS_STAGE_DIR=<folder with query.json> sirius_unittest '[stage_check]'

#include "exchange/exchange_service.hpp"
#include "exchange/fragment_edges.hpp"
#include "exchange/transport.hpp"
#include "exec/streaming_fragment.hpp"
#include "log/sink.hpp"
#include "plan/lower_instance_plan.hpp"
#include "sirius_context.hpp"
#include "stage_files.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/main/query_result.hpp>
#include <sirius/plan/plan.hpp>
#include <utils/sirius_test_env.hpp>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using sirius::exchange::worker_t;
using sirius::exec::streaming_fragment;

namespace {

using namespace sirius::test::stage_files;  // NOLINT

duckdb::Connection engine_connection()
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  return sirius::test::g_integration_env->make_connection();
}

/// Counts the workers that ended a stream no fragment uses: how the processes tell each other
/// that their fragment has returned, before any of them leaves the exchange.
struct finished_workers final : sirius::exchange::inbound {
  std::mutex mutex;
  std::condition_variable changed;
  std::set<worker_t> ended;
  std::exception_ptr error;

  void on_batch(worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) override {}
  void on_end(worker_t from) override
  {
    std::lock_guard lock{mutex};
    ended.insert(from);
    changed.notify_all();
  }
  void on_error(std::exception_ptr failure) override
  {
    std::lock_guard lock{mutex};
    error = failure;
    changed.notify_all();
  }
};

std::string cell(const duckdb::Value& value)
{
  if (value.IsNull()) { return "NULL"; }
  if (value.type().id() == duckdb::LogicalTypeId::DOUBLE) {
    char buffer[40];
    std::snprintf(buffer, sizeof buffer, "%.17g", value.GetValue<double>());
    return buffer;
  }
  return value.ToString();
}

}  // namespace

TEST_CASE("one worker per process runs the recorded stages of a query over NIXL",
          "[.][recorded_stages_nixl]")
{
  auto const* worker_text = std::getenv("SIRIUS_EXCHANGE_WORKER");
  auto const* peers_text  = std::getenv("SIRIUS_EXCHANGE_PEERS");
  auto const* dir_text    = std::getenv("SIRIUS_STAGE_DIR");
  REQUIRE(worker_text != nullptr);
  REQUIRE(peers_text != nullptr);
  REQUIRE(dir_text != nullptr);
  auto const worker = static_cast<worker_t>(std::stoul(worker_text));
  std::filesystem::path const dir{dir_text};
  std::vector<std::string> peers;
  std::stringstream peer_list{peers_text};
  for (std::string peer; std::getline(peer_list, peer, ',');) {
    peers.push_back(peer);
  }

  // The query: its number, where each worker of each stage runs, and this worker's stage files.
  document query_file(dir / "query.json");
  auto* query_json = query_file.root();
  auto const query = number(query_json, "query");
  sirius::plan::instance_bindings bindings;
  auto const sets = worker_sets_of(query_json, bindings);
  // In the order of the stage list, which has senders before receivers: lower_worker_plans()
  // needs that order where the stages are chains that do not feed one another on this worker.
  std::vector<sirius::Plan> plans;
  bool has_output = false;
  for (auto* stage : list(query_json, "stages")) {
    if (number(stage, "cn") != worker) { continue; }
    plans.push_back(stage_plan(dir / text(stage, "file"), sets));
    has_output = has_output || plans.back().root().kind() == sirius::PlanNodeKind::output;
  }
  REQUIRE_FALSE(plans.empty());
  std::vector<const sirius_plan*> mine;
  for (auto const& plan : plans) {
    mine.push_back(plan.c_plan());
  }

  auto con        = engine_connection();
  auto sirius_ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  // The engine's own exchange, as a distributed worker gets it: a batch that finds no room on the
  // GPU lands in host memory, or asks the downgrade executor for room. An exchange made here
  // without a host space can only land on the GPU, and two workers whose tasks hold the whole GPU
  // while they send then wait on each other. Blocks until every worker is reached.
  auto params            = sirius_ctx->get_config().get_operator_params();
  params.exchange_peers  = peers;
  params.exchange_worker = worker;
  auto service           = sirius_ctx->get_exchange_service(params);

  auto const finished_stream = sirius::exchange::make_stream_id(query, 1000);
  auto finished              = std::make_shared<finished_workers>();
  service->attach(finished_stream, finished);

  bindings.service = service;
  bindings.query   = query;
  auto const limit = std::chrono::minutes{
    std::getenv("SIRIUS_STAGE_MINUTES") ? std::stoul(std::getenv("SIRIUS_STAGE_MINUTES")) : 60};
  con.BeginTransaction();
  {
    streaming_fragment fragment(*con.context,
                                sirius::plan::lower_worker_plans(mine, bindings).spec);
    fragment.build();
    auto const started = std::chrono::steady_clock::now();
    auto run           = std::async(std::launch::async, [&] { fragment.run(); });
    if (run.wait_for(limit) != std::future_status::ready) {
      service->abort(query, "the fragment did not return in time");
    }
    run.get();
    // The fragment is all of the query on this worker, and this is its host.
    sirius::exchange::end_query(*service, query);
    auto const seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::printf("worker %u: %zu stage(s) ran in %.1f s\n", worker, plans.size(), seconds);
    if (has_output) {
      auto result = fragment.take_result();
      INFO(result->GetError());
      REQUIRE_FALSE(result->HasError());
      std::ofstream out(dir / "result.tsv");
      for (auto& chunk : result->Collection().Chunks()) {
        for (duckdb::idx_t row = 0; row < chunk.size(); ++row) {
          for (duckdb::idx_t column = 0; column < chunk.ColumnCount(); ++column) {
            out << (column ? "\t" : "") << cell(chunk.GetValue(column, row));
          }
          out << '\n';
        }
      }
      out << "# seconds=" << seconds << '\n';
    }
  }
  con.Rollback();

  // No worker leaves the exchange while another still runs.
  for (worker_t to = 0; to < peers.size(); ++to) {
    if (to != worker) { service->close(finished_stream, to); }
  }
  {
    std::unique_lock lock{finished->mutex};
    REQUIRE(finished->changed.wait_for(lock, limit, [&] {
      return finished->error != nullptr || finished->ended.size() == peers.size() - 1;
    }));
    REQUIRE_FALSE(finished->error);
  }
  service->detach(finished_stream);
  // The process leaves with quick_exit, which stops nothing. Stopping the exchange here joins its
  // thread, so the ends closed above have left before this worker does; otherwise a peer can
  // wait for an end that was still queued.
  sirius_ctx->shutdown_exchange();
  // Logs what this worker sent and received for the query, where its fragment has not. The
  // process leaves before the log's next timed flush.
  service->forget(query);
  (void)sirius::log::get_sink()->flush();
}

TEST_CASE("the stage files of a folder build and lower without a run", "[.][stage_check]")
{
  auto const* dir_text = std::getenv("SIRIUS_STAGE_DIR");
  REQUIRE(dir_text != nullptr);
  std::filesystem::path const dir{dir_text};
  document query_file(dir / "query.json");
  auto* query_json = query_file.root();
  sirius::plan::instance_bindings bindings;
  auto const sets = worker_sets_of(query_json, bindings);
  bindings.query  = number(query_json, "query");

  // As the runner builds them: each worker's stages in the order of the stage list.
  std::map<worker_t, std::vector<sirius::Plan>> plans;
  for (auto* stage : list(query_json, "stages")) {
    auto const file = text(stage, "file");
    try {
      plans[static_cast<worker_t>(number(stage, "cn"))].push_back(stage_plan(dir / file, sets));
    } catch (const std::exception& error) {
      FAIL(file << ": " << error.what());
    }
  }
  REQUIRE_FALSE(plans.empty());
  // The bindings have no exchange service, and the spec's operator source is not called: it
  // needs the engine, and a fragment to declare the exchange sources. So what the lowering
  // refuses only when it builds operators (lower_instance_plan.hpp) is not seen here.
  for (auto const& [worker, stages] : plans) {
    std::vector<const sirius_plan*> mine;
    for (auto const& plan : stages) {
      mine.push_back(plan.c_plan());
    }
    try {
      (void)sirius::plan::lower_worker_plans(mine, bindings);
    } catch (const std::exception& error) {
      FAIL("the stages of worker " << worker << ": " << error.what());
    }
  }
}
