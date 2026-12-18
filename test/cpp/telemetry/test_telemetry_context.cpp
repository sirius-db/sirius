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

#include "catch.hpp"
#include "pipeline/repository_wiring.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "scan/test_utils.hpp"
#include "sirius/exception.hpp"
#include "sirius_config.hpp"
#include "sirius_extension.hpp"
#include "telemetry/nvtx_injection.hpp"
#include "telemetry/query_telemetry.hpp"
#include "telemetry/telemetry_context.hpp"
#include "utils/child_process_environment.hpp"
#include "utils/sirius_test_env.hpp"
#include "utils/test_physical_operator.hpp"

#include <dlfcn.h>
#include <spawn.h>
#include <sys/wait.h>

#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace sirius;
using namespace sirius::telemetry;

extern "C" int InitializeInjectionNvtx2(void* get_export_table);

namespace {

class scoped_env_restore {
 public:
  explicit scoped_env_restore(const char* name) : name_(name)
  {
    if (auto const* value = std::getenv(name)) { original_ = value; }
  }

  ~scoped_env_restore()
  {
    if (original_) {
      ::setenv(name_.c_str(), original_->c_str(), /*overwrite=*/1);
    } else {
      ::unsetenv(name_.c_str());
    }
  }

  scoped_env_restore(scoped_env_restore const&)            = delete;
  scoped_env_restore& operator=(scoped_env_restore const&) = delete;

 private:
  std::string name_;
  std::optional<std::string> original_;
};

std::string uuid_str(const quent::Uuid& id) { return quent::to_string(id); }

/// Read every line of every ndjson file that the quent context wrote.
std::vector<std::string> read_all_telemetry_lines(const std::filesystem::path& dir,
                                                  std::string_view entity = {})
{
  std::vector<std::string> lines;
  for (const auto& entry : std::filesystem::recursive_directory_iterator(dir)) {
    if (!entry.is_regular_file() || entry.path().extension() != ".ndjson") { continue; }
    if (!entity.empty() && entry.path().parent_path().filename().string() != entity) { continue; }
    std::ifstream in(entry.path());
    std::string line;
    while (std::getline(in, line)) {
      if (!line.empty()) { lines.push_back(line); }
    }
  }
  return lines;
}

bool any_line_with_all(const std::vector<std::string>& lines,
                       const std::vector<std::string>& needles)
{
  for (const auto& line : lines) {
    bool all = true;
    for (const auto& needle : needles) {
      if (line.find(needle) == std::string::npos) {
        all = false;
        break;
      }
    }
    if (all) { return true; }
  }
  return false;
}

}  // namespace

TEST_CASE("fresh runtime startup captures the libcucascade domain only when opted in",
          "[telemetry_context][isolated_context]")
{
  auto const enable_quent = GENERATE(false, true);
  auto const nvtx_setting =
    GENERATE(std::string{"default"}, std::string{"false"}, std::string{"true"});
  auto const use_ffi = GENERATE(false, true);
  CAPTURE(enable_quent, nvtx_setting, use_ffi);
  auto const root =
    std::filesystem::temp_directory_path() / ("sirius_nvtx_startup_" + std::to_string(::getpid()));
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);
  auto const config_path = root / "sirius.yaml";
  auto const output      = root / "telemetry";
  {
    std::ofstream config(config_path);
    config << "sirius:\n"
              "  topology: { num_gpus: 1 }\n"
              "  memory:\n"
              "    gpu: { usage_limit_fraction: 0.1 }\n"
              "    host: { capacity_bytes: 2Gi, initial_number_pools: 1, pool_size: 128 }\n"
              "  executor:\n"
              "    pipeline: { num_threads: 1 }\n"
              "    task_creator: { num_threads: 1 }\n"
              "  telemetry:\n"
              "    enable_quent: "
           << (enable_quent ? "true" : "false") << '\n';
    if (nvtx_setting != "default") { config << "    enable_nvtx: " << nvtx_setting << '\n'; }
    config << "    output_directory: " << output.string() << '\n';
    REQUIRE(config.good());
  }

  // NVTX caches domain handles and Quent's hook is installed once per process.
  // Use a fresh helper without the unit runner's shared environment startup.
  // FFI initializes its own runtime; disable the embedded DuckDB's automatic one.
  sirius::test::child_process_environment environment{
    {{"SIRIUS_DISABLE", use_ffi ? "1" : "0"},
     {"SIRIUS_CONFIG_FILE", config_path.string()},
     {"SIRIUS_LOG_DIR", (root / "logs").string()}},
    {"NVTX_INJECTION64_PATH", "NVTX_INJECTION32_PATH"}};
  auto executable =
    (std::filesystem::canonical("/proc/self/exe").parent_path() / "sirius_nvtx_startup").string();
  std::string mode  = use_ffi ? "ffi" : "duckdb";
  char* arguments[] = {executable.data(), mode.data(), nullptr};
  pid_t child{};
  REQUIRE(::posix_spawn(
            &child, executable.c_str(), nullptr, nullptr, arguments, environment.data()) == 0);
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  int status{};
  bool finished = false;
  while (std::chrono::steady_clock::now() < deadline) {
    auto const result = ::waitpid(child, &status, WNOHANG);
    if (result == child) {
      finished = true;
      break;
    }
    if (result < 0 && errno != EINTR) { break; }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  if (!finished) {
    (void)::kill(child, SIGKILL);
    (void)::waitpid(child, &status, 0);
  }
  INFO("NVTX startup artifacts: " << root);
  REQUIRE(finished);
  REQUIRE(WIFEXITED(status));
  REQUIRE(WEXITSTATUS(status) == 0);
  if (enable_quent) {
    REQUIRE(std::filesystem::is_directory(output));
    REQUIRE_FALSE(read_all_telemetry_lines(output).empty());
  }
  auto const lines = std::filesystem::is_directory(output)
                       ? read_all_telemetry_lines(output, "NvtxEvent")
                       : std::vector<std::string>{};
  if (enable_quent && nvtx_setting == "true") {
    REQUIRE(any_line_with_all(lines, {"\"DomainCreate\"", "\"name\":\"libcucascade\""}));
    REQUIRE(any_line_with_all(lines, {"\"RangePush\"", "topology:discover"}));
  } else {
    REQUIRE(lines.empty());
  }
  std::filesystem::remove_all(root);
}

TEST_CASE("SIRIUS_DISABLE skips automatic NVTX injection discovery",
          "[telemetry_context][isolated_context]")
{
  scoped_env_restore restore_disable{"SIRIUS_DISABLE"};
  scoped_env_restore restore_nvtx_path{"NVTX_INJECTION64_PATH"};
  ::setenv("SIRIUS_DISABLE", "1", /*overwrite=*/1);
  ::unsetenv("NVTX_INJECTION64_PATH");

  {
    duckdb::DuckDB db(nullptr);
    duckdb::SiriusExtension extension;
    REQUIRE(db.ExtensionIsLoaded(extension.Name()));
  }

  CHECK(std::getenv("NVTX_INJECTION64_PATH") == nullptr);
}

TEST_CASE("static NVTX injection path resolves the host initializer", "[telemetry_context]")
{
  auto* handle = ::dlopen(sirius::telemetry::detail::static_injection_path, RTLD_LAZY | RTLD_LOCAL);
  REQUIRE(handle != nullptr);
  CHECK(::dlsym(handle, "InitializeInjectionNvtx2") ==
        reinterpret_cast<void*>(&InitializeInjectionNvtx2));
  CHECK(::dlclose(handle) == 0);
}

TEST_CASE("telemetry_context without a memory manager uses the fallback GPU group",
          "[telemetry_context]")
{
  const auto out_dir = std::filesystem::temp_directory_path() /
                       ("sirius_telemetry_nomgr_" + std::to_string(::getpid()));
  std::filesystem::remove_all(out_dir);
  telemetry_config config;
  config.enable_quent     = true;
  config.output_directory = out_dir.string();
  config.engine_name      = "test-engine";

  std::string worker_id, fallback_id;
  {
    auto context = telemetry_context::create(make_quent_context(config), config, nullptr);
    REQUIRE(context->get_memory_context() != nullptr);
    const auto& gpu0 = context->gpu_device_telemetry_handles(0);
    // No manager means no declared devices: every ordinal resolves to the one fallback group.
    REQUIRE(gpu0.device.id() == context->gpu_device_telemetry_handles(1).device.id());
    worker_id   = uuid_str(context->worker_id().raw());
    fallback_id = uuid_str(gpu0.device.id().raw());
  }
  const auto lines = read_all_telemetry_lines(out_dir);
  REQUIRE(any_line_with_all(lines, {"shared-thread-group", worker_id}));
  REQUIRE(any_line_with_all(lines, {"\"gpu-fallback\"", worker_id, fallback_id}));
  std::filesystem::remove_all(out_dir);
}

namespace {

class attributed_operator final : public sirius::op::test_physical_operator {
 public:
  attributed_operator()
    : test_physical_operator(sirius::op::SiriusPhysicalOperatorType::PROJECTION,
                             duckdb::vector<sirius::logical_type>{},
                             0)
  {
  }

  std::optional<quent::DynamicAttributes> telemetry_attributes() const override
  {
    quent::DynamicAttributes attributes;
    attributes.add("compiled_ns", std::uint64_t{1234});
    attributes.add("compiled_plan", "the plan");
    return attributes;
  }
};

}  // namespace

TEST_CASE("emit_plan_telemetry declares a pipeline with what its operators add",
          "[telemetry_context]")
{
  const auto out_dir = std::filesystem::temp_directory_path() /
                       ("sirius_telemetry_attributes_" + std::to_string(::getpid()));
  std::filesystem::remove_all(out_dir);
  telemetry_config config;
  config.enable_quent     = true;
  config.output_directory = out_dir.string();
  config.engine_name      = "test-engine";

  std::string pipeline_id;
  {
    auto context = telemetry_context::create(make_quent_context(config), config, nullptr);
    sirius::pipeline::pipeline_build_context build_context{nullptr};
    attributed_operator op;
    auto pipeline = std::make_shared<sirius::pipeline::sirius_pipeline>(build_context);
    sirius::pipeline::sirius_pipeline_build_state state;
    state.set_pipeline_source(*pipeline, op);
    state.set_pipeline_operators(*pipeline, {op});
    state.set_pipeline_sink(*pipeline, &op, 0);
    pipeline->set_pipeline_id(0);
    op.set_pipeline(pipeline);
    sirius::pipeline::assign_operator_ids({pipeline});
    pipeline_id = uuid_str(pipeline->pipeline_uuid());

    emit_plan_telemetry(context->context(),
                        {pipeline},
                        quent::now_v7(),
                        query_telemetry_info{quent::worker_query::WorkerQueryId{quent::now_v7()},
                                             context->worker_id(),
                                             sirius::query_id_t{0}});
  }
  const auto lines = read_all_telemetry_lines(out_dir, "Operator");
  INFO("Operator lines: " << (lines.empty() ? std::string{} : lines.front()));
  REQUIRE(any_line_with_all(lines,
                            {pipeline_id,
                             "\"PROJECTION(0)\"",
                             "\"compiled_ns\"",
                             "1234",
                             "\"compiled_plan\"",
                             "the plan"}));
  std::filesystem::remove_all(out_dir);
}

TEST_CASE("telemetry_context nests threads under per-GPU device groups",
          "[telemetry_context][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }
  auto manager       = initialize_memory_manager(2);
  const auto out_dir = std::filesystem::temp_directory_path() /
                       ("sirius_telemetry_test_" + std::to_string(::getpid()));
  std::filesystem::remove_all(out_dir);

  telemetry_config config;
  config.enable_quent     = true;
  config.output_directory = out_dir.string();
  config.engine_name      = "test-engine";

  std::string worker_id;
  std::string gpu0_id, gpu1_id, gpu0_exec_id, gpu0_mgr_id;
  {
    auto context =
      telemetry_context::create(std::move(make_quent_context(config)), config, manager.get());
    const auto& gpu0 = context->gpu_device_telemetry_handles(0);
    worker_id        = uuid_str(context->worker_id().raw());
    gpu0_id          = uuid_str(gpu0.device.id().raw());
    gpu1_id          = uuid_str(context->gpu_device_telemetry_handles(1).device.id().raw());
    gpu0_exec_id     = uuid_str(gpu0.executor_threads.id().raw());
    gpu0_mgr_id      = uuid_str(gpu0.manager_threads.id().raw());

    // Every declared resource has its own id.
    const std::vector<std::string> ids{worker_id, gpu0_id, gpu1_id, gpu0_exec_id, gpu0_mgr_id};
    for (size_t i = 0; i < ids.size(); i++) {
      for (size_t j = i + 1; j < ids.size(); j++) {
        REQUIRE(ids[i] != ids[j]);
      }
    }

    // Unknown devices reuse one fallback group.
    const auto& fallback = context->gpu_device_telemetry_handles(99);
    REQUIRE(fallback.device.id() == context->gpu_device_telemetry_handles(99).device.id());
    REQUIRE(fallback.device.id() != gpu0.device.id());

    // Emit the same resource references as the GPU executor.
    auto exec_thread = context->context().executor_thread_observer()->handle();
    exec_thread.spawned({.label = "test-gpu0-exec-0", .group_id = gpu0.executor_threads.id()});
    auto manager_thread = context->context().task_manager_loop_thread_observer()->handle();
    manager_thread.spawned({.label = "gpu-0-exec-manager", .group_id = gpu0.manager_threads.id()});
    auto task_queue = context->context().task_queue_observer()->handle();
    task_queue.created({.worker_id     = context->worker_id(),
                        .gpu_device_id = gpu0.device.id(),
                        .label         = "gpu_pipeline-task-queue"});

  }  // The context flushes the ndjson files.

  const auto lines = read_all_telemetry_lines(out_dir);
  REQUIRE(!lines.empty());

  // Device groups are declared under the worker, with matching ids.
  REQUIRE(any_line_with_all(lines, {"\"gpu-0\"", worker_id, gpu0_id}));
  REQUIRE(any_line_with_all(lines, {"\"gpu-1\"", worker_id, gpu1_id}));
  // Thread groups are declared under the gpu-0 device group or worker.
  REQUIRE(any_line_with_all(lines, {"gpu-0-executor-threads", gpu0_id, gpu0_exec_id}));
  REQUIRE(any_line_with_all(lines, {"gpu-0-manager-threads", gpu0_id, gpu0_mgr_id}));
  REQUIRE(any_line_with_all(lines, {"shared-thread-group", worker_id}));
  // Threads and queues point at their declared GPU resources.
  REQUIRE(any_line_with_all(lines, {"test-gpu0-exec-0", gpu0_exec_id}));
  REQUIRE(any_line_with_all(lines, {"gpu-0-exec-manager", gpu0_mgr_id}));
  REQUIRE(any_line_with_all(lines, {"gpu_pipeline-task-queue", gpu0_id}));

  std::filesystem::remove_all(out_dir);
}

namespace {

// One telemetry output directory per test, removed on both ends.
struct telemetry_dir {
  explicit telemetry_dir(std::string const& name)
    : path(std::filesystem::temp_directory_path() / (name + "_" + std::to_string(::getpid())))
  {
    std::filesystem::remove_all(path);
    config.enable_quent     = true;
    config.output_directory = path.string();
    config.engine_name      = "test-engine";
  }
  ~telemetry_dir() { std::filesystem::remove_all(path); }

  std::filesystem::path path;
  telemetry_config config;
};

constexpr char const* TEST_WORKER_TAG = "node-a";

}  // namespace

TEST_CASE("standalone execution owns all three query lifecycles",
          "[telemetry_context][query_telemetry]")
{
  telemetry_dir dir("local_query");
  std::string query_id, attempt_id, worker_query_id;
  {
    auto context = telemetry_context::create(
      make_quent_context(dir.config), dir.config, nullptr, engine_binding::local);
    auto trace      = query_telemetry::create(operator_params{}, *context, "local", std::nullopt);
    query_id        = uuid_str(trace.query_id().raw());
    attempt_id      = uuid_str(trace.attempt_id().raw());
    worker_query_id = uuid_str(trace.worker_query_id().raw());
    trace.planning();
    trace.executing();
    trace.finished(true);
  }

  auto const queries  = read_all_telemetry_lines(dir.path, "Query");
  auto const attempts = read_all_telemetry_lines(dir.path, "QueryAttempt");
  auto const workers  = read_all_telemetry_lines(dir.path, "WorkerQuery");
  CHECK(any_line_with_all(queries, {query_id, "local"}));
  CHECK(any_line_with_all(attempts, {attempt_id, query_id}));
  CHECK(any_line_with_all(workers, {worker_query_id, attempt_id}));
  CHECK(any_line_with_all(queries, {query_id, "success", "true"}));
  CHECK(any_line_with_all(attempts, {attempt_id, "success", "true"}));
  CHECK(any_line_with_all(workers, {worker_query_id, "success", "true"}));
  // Destruction must not emit a second finish after success.
  for (auto const* lines : {&queries, &attempts, &workers}) {
    CHECK_FALSE(any_line_with_all(*lines, {"success", "false"}));
  }
}

TEST_CASE("unwinding finishes each local query lifecycle once",
          "[telemetry_context][query_telemetry]")
{
  telemetry_dir dir("interrupted_query");
  {
    auto context = telemetry_context::create(
      make_quent_context(dir.config), dir.config, nullptr, engine_binding::local);
    auto interrupt = [&] {
      auto trace = query_telemetry::create(operator_params{}, *context, {}, {});
      throw invalid_input_exception("interrupted before planning");
    };
    REQUIRE_THROWS_AS(interrupt(), invalid_input_exception);
  }

  // Each lifecycle emitted only its initial event and an unsuccessful finish.
  for (auto const* entity : {"Query", "QueryAttempt", "WorkerQuery"}) {
    auto const lines = read_all_telemetry_lines(dir.path, entity);
    CHECK(lines.size() == 2);
    CHECK(any_line_with_all(lines, {"success", "false"}));
  }
}

TEST_CASE("gateway workers own only the WorkerQuery", "[telemetry_context][query_telemetry]")
{
  telemetry_dir dir("gateway_query");
  operator_params options;
  options.telemetry_query_uuid = uuid_str(quent::now_v7());
  std::string worker_query_id;
  {
    auto context = telemetry_context::create(
      make_quent_context(dir.config), dir.config, nullptr, engine_binding::gateway);
    context->bind_engine(quent::engine::EngineId{quent::now_v7()}, TEST_WORKER_TAG);
    REQUIRE_THROWS_AS(query_telemetry::create(options, *context, {}, {}), invalid_input_exception);

    options.telemetry_query_attempt_uuid = uuid_str(quent::now_v7());
    auto trace                           = query_telemetry::create(options, *context, {}, {});
    CHECK(uuid_str(trace.query_id().raw()) == options.telemetry_query_uuid);
    CHECK(uuid_str(trace.attempt_id().raw()) == options.telemetry_query_attempt_uuid);
    worker_query_id = uuid_str(trace.worker_query_id().raw());
    trace.planning();
  }

  CHECK(read_all_telemetry_lines(dir.path, "Query").empty());
  CHECK(read_all_telemetry_lines(dir.path, "QueryAttempt").empty());
  auto const workers = read_all_telemetry_lines(dir.path, "WorkerQuery");
  CHECK(any_line_with_all(workers, {worker_query_id, options.telemetry_query_attempt_uuid}));
  CHECK(any_line_with_all(workers, {worker_query_id, "success", "false"}));
}

TEST_CASE("local binding emits its own Engine and Worker at construction",
          "[telemetry_context][engine_binding]")
{
  telemetry_dir dir("sirius_telemetry_local");

  std::string engine_id;
  {
    auto context = telemetry_context::create(
      make_quent_context(dir.config), dir.config, nullptr, engine_binding::local);
    engine_id = uuid_str(context->engine_id().raw());
  }

  CHECK(any_line_with_all(read_all_telemetry_lines(dir.path, "Engine"), {engine_id}));
  CHECK(any_line_with_all(read_all_telemetry_lines(dir.path, "Worker"), {engine_id, "\"worker\""}));
}

TEST_CASE("gateway binding parents the Worker on the gateway's Engine",
          "[telemetry_context][engine_binding]")
{
  telemetry_dir dir("sirius_telemetry_gateway");
  auto const gateway_engine = quent::engine::EngineId{quent::now_v7()};
  auto const gateway_id     = uuid_str(gateway_engine.raw());

  std::string group_id;
  {
    auto context = telemetry_context::create(
      make_quent_context(dir.config), dir.config, nullptr, engine_binding::gateway);
    context->bind_engine(gateway_engine, TEST_WORKER_TAG);

    CHECK(context->engine_id() == gateway_engine);
    // The default group of untagged queries lands under the gateway's Engine.
    group_id = uuid_str(context->default_query_group_id().raw());
  }

  // No Engine of its own: the gateway declares it.
  CHECK(read_all_telemetry_lines(dir.path, "Engine").empty());
  CHECK(
    any_line_with_all(read_all_telemetry_lines(dir.path, "Worker"), {gateway_id, TEST_WORKER_TAG}));
  CHECK(
    any_line_with_all(read_all_telemetry_lines(dir.path, "QueryGroup"), {group_id, gateway_id}));
}

TEST_CASE("an unbound gateway worker falls back to its own Engine",
          "[telemetry_context][engine_binding]")
{
  telemetry_dir dir("sirius_telemetry_fallback");

  std::string local_id;
  {
    auto context = telemetry_context::create(
      make_quent_context(dir.config), dir.config, nullptr, engine_binding::gateway);

    // A query before the gateway's SET binds a local Engine.
    std::ignore             = context->default_query_group_id();
    auto const local_engine = context->engine_id();
    local_id                = uuid_str(local_engine.raw());

    // A later gateway bind only warns: the first bind wins.
    context->bind_engine(quent::engine::EngineId{quent::now_v7()}, TEST_WORKER_TAG);
    CHECK(context->engine_id() == local_engine);
  }

  CHECK(any_line_with_all(read_all_telemetry_lines(dir.path, "Engine"), {local_id}));
  CHECK(any_line_with_all(read_all_telemetry_lines(dir.path, "Worker"), {local_id, "\"worker\""}));
}

TEST_CASE("a local worker refuses a gateway Engine", "[telemetry_context][engine_binding]")
{
  telemetry_dir dir("sirius_telemetry_refuse");
  auto context = telemetry_context::create(
    make_quent_context(dir.config), dir.config, nullptr, engine_binding::local);

  CHECK_THROWS_AS(context->bind_engine(quent::engine::EngineId{quent::now_v7()}, TEST_WORKER_TAG),
                  sirius::invalid_input_exception);
}

TEST_CASE("SIRIUS_TELEMETRY_ENGINE_BINDING selects the binding",
          "[telemetry_context][engine_binding]")
{
  constexpr char const* env_name = "SIRIUS_TELEMETRY_ENGINE_BINDING";
  scoped_env_restore restore(env_name);

  ::unsetenv(env_name);
  CHECK(engine_binding_from_env() == engine_binding::local);

  ::setenv(env_name, "local", 1);
  CHECK(engine_binding_from_env() == engine_binding::local);

  ::setenv(env_name, "gateway", 1);
  CHECK(engine_binding_from_env() == engine_binding::gateway);

  ::setenv(env_name, "nonsense", 1);
  CHECK_THROWS_AS(engine_binding_from_env(), sirius::invalid_input_exception);
}

TEST_CASE("telemetry UUID settings validate their input", "[telemetry_context][engine_binding]")
{
  REQUIRE(sirius::test::g_integration_env != nullptr);
  if (!sirius::test::g_integration_env->is_active()) { sirius::test::g_integration_env->resume(); }
  auto con = sirius::test::g_integration_env->make_connection();

  auto const valid = "'" + uuid_str(quent::now_v7()) + "'";

  SECTION("sirius_telemetry_query_uuid takes a UUID or empty")
  {
    CHECK_FALSE(con.Query("SET sirius_telemetry_query_uuid = " + valid)->HasError());
    CHECK_FALSE(con.Query("SET sirius_telemetry_query_uuid = ''")->HasError());
    CHECK(con.Query("SET sirius_telemetry_query_uuid = 'not-a-uuid'")->HasError());
  }

  SECTION("sirius_telemetry_query_attempt_uuid takes a UUID or empty")
  {
    CHECK_FALSE(con.Query("SET sirius_telemetry_query_attempt_uuid = " + valid)->HasError());
    CHECK_FALSE(con.Query("SET sirius_telemetry_query_attempt_uuid = ''")->HasError());
    CHECK(con.Query("SET sirius_telemetry_query_attempt_uuid = 'not-a-uuid'")->HasError());
  }

  SECTION("sirius_telemetry_worker_tag takes text, not NULL")
  {
    CHECK_FALSE(con.Query("SET sirius_telemetry_worker_tag = 'worker_2'")->HasError());
    CHECK_FALSE(con.Query("SET sirius_telemetry_worker_tag = ''")->HasError());
    CHECK(con.Query("SET sirius_telemetry_worker_tag = NULL")->HasError());
  }

  SECTION("sirius_telemetry_engine_uuid is refused under local binding")
  {
    CHECK(con.Query("SET sirius_telemetry_engine_uuid = 'not-a-uuid'")->HasError());

    auto const refused = con.Query("SET sirius_telemetry_engine_uuid = " + valid);
    REQUIRE(refused->HasError());
    CHECK(refused->GetError().find("this process owns its telemetry Engine") != std::string::npos);
  }
}
