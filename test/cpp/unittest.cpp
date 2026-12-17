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
#include "codegen/jit/nvrtc_compiler.hpp"
#include "config.hpp"
#include "log/spdlog_owning_sink.hpp"
#include "util/segfault_backtrace.hpp"
#include "utils/s3_backend.hpp"
#include "utils/sirius_test_env.hpp"

#include <cuda_runtime.h>

#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

using namespace duckdb;

struct progress_line_listener : Catch::EventListenerBase {
  using EventListenerBase::EventListenerBase;

  void testCaseStarting(Catch::TestCaseInfo const& info) override
  {
    if (isatty(STDOUT_FILENO) == 0) { std::cout << "Running: " << info.name << std::endl; }
  }
};

CATCH_REGISTER_LISTENER(progress_line_listener)

// Set by the helpers that start this binary again to run one case in a process of its own.
static bool is_test_child_process() { return std::getenv("SIRIUS_TEST_CHILD_PROCESS") != nullptr; }

/**
 * @brief Catch2 listener that activates/deactivates shared test environments
 * based on test tags.
 *
 * Only one shared environment can be active at a time (each owns the extension
 * lock).  The listener uses a transition-based design: it pauses the wrong
 * environment and resumes the right one in testCaseStarting, so consecutive
 * tests of the same type share a single DuckDB/SiriusContext instance without
 * any intermediate teardown.
 *
 *   [shared_context]  → g_shared_env      (scan/operator unit tests)
 *   [integration]               → g_integration_env (one-GPU integration tests)
 *   [integration][multi_gpu]    → g_integration_env_2gpu
 *   anything else               → no env active     (isolated / standalone tests)
 *
 * A [child_process] case runs its body in a child process. The parent only starts and reaps the
 * child, so it activates no environment for the case; the tags above apply in the child.
 *
 * The listener also drops the database a test file keeps for its consecutive cases
 * (sirius::test::keep_for_file), so that one never lives next to an environment.
 */
struct shared_env_listener : Catch::EventListenerBase {
  using EventListenerBase::EventListenerBase;

  enum class env_need { NONE, SHARED, INTEGRATION, INTEGRATION_2GPU };

  static env_need classify(Catch::TestCaseInfo const& info)
  {
    bool is_integration = false;
    bool is_multi_gpu   = false;
    bool is_shared      = false;
    bool runs_in_child  = false;
    for (auto const& tag : info.tags) {
      if (tag.original == "shared_context") is_shared = true;
      if (tag.original == "integration") is_integration = true;
      if (tag.original == "multi_gpu") is_multi_gpu = true;
      if (tag.original == "child_process") runs_in_child = true;
    }
    if (runs_in_child && !is_test_child_process()) return env_need::NONE;
    if (is_shared) return env_need::SHARED;
    if (is_integration && is_multi_gpu) return env_need::INTEGRATION_2GPU;
    if (is_integration) return env_need::INTEGRATION;
    return env_need::NONE;
  }

  void testRunStarting(Catch::TestRunInfo const&) override
  {
    // Catch2 installs its fatal-signal handler when the run starts.
    sirius::util::install_segfault_backtrace_handler();
  }

  void testCasePartialEnded(Catch::TestCaseStats const& stats, std::uint64_t) override
  {
    // After a failed assertion the next section or case starts on a new database.
    if (stats.totals.assertions.failed > 0) { sirius::test::drop_kept_unless(); }
  }

  void testRunEnded(Catch::TestRunStats const&) override
  {
    // main() ends with std::quick_exit, which destroys no static object.
    sirius::test::drop_kept_unless();
  }

  void testCaseStarting(Catch::TestCaseInfo const& info) override
  {
    auto needs = classify(info);

    // A database a file keeps for its cases goes before an environment resumes, and never lives
    // into a case of another file.
    sirius::test::drop_kept_unless(needs == env_need::NONE ? std::string_view{info.lineInfo.file}
                                                           : std::string_view{});

    // Pause environments that should not be active for this test
    if (needs != env_need::SHARED && sirius::test::g_shared_env &&
        sirius::test::g_shared_env->is_active()) {
      sirius::test::g_shared_env->pause();
    }
    if (needs != env_need::INTEGRATION && sirius::test::g_integration_env &&
        sirius::test::g_integration_env->is_active()) {
      sirius::test::g_integration_env->pause();
    }
    // Keep the selected integration environment active across adjacent cases.
    if (needs != env_need::INTEGRATION_2GPU && sirius::test::g_integration_env_2gpu &&
        sirius::test::g_integration_env_2gpu->is_active()) {
      sirius::test::g_integration_env_2gpu->pause();
    }

    // Resume the environment this test needs
    if (needs == env_need::SHARED && sirius::test::g_shared_env &&
        !sirius::test::g_shared_env->is_active()) {
      sirius::test::g_shared_env->resume();
    }
    if (needs == env_need::INTEGRATION && sirius::test::g_integration_env &&
        !sirius::test::g_integration_env->is_active()) {
      sirius::test::g_integration_env->resume();
    }
    if (needs == env_need::INTEGRATION_2GPU && sirius::test::g_integration_env_2gpu &&
        !sirius::test::g_integration_env_2gpu->is_active()) {
      sirius::test::g_integration_env_2gpu->resume();
    }
  }
};

CATCH_REGISTER_LISTENER(shared_env_listener)

/**
 * @brief The test cases during which NVRTC rejected a kernel although they do not expect it.
 *
 * Catch2 runs the test cases of a process one after another on one thread, which is the only one
 * that reads or writes this.
 */
std::vector<std::string>& unexpected_compile_failures()
{
  static std::vector<std::string> names;
  return names;
}

/**
 * @brief Catch2 listener that records every test case during which a kernel failed to compile,
 *        unless the test case is tagged `[compile_failure]`.
 *
 * A kernel that fails to compile is a code generator bug, but a test can pass in spite of it: a
 * SQL test that expects CPU Replay gets DuckDB's answer whether the kernel overflowed or did not
 * compile. The listener reads `codegen::jit::CompileStats::failed_compiles`, which counts the
 * expression kernels and the decode kernels alike, so no fixture has to check for it, and `main`
 * fails the run when a test case was recorded.
 */
struct compile_failure_listener : Catch::EventListenerBase {
  using EventListenerBase::EventListenerBase;

  void testCaseStarting(Catch::TestCaseInfo const&) override
  {
    _failed_before = codegen::jit::compile_stats().failed_compiles;
  }

  void testCaseEnded(Catch::TestCaseStats const& stats) override
  {
    if (codegen::jit::compile_stats().failed_compiles == _failed_before) { return; }
    auto const& info    = *stats.testInfo;
    bool const expected = std::ranges::any_of(
      info.tags, [](auto const& tag) { return tag.original == "compile_failure"; });
    if (!expected) { unexpected_compile_failures().push_back(info.name); }
  }

 private:
  std::uint64_t _failed_before{0};
};

CATCH_REGISTER_LISTENER(compile_failure_listener)

/**
 * @brief Returns the exit code of a run whose Catch2 session returned @p session_result: a failure
 *        when a test case was recorded in `unexpected_compile_failures`, which it lists on stderr.
 */
int exit_code_after_compile_failures(int session_result)
{
  auto const& names = unexpected_compile_failures();
  if (names.empty()) { return session_result; }
  std::cerr << "\nNVRTC rejected a kernel during " << names.size()
            << " test case(s) not tagged [compile_failure]:\n";
  for (auto const& name : names) {
    std::cerr << "  " << name << '\n';
  }
  return session_result != 0 ? session_result : EXIT_FAILURE;
}

int main(int argc, char* argv[])
{
  // Keep test-only DuckDB options out of normal Sirius builds and sessions. This process opts in
  // before constructing the shared databases used by the runtime-fallback integration tests.
  setenv("SIRIUS_ENABLE_TEST_OPTIONS", "1", 1);

  // Install the crash backtrace handler up front so it covers the whole test
  // run, independent of when (or whether) the extension's LoadInternal runs.
  sirius::util::install_segfault_backtrace_handler();

  // Initialize the logger
  // SIRIUS_TEST_LOG_DIR lets concurrent test processes (CI shards) log to separate dirs.
  auto const* log_dir_env = std::getenv("SIRIUS_TEST_LOG_DIR");
  Config::LOG_DIR         = log_dir_env ? log_dir_env : SIRIUS_UNITTEST_LOG_DIR;
  auto lvl = sirius::log::string_to_enum(Config::LOG_LEVEL).value_or(sirius::log::level::info);
  auto flush =
    Config::LOG_FLUSH_SECONDS <= 0
      ? std::nullopt
      : std::optional<std::chrono::milliseconds>{std::chrono::seconds{Config::LOG_FLUSH_SECONDS}};
  auto log_sink = sirius::log::make_spdlog_owning_sink({Config::LOG_DIR, flush});
  sirius::log::set_sink(std::move(log_sink), lvl);

  // This child must register a replacement before the first Sirius load. Even creating a
  // paused shared_test_env below would initialize the process-wide callback cache too early.
  auto const* preload_child = std::getenv("SIRIUS_REGISTRY_PRELOAD_CHILD");
  if (preload_child && std::string(preload_child) == "1") {
    Catch::Session session;
    if (int const status = session.applyCommandLine(argc, argv); status != 0) { return status; }
    return exit_code_after_compile_failures(session.run());
  }

  // Create shared test environments. Both start PAUSED and are only activated
  // by the listener for tests with the matching tag. This avoids GPU memory
  // conflicts with operator tests that use their own memory managers.
  // Only one environment can be active at a time.
  //
  // A test child builds no environment here: the listener builds the one its case is tagged for.
  bool const is_child  = is_test_child_process();
  auto const env_start = is_child ? sirius::test::shared_test_env::start::PAUSED
                                  : sirius::test::shared_test_env::start::ACTIVE;
  // The first build disables Sirius for the DuckDB instances the tests open themselves
  // (shared_test_env::create_db). A child can reach its case without a build.
  if (is_child) { setenv("SIRIUS_DISABLE", "1", 1); }

  auto const* child_config_override = std::getenv("SIRIUS_TEST_SHARED_CONFIG_OVERRIDE");
  auto scan_config_path =
    child_config_override != nullptr
      ? std::filesystem::path(child_config_override)
      : std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" / "scan" / "memory.yaml";
  sirius::test::shared_test_env scan_env(scan_config_path, env_start);
  if (!is_child) { scan_env.pause(); }
  sirius::test::g_shared_env = &scan_env;

  auto integration_config_path = child_config_override != nullptr
                                   ? std::filesystem::path(child_config_override)
                                   : sirius::test::integration_config_path();
  sirius::test::shared_test_env integration_env(integration_config_path, env_start);
  if (!is_child) { integration_env.pause(); }
  sirius::test::g_integration_env = &integration_env;

  // 2-GPU integration env. The listener activates it for [integration][multi_gpu]
  // cases and keeps it active across adjacent cases.
  auto integration_config_2gpu_path = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test" / "cpp" /
                                      "integration" / "integration-2gpu.yaml";
  int _dev_count = 0;
  cudaGetDeviceCount(&_dev_count);
  std::optional<sirius::test::shared_test_env> integration_env_2gpu_holder;
  if (_dev_count >= 2) {
    integration_env_2gpu_holder.emplace(integration_config_2gpu_path, env_start);
    if (!is_child) { integration_env_2gpu_holder->pause(); }
    sirius::test::g_integration_env_2gpu = &(*integration_env_2gpu_holder);
  }

  // Bring up the S3 test backend (a spawned SeaweedFS process) once, when the
  // [s3] suite is run with SIRIUS_TEST_S3_AUTO=1; a no-op otherwise. Doing it
  // here (rather than per-test) keeps it out of the default `make test` path and
  // lets a strict bring-up failure abort with a clear message instead of
  // silently skipping every [s3] test green.
  try {
    sirius::test::ensure_s3_test_env();
  } catch (std::exception const& e) {
    std::cerr << "[s3] fatal: " << e.what() << std::endl;
    sirius::test::shutdown_s3_test_env();
    return EXIT_FAILURE;
  }

  Catch::Session session;
  // Catch2 prints what it rejects. Running on would ignore the filter and the shard, and run
  // every test.
  int result = session.applyCommandLine(argc, argv);
  if (result == 0) { result = exit_code_after_compile_failures(session.run()); }

  sirius::test::shutdown_s3_test_env();

  sirius::test::g_integration_env_2gpu = nullptr;
  sirius::test::g_integration_env      = nullptr;
  sirius::test::g_shared_env           = nullptr;

  std::fflush(stdout);
  std::fflush(stderr);
  std::quick_exit(result);
}
