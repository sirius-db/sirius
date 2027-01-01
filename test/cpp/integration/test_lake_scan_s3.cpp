// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
// clang-format off
// Include DuckDB and marker fixtures before sirius_context.hpp so <linux/fs.h> BLOCK_SIZE never
// precedes DuckDB headers.
#include "op/scan/lake/lake_store_route.hpp"
#include "utils/lake_marker_fixture.hpp"

#include <duckdb/logging/log_manager.hpp>
#include <duckdb/logging/logger.hpp>
#include <duckdb/main/database.hpp>
// clang-format on

#include "cuda/device_health.hpp"
#include "log/cucascade_sink.hpp"
#include "log/duckdb_sink.hpp"
#include "log/level.hpp"
#include "log/logging.hpp"
#include "log/sink.hpp"
#include "memory/device_transfer.hpp"
#include "object_store_scope/settings.hpp"
#include "op/scan/parquet_scan_types.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "sirius_context.hpp"
#include "transparent/replay_admission.hpp"
#include "utils/host_allocation_fault.hpp"
#include "utils/lake_peer_process.hpp"
#include "utils/s3_backend.hpp"
#include "utils/s3_test_env.hpp"

#include <rmm/error.hpp>

#include <cucascade/error.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/log/logging.hpp>
#include <cucascade/memory/error.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <initializer_list>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <set>
#include <source_location>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace sirius::test {
std::optional<sirius::scan_manager::partial_batch_options>
exchange_manager_partial_batch_for_quiescent_test(
  sirius::scan_manager::sirius_scan_manager& manager,
  std::optional<sirius::scan_manager::partial_batch_options> next);
}  // namespace sirius::test

namespace {
using namespace sirius::test::lake_marker;
namespace peer = sirius::test::lake_peer;
namespace sc   = sirius::object_store_scope;
using sirius::test::scoped_sirius_setting;
using sirius::test::sql_literal;
constexpr char uri[] = "s3://lake-peer/object";
using late           = sirius::transparent::late_failure_cause;

static_assert(SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_DEBUG,
              "DEBUG log checks require active Sirius DEBUG logging");
static_assert(CUCASCADE_MIN_LOG_LEVEL <= 3,
              "WARN log checks require active cuCascade WARN logging");

// Exact pinned cuCascade warning sites at P = d52e9b2d3908.
constexpr std::uint32_t kRestReactorDataRetryLine = 1603;
constexpr std::uint32_t kRestIoctxOpenTagWarnLine = 384;

// Scopes partial-batch residence off on an exclusively owned, quiescent scan_manager so mixed
// coalescing tests never depend on the 2 s max_residence timer.
class scoped_quiescent_no_partial_batch {
 public:
  explicit scoped_quiescent_no_partial_batch(sirius::scan_manager::sirius_scan_manager& manager)
    : manager_(manager),
      saved_(
        sirius::test::exchange_manager_partial_batch_for_quiescent_test(manager_, std::nullopt))
  {
    if (!saved_.has_value()) {
      (void)sirius::test::exchange_manager_partial_batch_for_quiescent_test(manager_, saved_);
      throw std::logic_error("expected default partial_batch policy to be enabled before scope");
    }
    active_ = true;
  }

  ~scoped_quiescent_no_partial_batch() noexcept
  {
    if (!active_) return;
    active_ = false;
    try {
      (void)sirius::test::exchange_manager_partial_batch_for_quiescent_test(manager_, saved_);
    } catch (...) {
    }
  }

  scoped_quiescent_no_partial_batch(scoped_quiescent_no_partial_batch const&)            = delete;
  scoped_quiescent_no_partial_batch& operator=(scoped_quiescent_no_partial_batch const&) = delete;

  void restore()
  {
    if (!active_) return;
    active_ = false;
    auto const while_disabled =
      sirius::test::exchange_manager_partial_batch_for_quiescent_test(manager_, saved_);
    if (while_disabled.has_value()) {
      throw std::logic_error("partial_batch unexpectedly re-enabled during disabled scope");
    }
    auto const verify_restored =
      sirius::test::exchange_manager_partial_batch_for_quiescent_test(manager_, saved_);
    if (!verify_restored.has_value() ||
        verify_restored->min_fill_percent != saved_->min_fill_percent ||
        verify_restored->min_residence != saved_->min_residence ||
        verify_restored->max_residence != saved_->max_residence) {
      throw std::logic_error("failed to restore exact partial_batch policy on scan_manager");
    }
  }

 private:
  sirius::scan_manager::sirius_scan_manager& manager_;
  std::optional<sirius::scan_manager::partial_batch_options> saved_;
  bool active_ = false;
};

struct phase_hook_guard {
  scan::physical_check_counters& c;
  decltype(c.parquet_phase_for_testing) previous = std::move(c.parquet_phase_for_testing);
  ~phase_hook_guard() { c.parquet_phase_for_testing = std::move(previous); }
};

struct metadata_hook_guard {
  scan::physical_check_counters& c;
  decltype(c.parquet_metadata_for_testing) previous = std::move(c.parquet_metadata_for_testing);
  ~metadata_hook_guard() { c.parquet_metadata_for_testing = std::move(previous); }
};

struct filter_hook_guard {
  scan::physical_check_counters& c;
  decltype(c.parquet_filter_for_testing) previous = std::move(c.parquet_filter_for_testing);
  ~filter_hook_guard() { c.parquet_filter_for_testing = std::move(previous); }
};

struct observer_callbacks_guard {
  lake::scan_observer& obs;
  ~observer_callbacks_guard()
  {
    obs.on_factory_request      = {};
    obs.before_open             = {};
    obs.after_open_issued       = {};
    obs.after_verified_open     = {};
    obs.before_conditional_read = {};
    obs.before_reopen           = {};
  }
};

// Serialize process-wide Sirius/cuCascade/DuckDB log capture across cases and sections.
std::mutex& log_capture_mutex()
{
  static std::mutex instance;
  return instance;
}

struct captured_log_record {
  sirius::log::level lvl;
  std::string file;
  std::uint32_t line = 0;
  std::string message;
};

std::string_view file_basename(std::string_view path) noexcept
{
  auto const pos = path.find_last_of("/\\");
  return pos == std::string_view::npos ? path : path.substr(pos + 1);
}

// Exact P data-retry warning at rest_reactor.cpp:1603; rejects :1751 control retries, :1732
// warm-up failures, wrong levels, wrong files and quoted/lookalike Sirius records.
bool is_cucascade_data_retry_warning(captured_log_record const& rec) noexcept
{
  return rec.lvl == sirius::log::level::warn && file_basename(rec.file) == "rest_reactor.cpp" &&
         rec.line == kRestReactorDataRetryLine &&
         rec.message.starts_with("[cucascade] rest_reactor: retrying ") &&
         !rec.message.starts_with("[cucascade] rest_reactor: retrying control request") &&
         rec.message.find(" after HTTP 503 (attempt 1/") != std::string::npos;
}

bool is_duckdb_cucascade_data_retry_warning(std::string_view lvl,
                                            std::string_view expected_warn_lvl,
                                            std::string_view msg) noexcept
{
  static std::string const prefix =
    "[rest_reactor.cpp:" + std::to_string(kRestReactorDataRetryLine) +
    "] [cucascade] rest_reactor: retrying ";
  static std::string const control_prefix =
    "[rest_reactor.cpp:" + std::to_string(kRestReactorDataRetryLine) +
    "] [cucascade] rest_reactor: retrying control request";
  return lvl == expected_warn_lvl && msg.starts_with(prefix) && !msg.starts_with(control_prefix) &&
         msg.find(" after HTTP 503 (attempt 1/") != std::string_view::npos;
}

// Broad retry / warm-up failure detector used to veto ANY retry or warm-up failure in the clean
// 412 window and any extra/unrelated retry in the one-503 window.
bool is_any_backend_retry_or_warmup_failure(captured_log_record const& rec) noexcept
{
  return rec.message.find("rest_reactor: retrying ") != std::string::npos ||
         rec.message.find("rest_reactor: warm-up exchange ") != std::string::npos ||
         rec.message.find("rest_reactor: exhausted retries") != std::string::npos;
}

bool is_any_duckdb_retry_or_warmup_failure(std::string_view msg) noexcept
{
  return msg.find("rest_reactor: retrying ") != std::string_view::npos ||
         msg.find("rest_reactor: warm-up exchange ") != std::string_view::npos ||
         msg.find("rest_reactor: exhausted retries") != std::string_view::npos;
}

// Exact P open-tag warning at rest_ioctx.cpp:384.
bool is_cucascade_open_etag_warning(captured_log_record const& rec,
                                    std::string_view expected_phrase) noexcept
{
  std::string const tail = "' " + std::string(expected_phrase) +
                           "; its bytes and metadata are cached only within this open";
  return rec.lvl == sirius::log::level::warn && file_basename(rec.file) == "rest_ioctx.cpp" &&
         rec.line == kRestIoctxOpenTagWarnLine &&
         rec.message.starts_with("[cucascade] rest_ioctx: '") && rec.message.ends_with(tail);
}

bool is_duckdb_cucascade_open_etag_warning(std::string_view lvl,
                                           std::string_view expected_warn_lvl,
                                           std::string_view msg,
                                           std::string_view expected_phrase) noexcept
{
  std::string const prefix =
    "[rest_ioctx.cpp:" + std::to_string(kRestIoctxOpenTagWarnLine) + "] [cucascade] rest_ioctx: '";
  std::string const tail = "' " + std::string(expected_phrase) +
                           "; its bytes and metadata are cached only within this open";
  return lvl == expected_warn_lvl && msg.starts_with(prefix) && msg.ends_with(tail);
}

struct open_warn_evaluation {
  bool site_matched        = false;
  bool identity_observed   = false;
  bool validator_disclosed = false;
};

open_warn_evaluation evaluate_open_etag_record(captured_log_record const& rec,
                                               std::string_view expected_phrase,
                                               std::string_view bucket_token,
                                               std::string_view key_token,
                                               std::string_view validator_token) noexcept
{
  open_warn_evaluation out;
  out.validator_disclosed =
    !validator_token.empty() && rec.message.find(validator_token) != std::string::npos;
  out.site_matched = is_cucascade_open_etag_warning(rec, expected_phrase);
  if (out.site_matched) {
    out.identity_observed =
      (!bucket_token.empty() && rec.message.find(bucket_token) != std::string::npos) ||
      (!key_token.empty() && rec.message.find(key_token) != std::string::npos);
  }
  return out;
}

// Unique Sirius route startup ERROR in sirius_scan_manager.cpp (positive real line correlated
// dynamically with the rendered DuckDB row across both N-based and main-merged views; never
// matches a P echo or an unanchored substring).
constexpr std::string_view kRouteStartupErrorText =
  "[sirius_scan_manager] REST route failed to start or initialize its cache";

bool is_sirius_route_startup_error(captured_log_record const& rec) noexcept
{
  return rec.lvl == sirius::log::level::error &&
         file_basename(rec.file) == "sirius_scan_manager.cpp" && rec.line > 0 &&
         !rec.message.starts_with("[cucascade] ") && rec.message == kRouteStartupErrorText;
}

bool is_duckdb_sirius_route_startup_error(std::string_view lvl,
                                          std::string_view expected_err_lvl,
                                          std::string_view msg,
                                          std::uint32_t bridge_line) noexcept
{
  if (bridge_line == 0 || lvl != expected_err_lvl) return false;
  std::string const exact = "[sirius_scan_manager.cpp:" + std::to_string(bridge_line) + "] " +
                            std::string(kRouteStartupErrorText);
  return msg == exact;
}

// Unique Sirius declared-file failure ERROR in parquet_scan_core.cpp, correlated dynamically with
// the rendered DuckDB row.
bool is_sirius_remote_read_reason_error(captured_log_record const& rec,
                                        std::string_view reason_name) noexcept
{
  std::string const exact =
    "[parquet_gpu_ingestible] a read of a declared file of a store failed: " +
    std::string(reason_name);
  return rec.lvl == sirius::log::level::error &&
         file_basename(rec.file) == "parquet_scan_core.cpp" && rec.line > 0 &&
         !rec.message.starts_with("[cucascade] ") && rec.message == exact;
}

bool is_duckdb_sirius_remote_read_reason_error(std::string_view lvl,
                                               std::string_view expected_err_lvl,
                                               std::string_view msg,
                                               std::uint32_t bridge_line,
                                               std::string_view reason_name) noexcept
{
  if (bridge_line == 0 || lvl != expected_err_lvl) return false;
  std::string const exact =
    "[parquet_scan_core.cpp:" + std::to_string(bridge_line) +
    "] [parquet_gpu_ingestible] a read of a declared file of a store failed: " +
    std::string(reason_name);
  return msg == exact;
}

void write_backend_log_observation_line(std::string_view window_id,
                                        std::string_view site,
                                        std::size_t count,
                                        std::string_view outcome)
{
  static std::mutex receipt_mtx;
  std::lock_guard lock(receipt_mtx);
  auto const path = peer::transcript_archive_dir() /
                    ("backend-log-observations-" + std::to_string(::getpid()) + ".jsonl");
  std::ofstream out(path, std::ios::app);
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out << "{\"window\":" << std::quoted(window_id) << ",\"site\":" << std::quoted(site)
      << ",\"count\":" << count << ",\"outcome\":" << std::quoted(outcome) << "}\n";
  out.close();
  (void)::chmod(path.c_str(), S_IRUSR | S_IWUSR);
}

// RAII characterization recorder: records "incomplete window" on unwind if fatal assertions or an
// exception exit before complete() records the drained observation.
class scoped_backend_observation {
 public:
  scoped_backend_observation(std::string window_id, std::string site)
    : window_id_(std::move(window_id)), site_(std::move(site))
  {
  }
  ~scoped_backend_observation() noexcept
  {
    if (completed_) return;
    try {
      write_backend_log_observation_line(window_id_, site_, 0, "incomplete window");
    } catch (...) {
    }
  }
  scoped_backend_observation(scoped_backend_observation const&)            = delete;
  scoped_backend_observation& operator=(scoped_backend_observation const&) = delete;

  void complete(std::size_t count, bool identity_observed)
  {
    if (completed_) return;
    write_backend_log_observation_line(
      window_id_, site_, count, identity_observed ? "identity observed" : "identity not observed");
    completed_ = true;
  }

 private:
  std::string window_id_;
  std::string site_;
  bool completed_ = false;
};

class forwarding_capture_sink final : public sirius::log::sink {
 public:
  explicit forwarding_capture_sink(std::shared_ptr<sirius::log::sink> downstream)
    : downstream_(std::move(downstream))
  {
  }
  void set_level(sirius::log::level lvl) override { downstream_->set_level(lvl); }
  [[nodiscard]] std::optional<sirius::log::level> min_accepted_level() const override
  {
    return downstream_->min_accepted_level();
  }
  [[nodiscard]] bool should_log(sirius::log::level lvl) const override
  {
    return downstream_->should_log(lvl);
  }
  void log(sirius::log::level lvl,
           std::source_location const& loc,
           std::string_view message) override
  {
    {
      std::lock_guard lock(mutex_);
      records_.push_back({lvl, std::string(loc.file_name()), loc.line(), std::string(message)});
    }
    downstream_->log(lvl, loc, message);
  }
  bool flush() override { return downstream_->flush(); }

  std::vector<captured_log_record> snapshot() const
  {
    std::lock_guard lock(mutex_);
    return records_;
  }

 private:
  std::shared_ptr<sirius::log::sink> downstream_;
  mutable std::mutex mutex_;
  std::vector<captured_log_record> records_;
};

// Constructed as the first subobject of isolated_log_window before any shared state is mutated, so
// constructor throws and early exits always execute every restoration step in order.
class log_state_rollback {
 public:
  explicit log_state_rollback(duckdb::DatabaseInstance& db)
    : log_manager_(db.GetLogManager()),
      lock_(log_capture_mutex()),
      prev_sirius_sink_(sirius::log::get_sink()),
      prev_cucascade_sink_(cucascade::log::get_current_sink()),
      prev_cucascade_level_(cucascade::log::get_min_level()),
      prev_duckdb_(log_manager_.GetConfigAndSink())
  {
  }

  ~log_state_rollback() noexcept { restore_stepwise(/*propagate_errors=*/false); }
  log_state_rollback(log_state_rollback const&)            = delete;
  log_state_rollback& operator=(log_state_rollback const&) = delete;

  void attach_capture(std::shared_ptr<forwarding_capture_sink> sink) noexcept
  {
    capture_ = std::move(sink);
  }

  std::pair<duckdb::LogConfig, duckdb::shared_ptr<duckdb::LogSink>> const& saved_duckdb()
    const noexcept
  {
    return prev_duckdb_;
  }

  void restore_stepwise(bool propagate_errors)
  {
    if (!active_) return;
    active_ = false;
    std::exception_ptr first_error;
    auto run_step = [&](auto&& step) noexcept {
      try {
        step();
      } catch (...) {
        if (!first_error) first_error = std::current_exception();
      }
    };

    run_step([&] {
      if (capture_) (void)capture_->flush();
    });
    run_step([&] { log_manager_.Flush(); });
    // Restore Sirius first because set_sink updates cuCascade's sink and threshold.
    run_step([&] { sirius::log::set_sink(prev_sirius_sink_); });
    run_step([&] {
      if (prev_cucascade_sink_) {
        (void)cucascade::log::set_sink(prev_cucascade_sink_, prev_cucascade_level_);
      } else {
        (void)cucascade::log::clear_sink();
        cucascade::log::set_min_level(prev_cucascade_level_);
      }
    });
    run_step([&] { log_manager_.RestoreConfig(prev_duckdb_.first, prev_duckdb_.second); });

    if (propagate_errors) {
      if (first_error) std::rethrow_exception(first_error);
      if (sirius::log::get_sink() != prev_sirius_sink_ ||
          cucascade::log::get_current_sink() != prev_cucascade_sink_ ||
          cucascade::log::get_min_level() != prev_cucascade_level_ ||
          log_manager_.GetLogSink() != prev_duckdb_.second ||
          log_manager_.GetConfig().enabled != prev_duckdb_.first.enabled ||
          log_manager_.GetConfig().storage != prev_duckdb_.first.storage) {
        throw std::runtime_error("shared logging state did not restore to saved baseline");
      }
    }
  }

 private:
  duckdb::LogManager& log_manager_;
  std::unique_lock<std::mutex> lock_;
  bool active_ = true;
  std::shared_ptr<sirius::log::sink> prev_sirius_sink_;
  std::shared_ptr<cucascade::log::sink> prev_cucascade_sink_;
  cucascade::log::level prev_cucascade_level_;
  std::pair<duckdb::LogConfig, duckdb::shared_ptr<duckdb::LogSink>> prev_duckdb_;
  std::shared_ptr<forwarding_capture_sink> capture_;
};

class isolated_log_window {
 public:
  explicit isolated_log_window(duckdb::DatabaseInstance& db)
    : rollback_(db), db_(db), log_manager_(db.GetLogManager()), inspector_(db)
  {
    // Switch through disabled stdout and select a fresh memory sink while still disabled; verify
    // sink ownership changed before enabling capture. Never truncate a borrowed sink.
    log_manager_.SetEnableLogging(false);
    log_manager_.SetLogSink(db_, "stdout");
    log_manager_.SetLogSink(db_, duckdb::LogConfig::IN_MEMORY_STORAGE_NAME);
    owned_duckdb_sink_ = log_manager_.GetLogSink();
    if (!owned_duckdb_sink_ || owned_duckdb_sink_ == rollback_.saved_duckdb().second) {
      throw std::runtime_error("failed to allocate an isolated DuckDB InMemoryLogSink");
    }
    log_manager_.SetLogMode(duckdb::LogMode::LEVEL_ONLY);
    log_manager_.SetLogLevel(duckdb::LogLevel::LOG_DEBUG);
    log_manager_.SetEnableLogging(true);

    auto set_off = inspector_.Query("SET gpu_execution=false");
    if (!set_off || set_off->HasError()) {
      throw std::runtime_error("failed to disable GPU execution on log inspection connection");
    }

    capture_ = std::make_shared<forwarding_capture_sink>(sirius::log::make_duckdb_sink(db_));
    rollback_.attach_capture(capture_);
    sirius::log::set_sink(capture_);

    // Non-sensitive positive controls through Sirius, cuCascade and the real DuckDB bridge.
    SIRIUS_LOG_DEBUG("lake-window-sirius-positive-control");
    SIRIUS_LOG_ERROR("lake-window-sirius-error-control");
    CUCASCADE_LOG_WARN("lake-window-cucascade-positive-control");
  }

  isolated_log_window(isolated_log_window const&)            = delete;
  isolated_log_window& operator=(isolated_log_window const&) = delete;

  struct drained_logs {
    std::vector<captured_log_record> bridge;
    std::vector<std::pair<std::string, std::string>> duckdb_rows;
    std::string duckdb_warn_level;
    std::string duckdb_error_level;
  };

  drained_logs drain_and_verify_controls()
  {
    using L          = sirius::log::level;
    auto const retry = "[cucascade] rest_reactor: retrying b/k after HTTP 503 (attempt 1/4)";
    auto const no_tag =
      "[cucascade] rest_ioctx: 'x' opened with no ETag; its bytes and metadata are cached only "
      "within this open";
    auto const start_txt = std::string(kRouteStartupErrorText);
    auto const reason_txt =
      "[parquet_gpu_ingestible] a read of a declared file of a store failed: lake_object_changed";
    auto br = [](L l, char const* f, std::uint32_t ln, std::string m) {
      return captured_log_record{l, f, ln, std::move(m)};
    };
    for (auto const& [label, r] :
         {std::pair{"wrong-file",
                    br(L::warn, "parquet_scan_core.cpp", kRestReactorDataRetryLine, retry)},
          std::pair{
            "control-retry",
            br(L::warn,
               "rest_reactor.cpp",
               1751,
               "[cucascade] rest_reactor: retrying control request after HTTP 503 (attempt 1/4)")},
          std::pair{"warmup-debug",
                    br(L::debug,
                       "rest_reactor.cpp",
                       1732,
                       "[cucascade] rest_reactor: warm-up exchange to b failed: reset")},
          std::pair{"wrong-line",
                    br(L::warn, "rest_reactor.cpp", kRestReactorDataRetryLine + 1, retry)},
          std::pair{"wrong-level",
                    br(L::error, "rest_reactor.cpp", kRestReactorDataRetryLine, retry)}}) {
      CAPTURE(label);
      CHECK_FALSE(is_cucascade_data_retry_warning(r));
    }
    for (auto const& [label, r] :
         {std::pair{"open-wrong-file",
                    br(L::warn, "sirius_scan_manager.cpp", kRestIoctxOpenTagWarnLine, no_tag)},
          std::pair{"open-wrong-line",
                    br(L::warn, "rest_ioctx.cpp", kRestIoctxOpenTagWarnLine - 1, no_tag)},
          std::pair{"open-wrong-level",
                    br(L::error, "rest_ioctx.cpp", kRestIoctxOpenTagWarnLine, no_tag)},
          std::pair{"open-quoted",
                    br(L::warn,
                       "rest_ioctx.cpp",
                       kRestIoctxOpenTagWarnLine,
                       std::string("quoted ") + no_tag)}}) {
      CAPTURE(label);
      CHECK_FALSE(is_cucascade_open_etag_warning(r, "opened with no ETag"));
    }
    for (auto const& [label, r] :
         {std::pair{"startup-cucascade-prefix",
                    br(L::error, "sirius_scan_manager.cpp", 2595, "[cucascade] " + start_txt)},
          std::pair{"startup-wrong-file", br(L::error, "parquet_scan_core.cpp", 2595, start_txt)},
          std::pair{"startup-zero-line", br(L::error, "sirius_scan_manager.cpp", 0, start_txt)},
          std::pair{"startup-wrong-level",
                    br(L::warn, "sirius_scan_manager.cpp", 2643, start_txt)}}) {
      CAPTURE(label);
      CHECK_FALSE(is_sirius_route_startup_error(r));
    }
    CHECK_FALSE(is_sirius_remote_read_reason_error(
      br(L::error, "sirius_scan_manager.cpp", 274, reason_txt), "lake_object_changed"));
    CHECK_FALSE(is_sirius_remote_read_reason_error(
      br(L::warn, "parquet_scan_core.cpp", 274, reason_txt), "lake_object_changed"));

    struct open_eval_case {
      char const* label;
      char const* file;
      char const* subject;
      bool want_site;
      bool want_id;
      bool want_leak;
    };
    for (auto const& tc :
         {open_eval_case{"with-id", "rest_ioctx.cpp", "mem-bkt-tok/mem-key-tok", true, true, false},
          open_eval_case{"without-id", "rest_ioctx.cpp", "<redacted>", true, false, false},
          open_eval_case{"leaked-val", "rest_ioctx.cpp", "mem-val-tok", true, false, true},
          open_eval_case{"wrong-site",
                         "parquet_scan_core.cpp",
                         "mem-bkt-tok/mem-key-tok",
                         false,
                         false,
                         false}}) {
      CAPTURE(tc.label);
      auto const r = evaluate_open_etag_record(
        {sirius::log::level::warn,
         tc.file,
         kRestIoctxOpenTagWarnLine,
         std::string("[cucascade] rest_ioctx: '") + tc.subject +
           "' opened with a weak ETag; its bytes and metadata are cached only within this open"},
        "opened with a weak ETag",
        "mem-bkt-tok",
        "mem-key-tok",
        "mem-val-tok");
      CHECK(r.site_matched == tc.want_site);
      if (tc.want_site) {
        CHECK(r.identity_observed == tc.want_id);
        CHECK(r.validator_disclosed == tc.want_leak);
      }
    }

    REQUIRE(capture_ != nullptr);
    (void)capture_->flush();
    log_manager_.Flush();
    auto res = inspector_.Query("SELECT log_level, message FROM duckdb_logs");
    REQUIRE(res);
    REQUIRE_FALSE(res->HasError());
    drained_logs out;
    out.bridge = capture_->snapshot();
    for (auto const& row : sirius::test::collect_rows(*res, false)) {
      REQUIRE(row.size() == 2);
      out.duckdb_rows.emplace_back(row[0], row[1]);
    }
    bool sirius_bridge = false, sirius_err_bridge = false, cucascade_bridge = false;
    for (auto const& rec : out.bridge) {
      sirius_bridge |= rec.lvl == sirius::log::level::debug &&
                       rec.message.find("lake-window-sirius-positive-control") != std::string::npos;
      sirius_err_bridge |=
        rec.lvl == sirius::log::level::error &&
        rec.message.find("lake-window-sirius-error-control") != std::string::npos;
      cucascade_bridge |= rec.lvl == sirius::log::level::warn &&
                          rec.message == "[cucascade] lake-window-cucascade-positive-control";
    }
    bool sirius_db = false, sirius_err_db = false, cucascade_db = false;
    for (auto const& [lvl, msg] : out.duckdb_rows) {
      if (msg.find("lake-window-sirius-positive-control") != std::string::npos) sirius_db = true;
      if (msg.find("lake-window-sirius-error-control") != std::string::npos) {
        sirius_err_db          = true;
        out.duckdb_error_level = lvl;
      }
      if (msg.find("[cucascade] lake-window-cucascade-positive-control") != std::string::npos) {
        cucascade_db          = true;
        out.duckdb_warn_level = lvl;
      }
    }
    CHECK(sirius_bridge);
    CHECK(sirius_err_bridge);
    CHECK(cucascade_bridge);
    CHECK(sirius_db);
    CHECK(sirius_err_db);
    CHECK(cucascade_db);
    CHECK_FALSE(out.duckdb_warn_level.empty());
    CHECK_FALSE(out.duckdb_error_level.empty());
    CHECK_FALSE(is_duckdb_cucascade_data_retry_warning(
      out.duckdb_warn_level,
      out.duckdb_warn_level,
      "quoted [rest_reactor.cpp:1603] [cucascade] rest_reactor: retrying b/k after HTTP 503 "
      "(attempt 1/4)"));
    CHECK_FALSE(is_duckdb_cucascade_open_etag_warning(
      out.duckdb_warn_level,
      out.duckdb_warn_level,
      "quoted [rest_ioctx.cpp:384] [cucascade] rest_ioctx: 'x' opened with no ETag; its bytes and "
      "metadata are cached only within this open",
      "opened with no ETag"));
    struct duckdb_startup_case {
      char const* label;
      std::string const& lvl;
      char const* prefix;
      std::uint32_t line_in_msg;
      std::uint32_t want_line;
      bool expected;
    };
    for (auto const& tc :
         {duckdb_startup_case{"2595-ok", out.duckdb_error_level, "", 2595, 2595, true},
          duckdb_startup_case{"2643-ok", out.duckdb_error_level, "", 2643, 2643, true},
          duckdb_startup_case{"mismatch-line", out.duckdb_error_level, "", 2643, 2595, false},
          duckdb_startup_case{"wrong-lvl", out.duckdb_warn_level, "", 2643, 2643, false},
          duckdb_startup_case{"quoted", out.duckdb_error_level, "quoted ", 2643, 2643, false}}) {
      CAPTURE(tc.label);
      auto const msg = std::string(tc.prefix) +
                       "[sirius_scan_manager.cpp:" + std::to_string(tc.line_in_msg) +
                       "] [sirius_scan_manager] REST route failed to start or initialize its cache";
      CHECK(is_duckdb_sirius_route_startup_error(
              tc.lvl, out.duckdb_error_level, msg, tc.want_line) == tc.expected);
    }
    return out;
  }

  // Propagates restoration failures to the test outside noexcept destructor cleanup.
  void finish_and_restore() { rollback_.restore_stepwise(/*propagate_errors=*/true); }

 private:
  log_state_rollback rollback_;
  duckdb::DatabaseInstance& db_;
  duckdb::LogManager& log_manager_;
  duckdb::shared_ptr<duckdb::LogSink> owned_duckdb_sink_;
  duckdb::Connection inspector_;
  std::shared_ptr<forwarding_capture_sink> capture_;
};

void check_absent_in_text(std::string_view text, std::initializer_list<std::string_view> banned)
{
  for (auto needle : banned) {
    if (needle.empty()) continue;
    CAPTURE(needle);
    CHECK(text.find(needle) == std::string_view::npos);
  }
}

struct sensitive_field_bans {
  std::vector<std::string> always_banned;
  std::vector<std::string> object_fields;
};

sensitive_field_bans make_sensitive_bans(peer::server const& srv,
                                         sc::settings const& cfg,
                                         std::initializer_list<std::string> object_fields,
                                         std::initializer_list<std::string> extra_secrets = {})
{
  sensitive_field_bans out;
  out.always_banned = {
    srv.endpoint(),
    srv.authority(),
    cfg.access_key,
    cfg.secret_key,
    cfg.session_token,
    "Authorization",
    "X-Amz-Signature",
    "X-Amz-Credential",
    "X-Amz-Security-Token",
    "X-Amz-Date",
  };
  out.always_banned.insert(out.always_banned.end(), extra_secrets.begin(), extra_secrets.end());
  out.object_fields.assign(object_fields.begin(), object_fields.end());
  return out;
}

bool contains_any_token(std::string_view text, std::vector<std::string> const& tokens) noexcept
{
  for (auto const& tok : tokens) {
    if (!tok.empty() && text.find(tok) != std::string_view::npos) return true;
  }
  return false;
}

void check_always_banned_fields(std::string_view text, sensitive_field_bans const& bans)
{
  for (auto const& needle : bans.always_banned) {
    if (needle.empty()) continue;
    CAPTURE(needle);
    CHECK(text.find(needle) == std::string_view::npos);
  }
}

void check_all_sensitive_fields(std::string_view text, sensitive_field_bans const& bans)
{
  check_always_banned_fields(text, bans);
  for (auto const& needle : bans.object_fields) {
    if (needle.empty()) continue;
    CAPTURE(needle);
    CHECK(text.find(needle) == std::string_view::npos);
  }
}

void check_paired_remote_reason_error(isolated_log_window::drained_logs const& logs,
                                      sensitive_field_bans const& bans,
                                      std::string_view expected_reason,
                                      bool forbid_retry_or_warmup      = false,
                                      std::string_view duckdb_excluded = {})
{
  std::size_t bridge_reason_count = 0;
  std::uint32_t reason_line       = 0;
  for (auto const& rec : logs.bridge) {
    if (forbid_retry_or_warmup) { CHECK_FALSE(is_any_backend_retry_or_warmup_failure(rec)); }
    check_all_sensitive_fields(rec.message, bans);
    if (is_sirius_remote_read_reason_error(rec, expected_reason)) {
      ++bridge_reason_count;
      reason_line = rec.line;
    }
  }
  REQUIRE(bridge_reason_count == 1);
  REQUIRE(reason_line > 0);

  std::size_t duckdb_reason_count = 0;
  for (auto const& [lvl, msg] : logs.duckdb_rows) {
    if (!duckdb_excluded.empty()) { CHECK(msg.find(duckdb_excluded) == std::string::npos); }
    if (forbid_retry_or_warmup) { CHECK_FALSE(is_any_duckdb_retry_or_warmup_failure(msg)); }
    check_all_sensitive_fields(msg, bans);
    if (is_duckdb_sirius_remote_read_reason_error(
          lvl, logs.duckdb_error_level, msg, reason_line, expected_reason)) {
      ++duckdb_reason_count;
    }
  }
  CHECK(duckdb_reason_count == 1);
}

void verify_in_memory_component_ban_controls()
{
  std::vector<std::string> const sample_bans{
    "http://127.0.0.1:45678",
    "127.0.0.1:45678",
    "sample-ak",
    "sample-sk",
    "sample-st",
    "sample-unquoted-tag",
    "Authorization",
    "X-Amz-Signature",
  };
  CHECK(contains_any_token("connect failed to 127.0.0.1:45678", sample_bans));
  CHECK(contains_any_token("query X-Amz-Signature=deadbeef", sample_bans));
  CHECK(contains_any_token("token sample-st rejected", sample_bans));
  CHECK(contains_any_token("validator sample-unquoted-tag mismatch", sample_bans));
  CHECK_FALSE(contains_any_token("[parquet_gpu_ingestible] safe diagnostic", sample_bans));
}

std::pair<std::size_t, std::size_t> parse_strict_explicit_range(std::string_view range_header,
                                                                std::size_t object_bytes)
{
  REQUIRE(object_bytes > 0);
  REQUIRE(range_header.starts_with("bytes="));
  REQUIRE_FALSE(range_header.starts_with("bytes=-"));
  auto const bounds = range_header.substr(6);
  auto const dash   = bounds.find('-');
  REQUIRE(dash != std::string_view::npos);
  REQUIRE(bounds.find('-', dash + 1) == std::string_view::npos);
  REQUIRE(dash > 0);
  REQUIRE(dash + 1 < bounds.size());
  auto const first =
    peer::detail::parse_exact_uint<std::size_t>(bounds.substr(0, dash), "range first byte");
  auto const last =
    peer::detail::parse_exact_uint<std::size_t>(bounds.substr(dash + 1), "range last byte");
  REQUIRE(first <= last);
  REQUIRE(last < object_bytes);
  return {first, last};
}

std::size_t check_valid_open_probe(peer::paired_exchange const& ex,
                                   std::string_view expected_path,
                                   std::string_view expected_tag,
                                   std::size_t expected_object_bytes)
{
  REQUIRE(expected_object_bytes > 0);
  CHECK(ex.kind == "probe");
  CHECK(ex.path == expected_path);
  CHECK(ex.complete);
  CHECK(ex.bytes_exact);
  CHECK_FALSE(ex.disconnected);
  CHECK(ex.error.empty());
  CHECK(ex.object_bytes == expected_object_bytes);
  CHECK(ex.response_tag == expected_tag);
  if (ex.method == "HEAD") {
    CHECK(ex.range.empty());
    CHECK(ex.content_range.empty());
    CHECK(ex.status == 200);
    CHECK(ex.expected_bytes == 0);
    CHECK(ex.sent_bytes == 0);
    CHECK(ex.content_length == expected_object_bytes);
    return expected_object_bytes;
  }
  CHECK(ex.method == "GET");
  REQUIRE(ex.range.starts_with("bytes=-"));
  auto const suffix_req = peer::detail::parse_exact_uint<std::size_t>(
    std::string_view(ex.range).substr(7), "suffix probe length");
  REQUIRE(suffix_req >= 1);
  auto const want_lo =
    suffix_req >= expected_object_bytes ? std::size_t{0} : expected_object_bytes - suffix_req;
  auto const want_hi  = expected_object_bytes - 1;
  auto const want_len = want_hi - want_lo + 1;
  CHECK(ex.status == 206);
  CHECK(ex.expected_bytes == want_len);
  CHECK(ex.content_length == want_len);
  CHECK(ex.sent_bytes == want_len);
  CHECK(ex.content_range == "bytes " + std::to_string(want_lo) + "-" + std::to_string(want_hi) +
                              "/" + std::to_string(expected_object_bytes));
  return want_lo;
}

void check_clean_peer_exchange(peer::paired_exchange const& ex)
{
  CHECK(ex.kind != "get");
  CHECK(ex.kind != "invalid_range");
  CHECK(ex.kind != "unexpected");
  CHECK(ex.kind != "error");
  CHECK(ex.complete);
  CHECK(ex.bytes_exact);
  CHECK_FALSE(ex.disconnected);
  CHECK(ex.error.empty());
}

void finalize_and_check_clean(peer::server& srv)
{
  auto const& snap = srv.finalize();
  for (auto const& ex : snap.exchanges) {
    CHECK(ex.complete);
    CHECK(ex.bytes_exact);
    CHECK_FALSE(ex.disconnected);
  }
}

std::pair<std::size_t, std::size_t> check_valid_206_data_exchange(
  peer::paired_exchange const& ex,
  std::string_view expected_path,
  std::string_view expected_if_match,
  std::string_view expected_object_tag,
  std::string_view expected_response_tag,
  std::size_t expected_object_bytes)
{
  CHECK(ex.method == "GET");
  CHECK(ex.path == expected_path);
  CHECK(ex.status == 206);
  CHECK(ex.if_match == expected_if_match);
  CHECK(ex.object_tag == expected_object_tag);
  CHECK(ex.response_tag == expected_response_tag);
  auto const [req_first, req_last] = parse_strict_explicit_range(ex.range, expected_object_bytes);
  auto const want_len              = req_last - req_first + 1;
  CHECK(ex.object_bytes == expected_object_bytes);
  CHECK(ex.content_length == want_len);
  CHECK(ex.expected_bytes == want_len);
  CHECK(ex.sent_bytes == want_len);
  CHECK(ex.sent_bytes > 0);
  CHECK(ex.content_range == "bytes " + std::to_string(req_first) + "-" + std::to_string(req_last) +
                              "/" + std::to_string(expected_object_bytes));
  return {req_first, req_last};
}

std::uint64_t check_clean_206_control_window(peer::transcript_snapshot const& snap,
                                             std::uint64_t warmup_cut,
                                             std::string_view expected_path,
                                             std::string_view expected_tag,
                                             std::size_t expected_object_bytes)
{
  REQUIRE_FALSE(snap.exchanges.empty());
  bool seen_probe        = false;
  std::size_t count_206s = 0;
  for (auto const& ex : snap.exchanges) {
    check_clean_peer_exchange(ex);
    if (ex.kind == "probe") {
      CHECK(ex.id > warmup_cut);
      (void)check_valid_open_probe(ex, expected_path, expected_tag, expected_object_bytes);
      seen_probe = true;
    } else if (ex.kind == "data") {
      REQUIRE(seen_probe);
      CHECK_FALSE(ex.tag_mutated);
      (void)check_valid_206_data_exchange(
        ex, expected_path, expected_tag, expected_tag, expected_tag, expected_object_bytes);
      ++count_206s;
    } else {
      CHECK(ex.kind == "warmup");
      CHECK(ex.id <= warmup_cut);
    }
  }
  REQUIRE(seen_probe);
  REQUIRE(count_206s >= 1);
  return snap.synced_last_id;
}

void check_post_cut_412_exchange(peer::paired_exchange const& ex,
                                 std::uint64_t probe_id,
                                 std::uint64_t expected_gen,
                                 std::string_view expected_path,
                                 std::string_view expected_if_match,
                                 std::string_view expected_new_tag,
                                 std::size_t expected_object_bytes)
{
  CHECK(ex.generation == expected_gen);
  CHECK(ex.id > probe_id);
  CHECK(ex.method == "GET");
  CHECK(ex.path == expected_path);
  (void)parse_strict_explicit_range(ex.range, expected_object_bytes);
  CHECK(ex.if_match == expected_if_match);
  CHECK(ex.object_tag == expected_new_tag);
  CHECK(ex.response_tag.empty());
  CHECK(ex.content_range.empty());
  CHECK(ex.object_bytes == expected_object_bytes);
  CHECK(ex.content_length == 0);
  CHECK(ex.expected_bytes == 0);
  CHECK(ex.status == 412);
  CHECK(ex.sent_bytes == 0);
}

struct resolved_warmup_pool_shape {
  std::size_t rest_n_reactors      = 0;
  std::size_t rest_max_connections = 0;
  std::size_t expected_warmups     = 0;
};

// Reads the concrete resolved REST reactor and per-reactor connection counts from SiriusContext on
// the test thread (no hard-coded 512 or guess for zero/auto) and persists both factors once.
resolved_warmup_pool_shape resolve_and_record_warmup_pool_shape(duckdb::SiriusContext const& ctx)
{
  auto const& sm = ctx.get_config().get_scan_manager_config();
  REQUIRE(sm.rest_n_reactors > 0);
  REQUIRE(sm.rest.max_connections > 0);
  resolved_warmup_pool_shape const shape{
    .rest_n_reactors      = sm.rest_n_reactors,
    .rest_max_connections = sm.rest.max_connections,
    .expected_warmups     = sm.rest_n_reactors * sm.rest.max_connections,
  };
  REQUIRE(shape.expected_warmups / shape.rest_n_reactors == shape.rest_max_connections);

  static std::once_flag recorded_once;
  std::call_once(recorded_once, [&shape] {
    auto const out_path = peer::transcript_archive_dir() /
                          ("warmup-pool-shape-" + std::to_string(::getpid()) + ".json");
    std::ostringstream js;
    js << "{\"rest_n_reactors\":" << shape.rest_n_reactors
       << ",\"rest_max_connections\":" << shape.rest_max_connections
       << ",\"expected_warmups\":" << shape.expected_warmups << "}\n";
    peer::detail::write_private_file_checked(out_path, js.str());
  });
  return shape;
}

// Holds the first object open of a fresh, otherwise idle single-object REST pool behind a bounded
// completion barrier for that query's asynchronous zero-key LIST warm-ups. Never executes Catch
// assertions on worker threads and restores before_open on every exit.
class scoped_warmup_open_barrier {
 public:
  scoped_warmup_open_barrier(lake::scan_observer& obs,
                             peer::server const& srv,
                             std::string expected_location,
                             std::string expected_bucket_path,
                             std::uint64_t prev_cut_id,
                             std::size_t expected_warmups)
    : obs_(obs),
      previous_before_open_(std::move(obs.before_open)),
      prev_cut_id_(prev_cut_id),
      expected_warmups_(expected_warmups)
  {
    auto const base_snap = srv.snapshot();
    if (base_snap.synced_last_id != prev_cut_id_) {
      obs_.before_open = std::move(previous_before_open_);
      throw std::runtime_error("warmup barrier prev_cut_id mismatch against peer synced_last_id");
    }
    std::size_t prior_warmups = 0;
    for (auto const& ex : base_snap.exchanges) {
      if (ex.kind == "warmup") ++prior_warmups;
    }
    target_total_warmups_ = prior_warmups + expected_warmups_;
    armed_                = true;

    obs_.before_open =
      [this, &srv, loc = std::move(expected_location), bpath = std::move(expected_bucket_path)](
        std::string_view path, std::string_view ep) {
        if (path == loc) {
          auto const call_num = invocations_.fetch_add(1) + 1;
          if (call_num != 1) {
            std::lock_guard lk(mtx_);
            ok_             = false;
            duplicate_seen_ = true;
            if (error_.empty()) {
              error_ = "unexpected multiple before_open calls on single-object warmup barrier";
            }
          } else {
            bool call_ok           = false;
            std::uint64_t call_cut = 0;
            std::string call_error;
            try {
              auto const cut = srv.wait_for_warmups_since(
                prev_cut_id_, expected_warmups_, target_total_warmups_, bpath);
              call_cut = cut.synced_last_id;
              call_ok  = true;
            } catch (std::exception const& e) {
              call_error = e.what();
            } catch (...) {
              call_error = "unknown exception in warmup open barrier";
            }
            std::lock_guard lk(mtx_);
            warmup_cut_id_ = call_cut;
            if (!duplicate_seen_) {
              ok_    = call_ok;
              error_ = std::move(call_error);
            } else {
              ok_ = false;
              if (!call_ok && !call_error.empty()) error_ = std::move(call_error);
            }
          }
        }
        if (previous_before_open_) previous_before_open_(path, ep);
      };
  }

  ~scoped_warmup_open_barrier() noexcept { disarm(); }
  scoped_warmup_open_barrier(scoped_warmup_open_barrier const&)            = delete;
  scoped_warmup_open_barrier& operator=(scoped_warmup_open_barrier const&) = delete;

  void disarm() noexcept
  {
    if (!armed_) return;
    armed_ = false;
    try {
      obs_.before_open = std::move(previous_before_open_);
    } catch (...) {
    }
  }

  std::uint64_t verify_and_disarm()
  {
    disarm();
    std::lock_guard lk(mtx_);
    INFO("warmup open barrier diagnostic: " << error_);
    REQUIRE(invocations_.load() == 1);
    REQUIRE(ok_);
    CHECK(warmup_cut_id_ == prev_cut_id_ + expected_warmups_);
    return warmup_cut_id_;
  }

 private:
  lake::scan_observer& obs_;
  decltype(lake::scan_observer::before_open) previous_before_open_;
  std::uint64_t prev_cut_id_        = 0;
  std::size_t expected_warmups_     = 0;
  std::size_t target_total_warmups_ = 0;
  bool armed_                       = false;
  std::atomic<unsigned> invocations_{0};
  std::mutex mtx_;
  bool ok_                     = false;
  bool duplicate_seen_         = false;
  std::uint64_t warmup_cut_id_ = 0;
  std::string error_;
};

struct route_fixture : fixture {
  std::size_t seen_cursor_ = 0;

  auto store(std::string endpoint, std::string prefix = "s3://lake-peer/")
  {
    sc::settings s;
    s.endpoint     = std::move(endpoint);
    s.region       = "us-east-2";
    s.access_key   = "peer-test-key";
    s.secret_key   = "peer-test-secret";
    s.uri_prefix   = std::move(prefix);
    s.transport    = sc::transport_http;
    s.signing_mode = sc::signing_header;
    return s;
  }
  void bind(std::int64_t id,
            std::vector<lake::data_file> files,
            sc::settings s,
            std::stop_token stop = {})
  {
    std::array entries{s};
    lake::declare_options opts;
    opts.observer = obs;
    opts.stop     = stop;
    opts.stores   = lake::make_store_set(entries);
    std::array batch{lake::declared_scan{id, request(std::move(files))}};
    gens.push_back(lake::declare_scans(*con->context, batch, {}, opts));
  }
  auto start(std::int64_t id)
  {
    return std::async(std::launch::async,
                      [this, id] { return con->Query("SELECT * FROM " + marker(id)); });
  }
  static auto tag(std::string v)
  {
    return lake::object_version{lake::version_kind::strong_etag, std::move(v)};
  }
  void fails(std::string sql, C cls, R reason, P phase)
  {
    seen_cursor_ = seen->snapshot().size();
    fixture::fails(std::move(sql), cls, reason, phase);
    seen_cursor_ = seen->snapshot().size();
  }
  void failed(duckdb::QueryResult& result, C cls, R reason, P phase)
  {
    REQUIRE(result.HasError());
    auto all = seen->snapshot();
    REQUIRE(all.size() == seen_cursor_ + 1);
    CHECK(all.back() == std::make_tuple(cls, reason, phase));
    seen_cursor_ = all.size();
  }
  void check_private_text(duckdb::QueryResult& result,
                          std::initializer_list<std::string_view> literals)
  {
    REQUIRE(result.HasError());
    auto text = result.GetError();
    for (auto literal : literals) {
      if (literal.empty()) continue;
      CAPTURE(literal);
      CHECK(text.find(literal) == text.npos);
    }
  }
};

TEST_CASE_METHOD(route_fixture,
                 "G14: explicit GPU execution honours empty and last-decode cancellation",
                 "[integration][lake_scan]")
{
  auto p     = write("explicit", "SELECT 41::BIGINT a");
  bool empty = GENERATE(false, true);
  std::stop_source stop;
  auto files =
    empty ? std::vector<lake::data_file>{} : std::vector{data(p, std::filesystem::file_size(p))};
  bind(1, files, store("http://127.0.0.1:1"), stop.get_token());
  run_ok("SET gpu_execution=false");
  auto sql =
    "CALL gpu_execution(" +
    sql_literal(std::string(empty ? "SELECT count(*) FROM " : "SELECT * FROM ") + marker(1)) + ")";
  REQUIRE(query(sql) == rows{{empty ? "0" : "41"}});
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  std::atomic<unsigned> hits{0};
  phase_hook_guard reset{*counters};
  counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
    if (!footer && path == p) {
      ++hits;
      stop.request_stop();
    }
  };
  if (empty) stop.request_stop();
  auto r = con->Query(sql);
  failed(*r, C::cancelled, R::lake_cancelled, P::execution);
  CHECK(r->RowCount() == 0);
  CHECK(seen->snapshot().size() == 1);
  CHECK(hits.load() == (empty ? 0 : 1));
  CHECK(obs->cpu_attempts.load() == 0);
}

TEST_CASE_METHOD(route_fixture,
                 "G15: cancelled lake COPY does not finalize its parts",
                 "[integration][lake_scan]")
{
  auto p = write("input", "SELECT 47::BIGINT a");
  std::stop_source stop;
  auto opts = store("http://127.0.0.1:1");
  bind(1, {data(p, std::filesystem::file_size(p))}, opts, stop.get_token());
  bind(2, {}, opts, stop.get_token());
  auto copy = [&](int id, std::string const& dir) {
    return "COPY (SELECT * FROM " + marker(id) + ") TO " + scratch.file_literal(dir) +
           " (FORMAT PARQUET, PER_THREAD_OUTPUT true)";
  };
  REQUIRE(query(copy(1, "control")) == rows{{"1"}});
  REQUIRE(query("SELECT a FROM read_parquet(" + scratch.file_literal("control/*.parquet") + ")") ==
          rows{{"47"}});
  auto target = std::filesystem::path(scratch.file("cancel"));
  std::filesystem::create_directory(target);
  auto keep     = target / "keep";
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  phase_hook_guard reset{*counters};
  int id = 1;
  SECTION("last decode")
  {
    counters->parquet_phase_for_testing = [&](auto const& name, bool footer) {
      if (name == p && !footer) {
        // prepare() requires an empty directory. This file belongs to a different writer.
        std::ofstream(keep) << "foreign";
        stop.request_stop();
      }
    };
  }
  SECTION("already stopped empty export")
  {
    id = 2;
    stop.request_stop();
  }
  auto r = con->Query(copy(id, "cancel"));
  failed(*r, C::cancelled, R::lake_cancelled, P::execution);
  CHECK(r->RowCount() == 0);
  CHECK(obs->cpu_attempts.load() == 0);
  if (id == 1) {
    std::string content;
    std::ifstream(keep) >> content;
    REQUIRE(content == "foreign");
  }
  CHECK(std::distance(std::filesystem::directory_iterator(target), {}) == (id == 1 ? 1 : 0));
  if (id == 1) {
    // Also exercise the pre-existing-file refusal before any decode.
    auto attempts = obs->decodes.load();
    auto occupied = con->Query(copy(1, "cancel"));
    REQUIRE(occupied->HasError());
    CHECK(occupied->GetError().find("not empty") != std::string::npos);
    CHECK(obs->decodes.load() == attempts);
    CHECK(std::filesystem::file_size(keep) == 7);
  }
}

TEST_CASE_METHOD(route_fixture,
                 "G16 G17: a conditional refusal is classified without logging its identity",
                 "[integration][lake_route][s3]")
{
  auto p         = write("log_input", "SELECT range::BIGINT a FROM range(262144)");
  auto& database = duckdb::DatabaseInstance::GetDatabase(*con->context);

  // Establish a caller-owned memory sink with a pre-existing record to prove both forced
  // early-exit unwinding and normal restoration preserve borrowed sinks, configs and queries.
  auto& lm        = database.GetLogManager();
  auto outer_orig = lm.GetConfigAndSink();
  struct restore_outer {
    duckdb::LogManager& lm;
    std::pair<duckdb::LogConfig, duckdb::shared_ptr<duckdb::LogSink>> saved;
    ~restore_outer() noexcept
    {
      try {
        lm.RestoreConfig(saved.first, saved.second);
      } catch (...) {
      }
    }
  } outer_guard{lm, outer_orig};
  lm.SetEnableLogging(false);
  lm.SetLogSink(database, "stdout");
  duckdb::LogConfig borrowed_cfg;
  borrowed_cfg.enabled = true;
  borrowed_cfg.level   = duckdb::LogLevel::LOG_INFO;
  borrowed_cfg.mode    = duckdb::LogMode::LEVEL_ONLY;
  borrowed_cfg.storage = duckdb::LogConfig::IN_MEMORY_STORAGE_NAME;
  lm.SetConfig(database, borrowed_cfg);
  auto borrowed_sink           = lm.GetLogSink();
  auto const saved_sirius_sink = sirius::log::get_sink();
  auto const saved_cuc_sink    = cucascade::log::get_current_sink();
  auto const saved_cuc_lvl     = cucascade::log::get_min_level();
  duckdb::Logger::Get(database).WriteLog(
    "Sirius", duckdb::LogLevel::LOG_INFO, "borrowed-preexisting-marker");
  lm.Flush();

  auto check_borrowed_state = [&] {
    REQUIRE(lm.GetLogSink() == borrowed_sink);
    CHECK(lm.GetConfig().enabled);
    CHECK(lm.GetConfig().level == duckdb::LogLevel::LOG_INFO);
    CHECK(sirius::log::get_sink() == saved_sirius_sink);
    CHECK(cucascade::log::get_current_sink() == saved_cuc_sink);
    CHECK(cucascade::log::get_min_level() == saved_cuc_lvl);
    duckdb::Connection verify_borrowed(database);
    REQUIRE_FALSE(verify_borrowed.Query("SET gpu_execution=false")->HasError());
    auto res = verify_borrowed.Query("SELECT message FROM duckdb_logs");
    REQUIRE(res);
    REQUIRE_FALSE(res->HasError());
    bool found_borrowed = false;
    for (auto const& row : sirius::test::collect_rows(*res, false)) {
      found_borrowed |= row.front().find("borrowed-preexisting-marker") != std::string::npos;
      CHECK(row.front().find("lake-window-sirius-positive-control") == std::string::npos);
      CHECK(row.front().find("forced-early-exit-ephemeral-record") == std::string::npos);
    }
    CHECK(found_borrowed);
  };

  // Forced early-exit unwinding control before Window 1: use a dedicated non-std::exception token
  // so a constructor std::runtime_error cannot masquerade as the deliberate early exit.
  {
    struct forced_early_exit_signal {};
    bool ctor_completed = false;
    bool unwound        = false;
    try {
      isolated_log_window early(database);
      ctor_completed = true;
      SIRIUS_LOG_INFO("forced-early-exit-ephemeral-record");
      throw forced_early_exit_signal{};
    } catch (forced_early_exit_signal const&) {
      unwound = true;
    }
    REQUIRE(ctor_completed);
    REQUIRE(unwound);
    check_borrowed_state();
  }

  verify_in_memory_component_ban_controls();
  auto const sirius_ctx = sirius::test::get_registered_sirius_context(*con);
  REQUIRE(sirius_ctx != nullptr);
  auto const warmup_shape = resolve_and_record_warmup_pool_shape(*sirius_ctx);

  // Window 1: immediate conditional 412 with zero retry and strict all-record canary inspection.
  {
    observer_callbacks_guard obs_guard{*obs};
    std::string bucket = "bucket-g16-canary", key = "key-g16-canary", old_tag = "\"tag-g16-old\"",
                fresh_tag  = "\"tag-g16-new\"";
    auto const bucket_path = "/" + bucket;
    auto const obj_path    = bucket_path + "/" + key;
    auto const path        = "s3://" + bucket + "/" + key;
    peer::server server(p, old_tag, obj_path);
    auto f          = data(path, std::filesystem::file_size(p));
    f.version       = tag(old_tag);
    auto cfg        = store(server.endpoint(), "s3://" + bucket + "/");
    auto const bans = make_sensitive_bans(
      server, cfg, {path, bucket, key}, {old_tag, fresh_tag, "tag-g16-old", "tag-g16-new"});
    bind(1, {f}, cfg);
    auto sql = "SELECT sum(a) FROM " + marker(1);
    // Follow-on GPU query after forced early-exit log restoration; order its fresh pool warm-ups
    // before object open and capture its completed ID cut before the 412 run.
    std::uint64_t ctrl_warmup_cut = 0;
    {
      scoped_warmup_open_barrier ctrl_warm(
        *obs, server, path, bucket_path, 0, warmup_shape.expected_warmups);
      REQUIRE(query(sql) == rows{{"34359607296"}});
      ctrl_warmup_cut = ctrl_warm.verify_and_disarm();
    }
    auto const after_control_id = server.max_completed_id();
    REQUIRE(after_control_id > ctrl_warmup_cut);

    std::mutex cb_mtx;
    std::vector<std::uint64_t> verified, a2_reads;
    std::uint64_t gen_412    = 0;
    obs->after_verified_open = [&](auto loc, auto handle) {
      if (loc == path) {
        std::lock_guard lk(cb_mtx);
        verified.push_back(handle);
      }
    };
    obs->before_conditional_read = [&](auto loc, auto handle) {
      if (loc == path) {
        std::lock_guard lk(cb_mtx);
        a2_reads.push_back(handle);
        server.publish(p, fresh_tag);
        gen_412 = server.generation();
      }
    };

    isolated_log_window window(database);
    auto index                     = static_cast<size_t>(late::object_changed);
    auto before_stats              = sirius_ctx->get_transparent_execution_stats();
    std::uint64_t query_warmup_cut = 0;
    duckdb::unique_ptr<duckdb::QueryResult> r;
    {
      scoped_warmup_open_barrier warm_412(
        *obs, server, path, bucket_path, after_control_id, warmup_shape.expected_warmups);
      r                = con->Query(sql);
      query_warmup_cut = warm_412.verify_and_disarm();
    }
    obs->after_verified_open     = {};
    obs->before_conditional_read = {};

    failed(*r, C::failed, R::lake_object_changed, P::execution);
    CHECK(r->RowCount() == 0);
    CHECK(obs->cpu_attempts.load() == 0);
    check_all_sensitive_fields(r->GetError(), bans);
    {
      std::lock_guard lk(cb_mtx);
      REQUIRE(verified.size() == 1);
      CHECK(a2_reads == verified);
      REQUIRE(gen_412 > 1);
    }

    auto const snap = server.snapshot();
    CHECK(snap.synced_last_id > query_warmup_cut);
    CHECK_FALSE(snap.metadata_json.empty());
    CHECK(std::filesystem::exists(snap.archived_meta));
    CHECK(std::filesystem::exists(snap.archived_events));
    bool seen_fresh_probe        = false;
    std::uint64_t query_probe_id = 0;
    std::size_t count_412        = 0;
    for (auto const& ex : snap.exchanges) {
      CHECK(ex.status != 503);
      check_clean_peer_exchange(ex);
      if (ex.id <= after_control_id) continue;
      if (ex.kind == "probe") {
        CHECK(ex.id > query_warmup_cut);
        CHECK(ex.generation < gen_412);
        (void)check_valid_open_probe(ex, obj_path, old_tag, f.size);
        seen_fresh_probe = true;
        query_probe_id   = ex.id;
      } else if (ex.kind == "data") {
        REQUIRE(seen_fresh_probe);
        check_post_cut_412_exchange(
          ex, query_probe_id, gen_412, obj_path, old_tag, fresh_tag, f.size);
        ++count_412;
      } else {
        CHECK(ex.kind == "warmup");
        CHECK(ex.id <= query_warmup_cut);
      }
    }
    REQUIRE(seen_fresh_probe);
    CHECK(query_probe_id > query_warmup_cut);
    REQUIRE(count_412 >= 1);

    auto after_stats = sirius_ctx->get_transparent_execution_stats();
    CHECK(after_stats.late_failures[index] == before_stats.late_failures[index] + 1);
    CHECK(after_stats.late_replays == before_stats.late_replays);

    auto logs = window.drain_and_verify_controls();
    check_paired_remote_reason_error(
      logs, bans, "lake_object_changed", true, "borrowed-preexisting-marker");
    window.finish_and_restore();
    (void)server.finalize();
  }

  check_borrowed_state();

  // Window 2: isolated one-shot 503 -> 206 conditional data retry on a fresh object and context.
  {
    observer_callbacks_guard obs_guard{*obs};
    std::string bucket = "bucket-g16-retry-canary", key = "key-g16-retry-canary",
                vtag       = "\"tag-g16-retry-v1\"";
    auto const bucket_path = "/" + bucket;
    auto const obj_path    = bucket_path + "/" + key;
    auto const path        = "s3://" + bucket + "/" + key;
    peer::server server(p, vtag, obj_path);
    auto f            = data(path, std::filesystem::file_size(p));
    f.version         = tag(vtag);
    auto cfg          = store(server.endpoint(), "s3://" + bucket + "/");
    cfg.access_key    = "ak-g16-retry-canary";
    cfg.secret_key    = "sk-g16-retry-canary";
    cfg.session_token = "st-g16-retry-canary";
    auto const bans =
      make_sensitive_bans(server, cfg, {path, bucket, key}, {vtag, "tag-g16-retry-v1"});

    std::mutex cb_mtx;
    std::vector<std::uint64_t> verified, a2_reads;
    std::uint64_t gen_retry  = 0;
    obs->after_verified_open = [&](auto loc, auto handle) {
      if (loc == path) {
        std::lock_guard lk(cb_mtx);
        verified.push_back(handle);
      }
    };
    obs->before_conditional_read = [&](auto loc, auto handle) {
      if (loc == path) {
        std::lock_guard lk(cb_mtx);
        a2_reads.push_back(handle);
        server.publish_retry_once(p, vtag);
        gen_retry = server.generation();
      }
    };
    bind(2, {f}, cfg);
    auto before_failures = seen->snapshot().size();
    scoped_backend_observation retry_receipt(
      "G16_RETRY_503", "rest_reactor.cpp:" + std::to_string(kRestReactorDataRetryLine));
    isolated_log_window window(database);
    std::uint64_t retry_warmup_cut = 0;
    {
      scoped_warmup_open_barrier warm_retry(
        *obs, server, path, bucket_path, 0, warmup_shape.expected_warmups);
      CHECK(query("SELECT sum(a) FROM " + marker(2)) == rows{{"34359607296"}});
      retry_warmup_cut = warm_retry.verify_and_disarm();
    }
    obs->after_verified_open     = {};
    obs->before_conditional_read = {};
    CHECK(seen->snapshot().size() == before_failures);
    CHECK(obs->cpu_attempts.load() == 0);

    // Drain and persist the backend observation receipt before fatal REQUIRE assertions can abort.
    auto logs                    = window.drain_and_verify_controls();
    std::size_t retry_warns      = 0;
    bool retry_identity_observed = false;
    for (auto const& rec : logs.bridge) {
      if (is_cucascade_data_retry_warning(rec)) {
        check_always_banned_fields(rec.message, bans);
        ++retry_warns;
        retry_identity_observed |= rec.message.find(bucket) != std::string::npos ||
                                   rec.message.find(key) != std::string::npos;
      } else {
        CHECK_FALSE(is_any_backend_retry_or_warmup_failure(rec));
        check_all_sensitive_fields(rec.message, bans);
      }
    }
    retry_receipt.complete(retry_warns, retry_identity_observed);

    {
      std::lock_guard lk(cb_mtx);
      REQUIRE(verified.size() == 1);
      CHECK(a2_reads == verified);
      REQUIRE(gen_retry > 1);
    }

    auto const snap              = server.snapshot();
    bool seen_open_probe         = false;
    std::uint64_t open_probe_id  = 0;
    std::uint64_t open_probe_gen = 0;
    std::size_t open_probe_first = 0;
    std::vector<std::pair<peer::paired_exchange, std::size_t>> data_503s;
    std::vector<peer::paired_exchange> gen_data_206s;
    for (auto const& ex : snap.exchanges) {
      CHECK(ex.status != 412);
      check_clean_peer_exchange(ex);
      if (ex.kind == "probe") {
        CHECK(ex.id > retry_warmup_cut);
        CHECK(ex.generation + 1 == gen_retry);
        open_probe_first = check_valid_open_probe(ex, obj_path, vtag, f.size);
        seen_open_probe  = true;
        open_probe_id    = ex.id;
        open_probe_gen   = ex.generation;
      } else if (ex.kind != "data") {
        CHECK(ex.kind == "warmup");
        CHECK(ex.id <= retry_warmup_cut);
        CHECK(ex.status == 200);
      } else {
        REQUIRE(seen_open_probe);
        CHECK(ex.generation == gen_retry);
        CHECK(ex.generation == open_probe_gen + 1);
        CHECK(ex.id > open_probe_id);
        if (ex.status == 503) {
          CHECK(ex.method == "GET");
          CHECK(ex.path == obj_path);
          CHECK(ex.if_match == vtag);
          CHECK(ex.object_tag == vtag);
          CHECK(ex.object_bytes == f.size);
          auto const [req_first, req_last] = parse_strict_explicit_range(ex.range, f.size);
          (void)req_last;
          CHECK(ex.response_tag.empty());
          CHECK(ex.content_range.empty());
          CHECK(ex.content_length == 0);
          CHECK(ex.sent_bytes == 0);
          CHECK(ex.expected_bytes == 0);
          data_503s.emplace_back(ex, req_first);
        } else {
          CHECK_FALSE(ex.tag_mutated);
          (void)check_valid_206_data_exchange(ex, obj_path, vtag, vtag, vtag, f.size);
          gen_data_206s.push_back(ex);
        }
      }
    }
    REQUIRE(seen_open_probe);
    CHECK(open_probe_id > retry_warmup_cut);
    REQUIRE(data_503s.size() == 1);
    auto const& [e503, e503_first] = data_503s.front();
    CHECK(e503_first < open_probe_first);
    std::size_t matching_retry_206 = 0;
    for (auto const& e206 : gen_data_206s) {
      if (e206.path == e503.path && e206.range == e503.range && e206.if_match == e503.if_match &&
          e206.generation == e503.generation) {
        CHECK(e206.id > e503.id);
        ++matching_retry_206;
      }
    }
    REQUIRE(matching_retry_206 == 1);

    REQUIRE(retry_warns == 1);
    std::size_t duckdb_retry_warns = 0;
    for (auto const& [lvl, msg] : logs.duckdb_rows) {
      if (is_duckdb_cucascade_data_retry_warning(lvl, logs.duckdb_warn_level, msg)) {
        check_always_banned_fields(msg, bans);
        ++duckdb_retry_warns;
      } else {
        CHECK_FALSE(is_any_duckdb_retry_or_warmup_failure(msg));
        check_all_sensitive_fields(msg, bans);
      }
    }
    CHECK(duckdb_retry_warns == 1);
    window.finish_and_restore();

    {
      scoped_warmup_open_barrier followon_warm(
        *obs, server, path, bucket_path, snap.synced_last_id, warmup_shape.expected_warmups);
      CHECK(query("SELECT sum(a) FROM " + marker(2)) == rows{{"34359607296"}});
      (void)followon_warm.verify_and_disarm();
    }
    finalize_and_check_clean(server);
  }

  check_borrowed_state();
}

TEST_CASE("G17: a replaced failure carries its engine classification or inherits the fallback",
          "[lake_route]")
{
  using namespace sirius::transparent;
  static_assert(static_cast<std::size_t>(late::cancelled) ==
                static_cast<std::size_t>(late::allocation_failure) + 1);
  static_assert(late_failure_cause_count == static_cast<std::size_t>(late::cancelled) + 1);
  duckdb::SiriusContext::transparent_execution_stats stats_check{};
  CHECK(stats_check.late_failures.size() == late_failure_cause_count);
  CHECK(stats_check.late_replays.size() == late_failure_cause_count);

  auto error = [](std::optional<late> cause) {
    return std::make_exception_ptr(scan::declared_read_error(R::lake_io, "fixed", cause));
  };
  for (auto fb : {late::other, late::resource, late::oom_exhausted}) {
    CAPTURE(static_cast<unsigned>(fb));
    CHECK(typed_late_failure_cause(error(late::reader_io)) == late::reader_io);
    REQUIRE(typed_failure_cause(error(late::reader_io)).has_value());
    CHECK(typed_failure_cause(error(late::reader_io))->cause == late::reader_io);
    CHECK(classify_failure(error(late::reader_io), fb).cause == late::reader_io);

    CHECK_FALSE(typed_late_failure_cause(error({})));
    CHECK_FALSE(typed_failure_cause(error({})));
    CHECK(classify_failure(error({}), fb).cause == fb);
  }
  CHECK_FALSE(typed_late_failure_cause(std::make_exception_ptr(std::runtime_error("untyped"))));
  CHECK_FALSE(typed_failure_cause(std::make_exception_ptr(std::runtime_error("untyped"))));
  CHECK(classify_failure(std::make_exception_ptr(std::runtime_error("untyped"))).cause ==
        late::other);

  // Unmarked host and RMM allocations map to allocation_failure except under explicit
  // oom_exhausted.
  for (auto const& raw : {std::make_exception_ptr(std::bad_alloc{}),
                          std::make_exception_ptr(rmm::bad_alloc("unmarked-rmm")),
                          std::make_exception_ptr(rmm::out_of_memory("unmarked-oom"))}) {
    CHECK_FALSE(typed_late_failure_cause(raw));
    CHECK_FALSE(typed_failure_cause(raw));
    CHECK(classify_failure(raw).cause == late::allocation_failure);
    CHECK(classify_failure(raw, late::resource).cause == late::allocation_failure);
    CHECK(classify_failure(raw, late::oom_exhausted).cause == late::oom_exhausted);
  }

  // Catch real remote_allocation-marked RMM signals from the production rethrow_io_context_failure
  // boundary rather than fabricating markers in the test.
  scan::prepare_remote_read_errors();
  auto capture_routed = [](std::exception_ptr in) -> std::exception_ptr {
    scan::declared_read d;
    std::string const ep = "http://127.0.0.1:9";
    d.endpoints          = {ep};
    d.report             = std::make_shared<lake::statement_report>();
    try {
      scan::rethrow_io_context_failure(d, true, std::move(in));
    } catch (...) {
      return std::current_exception();
    }
    return {};
  };

  for (auto const& routed_rmm :
       {capture_routed(std::make_exception_ptr(rmm::bad_alloc("canary-class-rmm"))),
        capture_routed(std::make_exception_ptr(rmm::out_of_memory("canary-class-oom"))),
        capture_routed(std::make_exception_ptr(
          sirius::memory::host_staging_out_of_memory("canary-class-staging")))}) {
    REQUIRE(routed_rmm != nullptr);
    try {
      std::rethrow_exception(routed_rmm);
    } catch (std::bad_alloc const& e) {
      CHECK(dynamic_cast<scan::remote_allocation const*>(&e) != nullptr);
    }
    CHECK_FALSE(typed_late_failure_cause(routed_rmm));
    CHECK_FALSE(typed_failure_cause(routed_rmm));
    for (auto fb : {late::other, late::resource, late::oom_exhausted}) {
      auto classified = classify_failure(routed_rmm, fb);
      CHECK(classified.cause == fb);
      CHECK(classified.detail.find("canary-class-") == std::string::npos);
    }
  }

  // Safe fatal-status decoding from synthetic RMM text before replacement.
  auto fatal_in = std::make_exception_ptr(rmm::bad_alloc(
    "CUDA error (failed to allocate 64 bytes) at: f.cu:1: cudaErrorIllegalAddress illegal "
    "s3://canary-fatal-bucket/canary-fatal-key"));
  REQUIRE(sirius::fatal_device_status(fatal_in) == cudaErrorIllegalAddress);
  auto fatal_out = capture_routed(fatal_in);
  REQUIRE(fatal_out != nullptr);
  REQUIRE(sirius::fatal_device_status(fatal_out) == cudaErrorIllegalAddress);
  try {
    std::rethrow_exception(fatal_out);
    FAIL("expected cuda_status_error");
  } catch (cucascade::cuda_status_error const& e) {
    CHECK(e.error_code() == cudaErrorIllegalAddress);
    check_absent_in_text(e.what(), {"canary-fatal-bucket", "canary-fatal-key"});
  }

  {
    sirius::test::scratch_dir startup_dir{"lake_peer_startup"};
    auto const dummy_file = startup_dir.file("dummy.bin");
    {
      std::ofstream out(dummy_file, std::ios::binary);
      out << "ok";
    }
    auto check_reaped = [](pid_t pid) {
      REQUIRE(pid > 0);
      errno             = 0;
      auto const waited = ::waitpid(pid, nullptr, WNOHANG);
      int const err     = errno;
      CHECK(waited == -1);
      CHECK(err == ECHILD);
    };

    struct neg_startup {
      char const* label;
      char const* snippet;
      int timeout_ms;
      char const* err_substr;
      void (*hook)();
    };
    unsigned sub_idx = 0;
    for (auto const& tc :
         {neg_startup{
            "nonnumeric",
            "import sys,time;sys.stdout.write('abc\\n');sys.stdout.flush();time.sleep(30)",
            2000,
            "non-digit character in peer port",
            nullptr},
          neg_startup{"uint-overflow",
                      "import sys,time;sys.stdout.write('99999999999999999999\\n');"
                      "sys.stdout.flush();time.sleep(30)",
                      2000,
                      "invalid or overflowing peer port",
                      nullptr},
          neg_startup{"port-range",
                      "import sys,time;sys.stdout.write('70000\\n');sys.stdout.flush();"
                      "time.sleep(30)",
                      2000,
                      "invalid TCP port",
                      nullptr},
          neg_startup{"early-exit",
                      "import sys;sys.exit(0)",
                      2000,
                      "closed stdout before announcing its port",
                      nullptr},
          neg_startup{"timeout",
                      "import time;time.sleep(30)",
                      100,
                      "timed out before announcing its port",
                      nullptr},
          neg_startup{"post-port-throw", "", 10000, nullptr, +[] { throw std::bad_alloc{}; }}}) {
      CAPTURE(tc.label);
      pid_t spawned = -1;
      peer::server::startup_test_options opts{
        startup_dir.path() / ("neg-" + std::to_string(++sub_idx)),
        sub_idx,
        tc.timeout_ms,
        tc.snippet,
        tc.hook,
        &spawned};
      if (tc.hook != nullptr) {
        REQUIRE_THROWS_AS(peer::server(dummy_file, "\"t\"", opts), std::bad_alloc);
      } else {
        bool threw = false;
        try {
          peer::server bad_srv(dummy_file, "\"t\"", opts);
          (void)bad_srv;
        } catch (std::runtime_error const& e) {
          threw = true;
          CHECK(std::string_view{e.what()}.find(tc.err_substr) != std::string_view::npos);
        }
        CHECK(threw);
      }
      check_reaped(spawned);
      CHECK_FALSE(std::filesystem::exists(opts.archive_prefix.string() + ".final.json"));
    }

    pid_t ok_pid = -1;
    peer::server::startup_test_options ok_opts{
      startup_dir.path() / "normal-control", 91, 10000, {}, nullptr, &ok_pid};
    peer::server ok_srv(dummy_file, "\"t\"", ok_opts);
    REQUIRE(ok_pid > 0);
    CHECK(ok_srv.probes() == 0);
    CHECK(ok_srv.finalize().exchanges.empty());
    check_reaped(ok_pid);
    CHECK(std::filesystem::exists(ok_opts.archive_prefix.string() + ".final.json"));
  }
}

TEST_CASE_METHOD(route_fixture,
                 "G17: the engine records remote physical and descriptor failures",
                 "[integration][lake_route][s3]")
{
  auto p                         = write("physical", "SELECT 53::BIGINT a");
  std::string const g17_bucket   = "bkt-g17-phys-canary";
  std::string const g17_key      = "leaf-g17-phys-canary";
  std::string const g17_obj_path = "/" + g17_bucket + "/" + g17_key;
  std::string const g17_uri      = "s3://" + g17_bucket + "/" + g17_key;
  std::string const g17_val_raw  = "etag-g17-phys-canary";
  std::string const g17_val      = "\"" + g17_val_raw + "\"";
  peer::server server(p, g17_val, g17_obj_path);
  auto base_cfg          = store(server.endpoint(), "s3://" + g17_bucket + "/");
  base_cfg.access_key    = "ak-g17-phys-canary";
  base_cfg.secret_key    = "sk-g17-phys-canary";
  base_cfg.session_token = "st-g17-phys-canary";

  // Verify the actual G17 ban set accepts required safe Sirius/executor diagnostics while catching
  // every individual URI, bucket, bare key, validator, authority, credential and signature token.
  {
    auto const g17_probe_bans = make_sensitive_bans(
      server,
      base_cfg,
      {g17_uri, g17_bucket, g17_key},
      {g17_val, g17_val_raw, "\"old-canary\"", "\"new-canary\"", "old-canary", "new-canary"});
    std::vector<std::string> all_g17_tokens = g17_probe_bans.always_banned;
    all_g17_tokens.insert(all_g17_tokens.end(),
                          g17_probe_bans.object_fields.begin(),
                          g17_probe_bans.object_fields.end());
    CHECK_FALSE(contains_any_token(
      "[parquet_gpu_ingestible] a read of a declared file of a store failed: lake_object_changed",
      all_g17_tokens));
    CHECK_FALSE(contains_any_token(
      "[parquet_gpu_ingestible] a read of a declared file of a store failed: lake_executor",
      all_g17_tokens));
    CHECK_FALSE(
      contains_any_token("[parquet_gpu_ingestible] a read of a declared file of a store failed: "
                         "lake_physical_encoding",
                         all_g17_tokens));
    CHECK_FALSE(contains_any_token(
      "GPU Pipeline Executor: reschedule (retry 1/1) for task 1: declared read out of memory",
      all_g17_tokens));
    CHECK_FALSE(contains_any_token(
      "GPU pipeline task exceeded maximum retry limit (1): declared read out of memory",
      all_g17_tokens));
    for (auto const& leak : {g17_uri,
                             g17_bucket,
                             g17_key,
                             g17_val,
                             g17_val_raw,
                             server.endpoint(),
                             server.authority(),
                             base_cfg.access_key,
                             base_cfg.secret_key,
                             base_cfg.session_token,
                             std::string("Authorization"),
                             std::string("X-Amz-Signature")}) {
      CAPTURE(leak);
      CHECK(contains_any_token("diagnostic prefix " + leak + " suffix", all_g17_tokens));
    }
  }

  bind(1, {data(g17_uri, std::filesystem::file_size(p))}, base_cfg);
  auto sql = "SELECT * FROM " + marker(1);
  REQUIRE(query(sql) == rows{{"53"}});
  auto ctx      = sirius::test::get_registered_sirius_context(*con);
  auto counters = ctx->physical_counters();
  auto& db      = duckdb::DatabaseInstance::GetDatabase(*con->context);

  SECTION("remote physical and descriptor failures")
  {
    bool descriptor = GENERATE(false, true);
    auto const bans =
      make_sensitive_bans(server, base_cfg, {g17_uri, g17_bucket, g17_key}, {g17_val, g17_val_raw});
    phase_hook_guard reset{*counters};
    auto index      = static_cast<size_t>(descriptor ? late::reader_io : late::physical_input);
    auto before     = ctx->get_transparent_execution_stats();
    auto mismatches = counters->descriptor_mismatches.load();
    counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
      if (!footer || path != g17_uri) return;
      if (descriptor) throw cucascade::io::descriptor_mismatch_error(g17_uri);
      throw scan::unsupported_physical_input(
        0, g17_uri, scan::verdict_reason::parquet_encrypted, g17_uri);
    };
    auto r = con->Query(sql);
    failed(*r, C::failed, descriptor ? R::lake_executor : R::lake_physical_encoding, P::execution);
    check_all_sensitive_fields(r->GetError(), bans);
    auto after = ctx->get_transparent_execution_stats();
    CHECK(after.late_failures[index] == before.late_failures[index] + 1);
    CHECK(after.late_replays[index] == before.late_replays[index]);
    CHECK(counters->descriptor_mismatches.load() == mismatches + descriptor);
  }

  SECTION("non-OOM RMM footer failure is not retried or mislabelled as host allocation")
  {
    std::string const canary = "rmm-footer-canary-token";
    auto const bans          = make_sensitive_bans(
      server, base_cfg, {g17_uri, g17_bucket, g17_key}, {canary, g17_val, g17_val_raw});
    std::atomic<unsigned> attempts{0};
    {
      isolated_log_window window(db);
      scoped_sirius_setting const retry_limit(
        *con, "sirius_test_gpu_task_retry_limit", std::uint64_t{1});
      scoped_sirius_setting const retry_backoff(
        *con, "sirius_test_gpu_task_retry_backoff_ms", std::uint64_t{0});
      phase_hook_guard reset{*counters};
      counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
        if (footer && path == g17_uri) {
          ++attempts;
          throw rmm::bad_alloc(canary + " " + g17_uri);
        }
      };
      auto before = ctx->get_transparent_execution_stats();
      auto r      = con->Query(sql);
      failed(*r, C::failed, R::lake_executor, P::execution);
      CHECK(r->RowCount() == 0);
      CHECK(attempts.load() == 1);
      CHECK(obs->cpu_attempts.load() == 0);
      check_all_sensitive_fields(r->GetError(), bans);
      auto after = ctx->get_transparent_execution_stats();
      CHECK(after.late_failures[static_cast<size_t>(late::other)] ==
            before.late_failures[static_cast<size_t>(late::other)] + 1);
      CHECK(after.late_failures[static_cast<size_t>(late::allocation_failure)] ==
            before.late_failures[static_cast<size_t>(late::allocation_failure)]);
      CHECK(after.late_failures[static_cast<size_t>(late::oom_exhausted)] ==
            before.late_failures[static_cast<size_t>(late::oom_exhausted)]);
      CHECK(after.late_replays == before.late_replays);
      auto logs = window.drain_and_verify_controls();
      for (auto const& rec : logs.bridge) {
        check_all_sensitive_fields(rec.message, bans);
      }
      for (auto const& [lvl, msg] : logs.duckdb_rows) {
        (void)lvl;
        check_all_sensitive_fields(msg, bans);
        CHECK(msg.find("GPU Pipeline Executor: reschedule") == std::string::npos);
        CHECK(msg.find("exceeded 1 retries") == std::string::npos);
      }
      window.finish_and_restore();
    }
    CHECK(query(sql) == rows{{"53"}});
  }

  SECTION("decode OOM retries once cleanly and reports oom_exhausted when both attempts fail")
  {
    // Sub-check 1: one decode OOM followed by a clean retry returns 53 once without a terminal
    // failure report, while emitting one safe reschedule warning.
    {
      std::string const canary = "rmm-decode-once-canary";
      auto const bans          = make_sensitive_bans(
        server, base_cfg, {g17_uri, g17_bucket, g17_key}, {canary, g17_val, g17_val_raw});
      std::atomic<unsigned> attempts{0};
      isolated_log_window window(db);
      scoped_sirius_setting const retry_limit(
        *con, "sirius_test_gpu_task_retry_limit", std::uint64_t{1});
      scoped_sirius_setting const retry_backoff(
        *con, "sirius_test_gpu_task_retry_backoff_ms", std::uint64_t{0});
      phase_hook_guard reset{*counters};
      counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
        if (!footer && path == g17_uri && ++attempts == 1) {
          throw rmm::out_of_memory(canary + " " + g17_uri);
        }
      };
      auto before          = ctx->get_transparent_execution_stats();
      auto before_failures = seen->snapshot().size();
      CHECK(query(sql) == rows{{"53"}});
      CHECK(attempts.load() == 2);
      CHECK(seen->snapshot().size() == before_failures);
      CHECK(obs->cpu_attempts.load() == 0);
      auto after = ctx->get_transparent_execution_stats();
      CHECK(after.late_failures == before.late_failures);
      CHECK(after.late_replays == before.late_replays);
      auto logs             = window.drain_and_verify_controls();
      std::size_t resched   = 0;
      std::size_t exhausted = 0;
      for (auto const& rec : logs.bridge) {
        check_all_sensitive_fields(rec.message, bans);
      }
      for (auto const& [lvl, msg] : logs.duckdb_rows) {
        (void)lvl;
        check_all_sensitive_fields(msg, bans);
        if (msg.find("GPU Pipeline Executor: reschedule (retry 1/1)") != std::string::npos) {
          ++resched;
        }
        if (msg.find("exceeded 1 retries") != std::string::npos) ++exhausted;
      }
      CHECK(resched == 1);
      CHECK(exhausted == 0);
      window.finish_and_restore();
    }

    // Sub-check 2: two decode OOMs exhaust the retry limit -> safe reschedule + exhaustion logs,
    // one lake_executor report, and oom_exhausted +1.
    {
      std::string const canary = "rmm-decode-twice-canary";
      auto const bans          = make_sensitive_bans(
        server, base_cfg, {g17_uri, g17_bucket, g17_key}, {canary, g17_val, g17_val_raw});
      std::atomic<unsigned> attempts{0};
      isolated_log_window window(db);
      scoped_sirius_setting const retry_limit(
        *con, "sirius_test_gpu_task_retry_limit", std::uint64_t{1});
      scoped_sirius_setting const retry_backoff(
        *con, "sirius_test_gpu_task_retry_backoff_ms", std::uint64_t{0});
      phase_hook_guard reset{*counters};
      counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
        if (!footer && path == g17_uri) {
          ++attempts;
          throw rmm::out_of_memory(canary + " " + g17_uri);
        }
      };
      auto before = ctx->get_transparent_execution_stats();
      auto r      = con->Query(sql);
      failed(*r, C::failed, R::lake_executor, P::execution);
      CHECK(r->RowCount() == 0);
      CHECK(attempts.load() == 2);
      CHECK(obs->cpu_attempts.load() == 0);
      check_all_sensitive_fields(r->GetError(), bans);
      CHECK(r->GetError().find("GPU pipeline task exceeded maximum retry limit (1)") !=
            std::string::npos);
      auto after = ctx->get_transparent_execution_stats();
      CHECK(after.late_failures[static_cast<size_t>(late::oom_exhausted)] ==
            before.late_failures[static_cast<size_t>(late::oom_exhausted)] + 1);
      CHECK(after.late_failures[static_cast<size_t>(late::allocation_failure)] ==
            before.late_failures[static_cast<size_t>(late::allocation_failure)]);
      CHECK(after.late_replays == before.late_replays);
      auto logs             = window.drain_and_verify_controls();
      std::size_t resched   = 0;
      std::size_t exhausted = 0;
      for (auto const& rec : logs.bridge) {
        check_all_sensitive_fields(rec.message, bans);
      }
      for (auto const& [lvl, msg] : logs.duckdb_rows) {
        (void)lvl;
        check_all_sensitive_fields(msg, bans);
        if (msg.find("GPU Pipeline Executor: reschedule (retry 1/1)") != std::string::npos) {
          ++resched;
        }
        if (msg.find("exceeded 1 retries") != std::string::npos) ++exhausted;
      }
      CHECK(resched == 1);
      CHECK(exhausted == 1);
      window.finish_and_restore();
    }

    CHECK(query(sql) == rows{{"53"}});
  }

  SECTION("source failure recorded before a late caller stop survives as the single report")
  {
    std::stop_source late_stop;
    auto const stop_bans = make_sensitive_bans(
      server,
      base_cfg,
      {g17_uri, g17_bucket, g17_key},
      {g17_val, g17_val_raw, "\"old-canary\"", "\"new-canary\"", "old-canary", "new-canary"});
    bind(2, {data(g17_uri, std::filesystem::file_size(p))}, base_cfg, late_stop.get_token());

    // Trigger late_stop.request_stop() deterministically right after report_remote_failure notes
    // lake_object_changed on statement_report (when it emits its safe error log, before unwinding
    // reaches statement-end check_statement_stop).
    struct stop_on_source_error_sink final : sirius::log::sink {
      std::shared_ptr<sirius::log::sink> next;
      std::stop_source* stop;
      std::atomic<unsigned> triggered{0};
      void set_level(sirius::log::level lvl) override { next->set_level(lvl); }
      [[nodiscard]] std::optional<sirius::log::level> min_accepted_level() const override
      {
        return next->min_accepted_level();
      }
      [[nodiscard]] bool should_log(sirius::log::level lvl) const override
      {
        return lvl == sirius::log::level::error || next->should_log(lvl);
      }
      void log(sirius::log::level lvl,
               std::source_location const& loc,
               std::string_view msg) override
      {
        if (msg.find("store failed: lake_object_changed") != std::string_view::npos) {
          ++triggered;
          stop->request_stop();
        }
        next->log(lvl, loc, msg);
      }
      bool flush() override { return next->flush(); }
    };

    auto const pre_sirius = sirius::log::get_sink();
    auto const pre_cuc    = cucascade::log::get_current_sink();
    auto const pre_lvl    = cucascade::log::get_min_level();
    auto const pre_duckdb = db.GetLogManager().GetConfigAndSink();
    {
      isolated_log_window window(db);
      auto prev_sink  = sirius::log::get_sink();
      auto hook_sink  = std::make_shared<stop_on_source_error_sink>();
      hook_sink->next = prev_sink;
      hook_sink->stop = &late_stop;
      struct detach_hook_sink {
        std::shared_ptr<sirius::log::sink> prev;
        bool armed = true;
        void detach_once() noexcept
        {
          if (!armed) return;
          armed = false;
          try {
            sirius::log::set_sink(prev);
          } catch (...) {
          }
        }
        ~detach_hook_sink() noexcept { detach_once(); }
      } hook_guard{prev_sink};
      sirius::log::set_sink(hook_sink);

      phase_hook_guard reset{*counters};
      counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
        if (footer && path == g17_uri) {
          throw cucascade::io::object_changed_error(g17_uri, "\"old-canary\"", "\"new-canary\"");
        }
      };

      auto r = con->Query("SELECT * FROM " + marker(2));
      hook_guard.detach_once();
      CHECK(hook_sink->triggered.load() == 1);
      CHECK(late_stop.stop_requested());
      failed(*r, C::failed, R::lake_object_changed, P::execution);
      CHECK(r->RowCount() == 0);
      CHECK(obs->cpu_attempts.load() == 0);
      check_all_sensitive_fields(r->GetError(), stop_bans);
      auto logs                       = window.drain_and_verify_controls();
      std::size_t bridge_reason_count = 0;
      std::uint32_t reason_line       = 0;
      for (auto const& rec : logs.bridge) {
        check_all_sensitive_fields(rec.message, stop_bans);
        if (is_sirius_remote_read_reason_error(rec, "lake_object_changed")) {
          ++bridge_reason_count;
          reason_line = rec.line;
        }
      }
      REQUIRE(bridge_reason_count == 1);
      REQUIRE(reason_line > 0);
      std::size_t duckdb_reason_count = 0;
      for (auto const& [lvl, msg] : logs.duckdb_rows) {
        check_all_sensitive_fields(msg, stop_bans);
        if (is_duckdb_sirius_remote_read_reason_error(
              lvl, logs.duckdb_error_level, msg, reason_line, "lake_object_changed")) {
          ++duckdb_reason_count;
        }
      }
      CHECK(duckdb_reason_count == 1);
      window.finish_and_restore();
    }
    // Verify pre-window Sirius, cuCascade and DuckDB logging state after all guards have exited.
    CHECK(sirius::log::get_sink() == pre_sirius);
    CHECK(cucascade::log::get_current_sink() == pre_cuc);
    CHECK(cucascade::log::get_min_level() == pre_lvl);
    CHECK(db.GetLogManager().GetLogSink() == pre_duckdb.second);
    CHECK(db.GetLogManager().GetConfig().enabled == pre_duckdb.first.enabled);
    CHECK(db.GetLogManager().GetConfig().storage == pre_duckdb.first.storage);
    CHECK(query(sql) == rows{{"53"}});
  }

  SECTION("local-only vs mixed local and remote declarations distinguish split boundaries")
  {
    auto const local_path = write("mixed_local", "SELECT 10::BIGINT a");
    auto const lf         = local(local_path);
    auto const rf         = data(g17_uri, std::filesystem::file_size(p));
    auto const cfg        = base_cfg;

    struct decoded_batch_witness {
      bool has_filter = false;
      uint64_t rows   = 0;
      std::vector<std::string> slices;
    };
    std::vector<std::string> expected_mixed_multiset{local_path, g17_uri};
    std::sort(expected_mixed_multiset.begin(), expected_mixed_multiset.end());

    // Local-only control: neither metadata nor decode routes through leave_remote_read, so local
    // exception detail remains visible while statement_report records one lake_executor failure.
    bind(3, {lf}, cfg);
    CHECK(sirius::test::collect_rows(*ok("SELECT a FROM " + marker(3)), false) == rows{{"10"}});
    {
      std::atomic<unsigned> injected{0};
      phase_hook_guard reset{*counters};
      counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
        if (!footer && path == local_path) {
          ++injected;
          throw std::runtime_error("local-only-decode-detail");
        }
      };
      auto r = con->Query("SELECT a FROM " + marker(3));
      REQUIRE(injected.load() == 1);
      failed(*r, C::failed, R::lake_executor, P::execution);
      CHECK(r->GetError().find("local-only-decode-detail") != std::string::npos);
      CHECK(obs->cpu_attempts.load() == 0);
    }

    // Scope partial-batch residence off on this quiescent manager so mixed coalescing is
    // completely deterministic and independent of wall-clock latency; compare slice membership as
    // a two-element multiset rather than assuming metadata completion order.
    bind(4, {lf, rf}, cfg);
    {
      scoped_quiescent_no_partial_batch no_partial(ctx->get_scan_manager());

      {
        std::mutex split_mtx;
        std::map<std::thread::id, std::vector<std::string>> pending_slices;
        std::vector<decoded_batch_witness> batches;
        phase_hook_guard reset_phase{*counters};
        filter_hook_guard reset_filter{*counters};
        counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
          if (!footer) {
            std::lock_guard lk(split_mtx);
            pending_slices[std::this_thread::get_id()].push_back(path);
          }
        };
        counters->parquet_filter_for_testing = [&](bool has_filter, uint64_t rows_out) {
          std::lock_guard lk(split_mtx);
          auto it = pending_slices.find(std::this_thread::get_id());
          std::vector<std::string> slices;
          if (it != pending_slices.end()) {
            slices = std::move(it->second);
            pending_slices.erase(it);
          }
          batches.push_back({has_filter, rows_out, std::move(slices)});
        };
        auto const opens_before = obs->open_attempts.load();
        auto const stats_before = obs->stat_attempts.load();
        CHECK(sirius::test::collect_rows(*ok("SELECT a FROM " + marker(4) + " ORDER BY a"),
                                         false) == rows{{"10"}, {"53"}});
        CHECK(obs->open_attempts.load() == opens_before + 2);
        CHECK(obs->stat_attempts.load() == stats_before + 1);
        CHECK(obs->cpu_attempts.load() == 0);
        std::lock_guard lk(split_mtx);
        CHECK(pending_slices.empty());
        REQUIRE(batches.size() == 1);
        CHECK_FALSE(batches.front().has_filter);
        CHECK(batches.front().rows == 2);
        auto sorted_slices = batches.front().slices;
        std::sort(sorted_slices.begin(), sorted_slices.end());
        CHECK(sorted_slices == expected_mixed_multiset);
      }

      // Per-file metadata stage (core:1583-1626): local entry stays local, remote entry sanitizes.
      {
        std::atomic<unsigned> injected{0};
        phase_hook_guard reset{*counters};
        counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
          if (footer && path == local_path) {
            ++injected;
            throw std::runtime_error("mixed-local-footer-detail");
          }
        };
        auto r = con->Query("SELECT a FROM " + marker(4));
        REQUIRE(injected.load() == 1);
        failed(*r, C::failed, R::lake_executor, P::execution);
        CHECK(r->GetError().find("mixed-local-footer-detail") != std::string::npos);
      }
      {
        std::atomic<unsigned> injected{0};
        auto const footer_bans =
          make_sensitive_bans(server,
                              cfg,
                              {g17_uri, g17_bucket, g17_key},
                              {g17_val, g17_val_raw, "mixed-remote-footer-canary"});
        isolated_log_window window(db);
        phase_hook_guard reset{*counters};
        counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
          if (footer && path == g17_uri) {
            ++injected;
            throw std::runtime_error("mixed-remote-footer-canary " + g17_uri);
          }
        };
        auto r = con->Query("SELECT a FROM " + marker(4));
        REQUIRE(injected.load() == 1);
        failed(*r, C::failed, R::lake_executor, P::execution);
        check_all_sensitive_fields(r->GetError(), footer_bans);
        auto logs = window.drain_and_verify_controls();
        for (auto const& rec : logs.bridge) {
          check_all_sensitive_fields(rec.message, footer_bans);
        }
        for (auto const& [lvl, msg] : logs.duckdb_rows) {
          (void)lvl;
          check_all_sensitive_fields(msg, footer_bans);
        }
        window.finish_and_restore();
      }

      // Separated splits in the SAME mixed declaration under scan_task_batch_size=1: prove the two
      // 1-row files emit distinct single-file splits, then fail only the verified local-only split
      // and show its local error detail is preserved (split.slices has no remote file at
      // core:3204).
      {
        scoped_sirius_setting const tiny_batch(*con, "scan_task_batch_size", std::uint64_t{1});
        {
          std::mutex split_mtx;
          std::map<std::thread::id, std::vector<std::string>> pending_slices;
          std::vector<decoded_batch_witness> separated_batches;
          phase_hook_guard reset_phase{*counters};
          filter_hook_guard reset_filter{*counters};
          counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
            if (!footer) {
              std::lock_guard lk(split_mtx);
              pending_slices[std::this_thread::get_id()].push_back(path);
            }
          };
          counters->parquet_filter_for_testing = [&](bool has_filter, uint64_t rows_out) {
            std::lock_guard lk(split_mtx);
            auto it = pending_slices.find(std::this_thread::get_id());
            std::vector<std::string> slices;
            if (it != pending_slices.end()) {
              slices = std::move(it->second);
              pending_slices.erase(it);
            }
            separated_batches.push_back({has_filter, rows_out, std::move(slices)});
          };
          CHECK(sirius::test::collect_rows(*ok("SELECT a FROM " + marker(4) + " ORDER BY a"),
                                           false) == rows{{"10"}, {"53"}});
          std::lock_guard lk(split_mtx);
          CHECK(pending_slices.empty());
          REQUIRE(separated_batches.size() == 2);
          std::vector<std::vector<std::string>> slice_sets;
          for (auto const& b : separated_batches) {
            CHECK_FALSE(b.has_filter);
            CHECK(b.rows == 1);
            slice_sets.push_back(b.slices);
          }
          std::sort(slice_sets.begin(), slice_sets.end());
          std::vector<std::vector<std::string>> expected_sets{{local_path}, {g17_uri}};
          std::sort(expected_sets.begin(), expected_sets.end());
          CHECK(slice_sets == expected_sets);
        }
        {
          std::mutex split_mtx;
          std::map<std::thread::id, std::vector<std::string>> pending_slices;
          std::atomic<unsigned> local_split_injected{0};
          phase_hook_guard reset_phase{*counters};
          filter_hook_guard reset_filter{*counters};
          counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
            if (!footer) {
              std::lock_guard lk(split_mtx);
              pending_slices[std::this_thread::get_id()].push_back(path);
            }
          };
          counters->parquet_filter_for_testing = [&](bool has_filter, uint64_t rows_out) {
            std::vector<std::string> slices;
            {
              std::lock_guard lk(split_mtx);
              auto it = pending_slices.find(std::this_thread::get_id());
              if (it != pending_slices.end()) {
                slices = std::move(it->second);
                pending_slices.erase(it);
              }
            }
            if (!has_filter && rows_out == 1 && slices == std::vector<std::string>{local_path}) {
              ++local_split_injected;
              throw std::runtime_error("separated-local-slice-detail");
            }
          };
          auto r = con->Query("SELECT a FROM " + marker(4));
          REQUIRE(local_split_injected.load() == 1);
          failed(*r, C::failed, R::lake_executor, P::execution);
          CHECK(r->GetError().find("separated-local-slice-detail") != std::string::npos);
          CHECK(obs->cpu_attempts.load() == 0);
        }
      }

      // Proven deterministic 2-row mixed split decode failure (core:3203-3208,3566-3578): observe
      // the two-member multiset on the unfiltered 2-row batch inside parquet_filter_for_testing,
      // inject once regardless of slice completion order, and verify leave_remote_read redaction.
      {
        std::mutex split_mtx;
        std::map<std::thread::id, std::vector<std::string>> pending_slices;
        std::vector<decoded_batch_witness> observed_before_throw;
        std::atomic<unsigned> mixed_split_injected{0};
        auto const mixed_bans =
          make_sensitive_bans(server,
                              cfg,
                              {g17_uri, g17_bucket, g17_key},
                              {g17_val, g17_val_raw, "mixed-split-decode-canary"});
        isolated_log_window window(db);
        phase_hook_guard reset_phase{*counters};
        filter_hook_guard reset_filter{*counters};
        counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
          if (!footer) {
            std::lock_guard lk(split_mtx);
            pending_slices[std::this_thread::get_id()].push_back(path);
          }
        };
        counters->parquet_filter_for_testing = [&](bool has_filter, uint64_t rows_out) {
          std::vector<std::string> slices;
          {
            std::lock_guard lk(split_mtx);
            auto it = pending_slices.find(std::this_thread::get_id());
            if (it != pending_slices.end()) {
              slices = std::move(it->second);
              pending_slices.erase(it);
            }
            observed_before_throw.push_back({has_filter, rows_out, slices});
          }
          auto sorted = slices;
          std::sort(sorted.begin(), sorted.end());
          if (!has_filter && rows_out == 2 && sorted == expected_mixed_multiset) {
            ++mixed_split_injected;
            throw std::runtime_error("mixed-split-decode-canary " + g17_uri);
          }
        };
        auto r = con->Query("SELECT a FROM " + marker(4));
        REQUIRE(mixed_split_injected.load() == 1);
        {
          std::lock_guard lk(split_mtx);
          REQUIRE(observed_before_throw.size() == 1);
          CHECK_FALSE(observed_before_throw.front().has_filter);
          CHECK(observed_before_throw.front().rows == 2);
          auto sorted = observed_before_throw.front().slices;
          std::sort(sorted.begin(), sorted.end());
          CHECK(sorted == expected_mixed_multiset);
        }
        failed(*r, C::failed, R::lake_executor, P::execution);
        CHECK(obs->cpu_attempts.load() == 0);
        check_all_sensitive_fields(r->GetError(), mixed_bans);
        auto logs = window.drain_and_verify_controls();
        for (auto const& rec : logs.bridge) {
          check_all_sensitive_fields(rec.message, mixed_bans);
        }
        for (auto const& [lvl, msg] : logs.duckdb_rows) {
          (void)lvl;
          check_all_sensitive_fields(msg, mixed_bans);
        }
        window.finish_and_restore();
      }

      no_partial.restore();
    }

    // Drain and healthy mixed recovery after restoring partial_batch policy.
    CHECK(sirius::test::collect_rows(*ok("SELECT a FROM " + marker(4) + " ORDER BY a"), false) ==
          rows{{"10"}, {"53"}});
  }
  (void)server.finalize();
}

TEST_CASE_METHOD(route_fixture,
                 "G19: losing diagnostic storage preserves a remote object change",
                 "[.][lake_allocation_witness][integration]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  using sirius::transparent::classify_failure;
  using sirius::transparent::typed_late_failure_cause;
  REQUIRE(fault::available());
  REQUIRE(fault::supports_minimum());
  auto error    = cucascade::io::object_changed_error(std::string(8192, 'x'), "\"old\"", "\"new\"");
  auto original = std::make_exception_ptr(error);
  auto bytes    = std::string_view(error.what()).size();
  {
    fault no_new(fault::every_allocation_scope, 1);
    auto cause = typed_late_failure_cause(original);
    auto calls = no_new.stop();
    CHECK(calls == 0);
    REQUIRE(cause == late::object_changed);
  }
  {
    fault no_detail(fault::every_allocation_scope, 1);
    no_detail.at_least(bytes);
    auto classified = classify_failure(original, late::other);
    (void)no_detail.stop();
    REQUIRE(no_detail.fired());
    CHECK(classified.cause == late::object_changed);
    CHECK(classified.detail.empty());
    CHECK(typed_late_failure_cause(original) == late::object_changed);
  }

  // Refuse the detail copy of a preconstructed long host allocation diagnostic: retain empty
  // detail and the selected allocation_failure / oom_exhausted cause.
  {
    struct long_bad_alloc final : std::bad_alloc {
      explicit long_bad_alloc(std::string text) : msg(std::move(text)) {}
      char const* what() const noexcept override { return msg.c_str(); }
      std::string msg;
    };
    std::string const alloc_msg(8192, 'a');
    std::exception_ptr alloc_ptr;
    try {
      throw long_bad_alloc(alloc_msg);
    } catch (long_bad_alloc const&) {
      alloc_ptr = std::current_exception();
    }
    REQUIRE(alloc_ptr != nullptr);
    for (auto [fb, expected] : {std::pair{late::other, late::allocation_failure},
                                std::pair{late::oom_exhausted, late::oom_exhausted}}) {
      fault no_detail(fault::every_allocation_scope, 1);
      no_detail.at_least(alloc_msg.size());
      auto classified = classify_failure(alloc_ptr, fb);
      (void)no_detail.stop();
      REQUIRE(no_detail.fired());
      CHECK(classified.cause == expected);
      CHECK(classified.detail.empty());
    }
  }

  // Prepare plain remote signals before faulting, capture actual escapes without copying
  // exceptions, stop and snapshot the all-allocation fault BEFORE any Catch macro or string
  // formatting runs, then check types, safe text and OOM hints.
  {
    scan::prepare_remote_read_errors();
    auto capture_by_throw = [](auto&& thrower) -> std::exception_ptr {
      try {
        thrower();
      } catch (...) {
        return std::current_exception();
      }
      return {};
    };
    auto const fake_pool = reinterpret_cast<cudaMemPool_t>(static_cast<std::uintptr_t>(0x1));
    auto plain_oom       = capture_by_throw(
      [] { throw rmm::out_of_memory("canary-detail-oom " + std::string(4096, 'q')); });
    auto cuc_oom     = capture_by_throw([&] {
      throw cucascade::memory::cucascade_out_of_memory(
        "gpu reservation exceeded",
        cucascade::memory::MemoryError::LIMIT_EXCEEDED,
        131072,
        524288,
        fake_pool);
    });
    auto staging_oom = capture_by_throw([&] {
      throw sirius::memory::host_staging_out_of_memory("canary-detail-staging " +
                                                       std::string(4096, 's'));
    });

    scan::declared_read d;
    std::string const ep = "http://127.0.0.1:9";
    d.endpoints          = {ep};
    d.report             = std::make_shared<lake::statement_report>();

    std::exception_ptr escaped_plain;
    std::exception_ptr escaped_cuc;
    std::exception_ptr escaped_staging;
    std::size_t allocs_under_pressure = 0;
    bool pressure_fired               = false;
    {
      fault pressure(fault::every_allocation_scope, 1);
      try {
        scan::rethrow_io_context_failure(d, true, plain_oom);
      } catch (...) {
        escaped_plain = std::current_exception();
      }
      try {
        scan::rethrow_io_context_failure(d, true, cuc_oom);
      } catch (...) {
        escaped_cuc = std::current_exception();
      }
      try {
        scan::rethrow_io_context_failure(d, true, staging_oom);
      } catch (...) {
        escaped_staging = std::current_exception();
      }
      allocs_under_pressure = pressure.stop();
      pressure_fired        = pressure.fired();
    }

    CHECK(allocs_under_pressure == 0);
    CHECK_FALSE(pressure_fired);
    REQUIRE(escaped_plain != nullptr);
    REQUIRE(escaped_cuc != nullptr);
    REQUIRE(escaped_staging != nullptr);

    try {
      std::rethrow_exception(escaped_plain);
      FAIL("expected plain OOM signal");
    } catch (rmm::out_of_memory const& e) {
      CHECK(dynamic_cast<scan::remote_allocation const*>(&e) != nullptr);
      CHECK(std::string_view{e.what()}.find("canary-detail-oom") == std::string_view::npos);
    }
    try {
      std::rethrow_exception(escaped_cuc);
      FAIL("expected cucascade_out_of_memory");
    } catch (cucascade::memory::cucascade_out_of_memory const& e) {
      CHECK(static_cast<int>(e.error_kind) ==
            static_cast<int>(cucascade::memory::MemoryError::LIMIT_EXCEEDED));
      CHECK(e.requested_bytes == 131072);
      CHECK(e.global_usage == 524288);
      CHECK(e.pool_handle == fake_pool);
    }
    try {
      std::rethrow_exception(escaped_staging);
      FAIL("expected host_staging_out_of_memory");
    } catch (sirius::memory::host_staging_out_of_memory const& e) {
      CHECK(dynamic_cast<scan::remote_allocation const*>(&e) != nullptr);
      CHECK(dynamic_cast<cucascade::memory::cucascade_out_of_memory const*>(&e) == nullptr);
      CHECK(std::string_view{e.what()}.find("canary-detail-staging") == std::string_view::npos);
    }
  }

  auto p = write("classification", "SELECT 67::BIGINT a");
  peer::server server(p, "\"v\"");
  bind(1, {data(uri, std::filesystem::file_size(p))}, store(server.endpoint()));
  auto sql = "SELECT * FROM " + marker(1);
  REQUIRE(query(sql) == rows{{"67"}});

  // The fixed read path never copies the long text. Give its best-effort log a buffer
  // of that size so the worker's armed fault actually fires before the failure leaves.
  static thread_local std::optional<fault> worker_fault;
  struct diagnostic_sink : sirius::log::sink {
    explicit diagnostic_sink(size_t bytes) : bytes(bytes) {}
    size_t bytes;
    std::atomic<unsigned> recorded{0}, refused{0};
    void set_level(sirius::log::level) override {}
    bool should_log(sirius::log::level level) const override
    {
      return level == sirius::log::level::error;
    }
    bool flush() override { return false; }
    void log(sirius::log::level, std::source_location const&, std::string_view message) override
    {
      if (!message.ends_with("store failed: lake_object_changed")) return;
      try {
        std::string buffer;
        buffer.reserve(bytes);
        buffer.assign(message);
        ++recorded;
      } catch (std::bad_alloc const&) {
        if (worker_fault && worker_fault->fired()) ++refused;
        worker_fault.reset();
        throw;
      }
      worker_fault.reset();
    }
  };
  std::unique_lock serialize_log(log_capture_mutex());
  struct restore_sink {
    std::shared_ptr<sirius::log::sink> old        = sirius::log::get_sink();
    std::shared_ptr<cucascade::log::sink> old_cuc = cucascade::log::get_current_sink();
    cucascade::log::level old_cuc_lvl             = cucascade::log::get_min_level();
    ~restore_sink()
    {
      try {
        sirius::log::set_sink(old);
      } catch (...) {
      }
      try {
        if (old_cuc) {
          (void)cucascade::log::set_sink(old_cuc, old_cuc_lvl);
        } else {
          (void)cucascade::log::clear_sink();
          cucascade::log::set_min_level(old_cuc_lvl);
        }
      } catch (...) {
      }
    }
  } restore;
  auto sink = std::make_shared<diagnostic_sink>(bytes);
  sirius::log::set_sink(sink);
  auto ctx      = sirius::test::get_registered_sirius_context(*con);
  auto counters = ctx->physical_counters();
  phase_hook_guard reset{*counters};
  for (bool inject : {false, true}) {
    CAPTURE(inject);
    counters->parquet_phase_for_testing = [&, inject](auto const& path, bool footer) {
      if (!footer || path != uri) return;
      if (inject) {
        worker_fault.emplace(fault::every_allocation_scope, 1);
        worker_fault->at_least(bytes);
      }
      std::rethrow_exception(original);
    };
    auto before = ctx->get_transparent_execution_stats().late_failures;
    auto r      = con->Query(sql);
    failed(*r, C::failed, R::lake_object_changed, P::execution);
    auto after   = ctx->get_transparent_execution_stats().late_failures;
    auto changed = static_cast<size_t>(late::object_changed),
         other   = static_cast<size_t>(late::other);
    CHECK(after[changed] == before[changed] + 1);
    CHECK(after[other] == before[other]);
    CHECK(sink->recorded.load() == 1);
    CHECK(sink->refused.load() == static_cast<unsigned>(inject));
  }
  (void)server.finalize();
}

TEST_CASE_METHOD(route_fixture,
                 "R02 R06 R12: warm endpoints keep separate settings for one URI",
                 "[lake_route][s3][integration]")
{
  observer_callbacks_guard obs_guard{*obs};
  auto a = write("a", "SELECT 111::BIGINT a"), b = write("b", "SELECT 222::BIGINT a"),
       c = write("c_sql", "SELECT 333::BIGINT a");
  REQUIRE(std::filesystem::file_size(a) == std::filesystem::file_size(b));
  REQUIRE(std::filesystem::file_size(a) == std::filesystem::file_size(c));
  peer::server left(a, "\"stable\""), right(b, "\"stable\""), sql_peer(c, "\"stable\"");
  auto f = data(uri, std::filesystem::file_size(a));
  std::mutex mutex;
  std::vector<std::string> opens, attempts;
  obs->before_open = [&](auto, auto endpoint) {
    std::lock_guard lock(mutex);
    opens.emplace_back(endpoint);
  };
  obs->on_factory_request = [&](auto endpoint) {
    std::lock_guard lock(mutex);
    attempts.emplace_back(endpoint);
  };
  auto rr = request({f});
  std::array refs{rr.get()};
  std::array single{store(left.endpoint())};
  try {
    (void)lake::bind_routes(refs, lake::make_store_set(single), {.http = false}, obs.get());
    FAIL("unavailable HTTP route bound");
  } catch (lake::lake_scan_error const& e) {
    CHECK(e.reason() == R::lake_route_unavailable);
    CHECK(e.phase() == P::validation);
    CHECK(e.cls() == C::unsupported);
  }
  REQUIRE(obs->factory_requests.load() == 0);
  REQUIRE(obs->open_attempts.load() == 0);
  REQUIRE(left.probes() == 0);
  REQUIRE(right.probes() == 0);
  for (auto id : {1, 2, 3, 4}) {
    bool first    = id % 2;
    auto endpoint = first ? left.endpoint() : right.endpoint();
    bind(id, {f}, store(endpoint));
    std::size_t prev, prev_attempts;
    {
      std::lock_guard lock(mutex);
      prev          = opens.size();
      prev_attempts = attempts.size();
    }
    auto& selected = first ? left : right;
    auto& other    = first ? right : left;
    auto probes = selected.probes(), other_probes = other.probes();
    CHECK(query("SELECT * FROM " + marker(id)) == rows{{first ? "111" : "222"}});
    CHECK(selected.probes() > probes);
    CHECK(other.probes() == other_probes);
    std::lock_guard lock(mutex);
    REQUIRE(opens.size() > prev);
    for (auto i = prev; i < opens.size(); ++i)
      CHECK(opens[i] == endpoint);
    REQUIRE(attempts.size() > prev_attempts);
    for (auto i = prev_attempts; i < attempts.size(); ++i)
      CHECK(attempts[i] == endpoint);
  }
  {
    std::lock_guard lock(mutex);
    CHECK_FALSE(attempts.empty());
    CHECK(attempts.size() == obs->factory_requests.load());
    CHECK(obs->open_attempts.load() >= 4);
  }

  // CACHE arm: separate the two ordinary SQL reads on sql_peer (333 cold miss, then 333 repeat hit
  // on the actual SQL endpoint), keep the SQL context warm, and run one four-way UNION ALL over two
  // retained lake store_sets (two distinct IDs per owner) proving one miss + one true canonical
  // metadata hit per owner with zero new SQL-peer object traffic.
  auto sirius_ctx = sirius::test::get_registered_sirius_context(*con);
  auto counters   = sirius_ctx->physical_counters();
  REQUIRE(counters != nullptr);
  REQUIRE(counters->track_units.load());

  std::string const secret_name = "warm_sql_" + scratch.path().filename().string();
  struct drop_secret {
    duckdb::Connection& con;
    std::string name;
    ~drop_secret() { (void)con.Query("DROP SECRET IF EXISTS " + name); }
  } secret_guard{*con, secret_name};
  run_ok("CREATE SECRET " + secret_name +
         " (TYPE SIRIUS_S3, SCOPE 's3://lake-peer/', KEY_ID 'sql-key', SECRET 'sql-secret', "
         "REGION 'us-east-2', ENDPOINT " +
         sql_literal(sql_peer.endpoint()) + ", USE_SSL false)");

  {
    std::mutex sql_mtx;
    std::vector<bool> sql_hits;
    std::vector<std::string> installed_paths;
    metadata_hook_guard reset_meta{*counters};
    struct s3_install_hook_guard {
      scan::physical_check_counters& c;
      decltype(c.s3_config_installed_for_testing) previous =
        std::move(c.s3_config_installed_for_testing);
      ~s3_install_hook_guard() { c.s3_config_installed_for_testing = std::move(previous); }
    } reset_s3_install{*counters};
    counters->parquet_metadata_for_testing = [&](std::string const& path, bool hit) {
      if (path == uri) {
        std::lock_guard lk(sql_mtx);
        sql_hits.push_back(hit);
      }
    };
    counters->s3_config_installed_for_testing = [&](std::string const& path) {
      std::lock_guard lk(sql_mtx);
      installed_paths.push_back(path);
    };

    auto const left_before_sql  = left.probes();
    auto const right_before_sql = right.probes();
    REQUIRE(sql_peer.probes() == 0);
    CHECK(query("SELECT * FROM read_parquet('s3://lake-peer/object')") == rows{{"333"}});
    auto const sql_ctx = sirius_ctx->get_scan_manager().io_ctx_for(uri);
    REQUIRE(sql_ctx != nullptr);
    auto const sql_snap_first = sql_peer.snapshot();
    bool saw_sql_probe        = false;
    for (auto const& ex : sql_snap_first.exchanges) {
      if (ex.kind == "probe" && ex.path == "/lake-peer/object") {
        CHECK(ex.complete);
        CHECK_FALSE(ex.disconnected);
        saw_sql_probe = true;
      }
    }
    CHECK(saw_sql_probe);
    CHECK(sql_peer.endpoint() != left.endpoint());
    CHECK(sql_peer.endpoint() != right.endpoint());
    CHECK(left.probes() == left_before_sql);
    CHECK(right.probes() == right_before_sql);
    {
      std::lock_guard lk(sql_mtx);
      CHECK_FALSE(installed_paths.empty());
      REQUIRE(sql_hits == std::vector<bool>{false});
      sql_hits.clear();
    }

    CHECK(query("SELECT * FROM read_parquet('s3://lake-peer/object')") == rows{{"333"}});
    CHECK(sirius_ctx->get_scan_manager().io_ctx_for(uri) == sql_ctx);
    CHECK(left.probes() == left_before_sql);
    CHECK(right.probes() == right_before_sql);
    {
      std::lock_guard lk(sql_mtx);
      REQUIRE(sql_hits == std::vector<bool>{true});
    }
  }

  auto const sql_snap_before   = sql_peer.snapshot();
  auto const left_probes_base  = left.probes();
  auto const right_probes_base = right.probes();

  auto versioned_f    = f;
  versioned_f.version = tag("\"stable\"");
  std::array left_entry{store(left.endpoint())};
  std::array right_entry{store(right.endpoint())};
  auto const left_set  = lake::make_store_set(left_entry);
  auto const right_set = lake::make_store_set(right_entry);
  REQUIRE(left_set->io_config_of(0) != right_set->io_config_of(0));

  auto left_obs        = std::make_shared<lake::scan_observer>();
  auto right_obs       = std::make_shared<lake::scan_observer>();
  left_obs->on_failure = right_obs->on_failure = obs->on_failure;
  observer_callbacks_guard left_cb_guard{*left_obs};
  observer_callbacks_guard right_cb_guard{*right_obs};

  struct active_ticket {
    int owner            = -1;
    std::uint64_t handle = 0;
  };
  std::mutex cache_mtx;
  std::condition_variable cache_cv;
  bool leader_elected[2]{false, false};
  bool leader_published[2]{false, false};
  bool cache_aborted = false;
  bool ticket_error  = false;
  std::map<std::thread::id, active_ticket> active_by_thread;
  std::vector<std::uint64_t> handles_by_owner[2];
  std::vector<std::pair<std::uint64_t, bool>> metadata_by_owner[2];
  std::vector<std::string> selected_by_owner[2];

  struct abort_cache_waiters {
    std::mutex& mtx;
    std::condition_variable& cv;
    bool& aborted;
    ~abort_cache_waiters()
    {
      std::lock_guard lk(mtx);
      aborted = true;
      cv.notify_all();
    }
  } abort_guard{cache_mtx, cache_cv, cache_aborted};

  auto install_owner_callbacks =
    [&](int owner, std::shared_ptr<lake::scan_observer> const& o, std::string const& expected_ep) {
      o->before_open = [&, owner, expected_ep](auto loc, auto backend_ep) {
        if (loc != uri) return;
        std::unique_lock lk(cache_mtx);
        selected_by_owner[owner].emplace_back(backend_ep);
        if (backend_ep != expected_ep) {
          ticket_error  = true;
          cache_aborted = true;
          cache_cv.notify_all();
          return;
        }
        if (!leader_elected[owner]) {
          leader_elected[owner] = true;
          return;
        }
        if (!cache_cv.wait_for(lk, std::chrono::seconds(15), [&] {
              return leader_published[owner] || cache_aborted;
            })) {
          cache_aborted = true;
          cache_cv.notify_all();
          throw std::runtime_error("timed out waiting for owner leader metadata publication");
        }
      };
      o->after_verified_open = [&, owner](auto loc, auto handle) {
        if (loc != uri) return;
        std::lock_guard lk(cache_mtx);
        handles_by_owner[owner].push_back(handle);
        auto const tid = std::this_thread::get_id();
        if (!active_by_thread.emplace(tid, active_ticket{owner, handle}).second) {
          ticket_error  = true;
          cache_aborted = true;
          cache_cv.notify_all();
        }
      };
    };
  install_owner_callbacks(0, left_obs, left.endpoint());
  install_owner_callbacks(1, right_obs, right.endpoint());

  metadata_hook_guard reset_meta{*counters};
  counters->parquet_metadata_for_testing = [&](std::string const& path, bool hit) {
    if (path != uri) return;
    std::lock_guard lk(cache_mtx);
    auto it = active_by_thread.find(std::this_thread::get_id());
    if (it == active_by_thread.end()) {
      ticket_error  = true;
      cache_aborted = true;
      cache_cv.notify_all();
      return;
    }
    auto const ticket = it->second;
    active_by_thread.erase(it);
    metadata_by_owner[ticket.owner].emplace_back(ticket.handle, hit);
    if (!leader_published[ticket.owner]) {
      leader_published[ticket.owner] = true;
      cache_cv.notify_all();
    }
  };

  std::array left_batch{lake::declared_scan{11, request({versioned_f})},
                        lake::declared_scan{12, request({versioned_f})}};
  std::array right_batch{lake::declared_scan{13, request({versioned_f})},
                         lake::declared_scan{14, request({versioned_f})}};
  gens.push_back(
    lake::declare_scans(*con->context, left_batch, {}, {.observer = left_obs, .stores = left_set}));
  gens.push_back(lake::declare_scans(
    *con->context, right_batch, {}, {.observer = right_obs, .stores = right_set}));
  CHECK(lake::bind_declared_scan(*con->context, 11)->routes->stores()->io_config_of(0) ==
        lake::bind_declared_scan(*con->context, 12)->routes->stores()->io_config_of(0));
  CHECK(lake::bind_declared_scan(*con->context, 13)->routes->stores()->io_config_of(0) ==
        lake::bind_declared_scan(*con->context, 14)->routes->stores()->io_config_of(0));

  auto union_rows =
    query("SELECT 'L1' AS side, a FROM " + marker(11) + " UNION ALL SELECT 'L2' AS side, a FROM " +
          marker(12) + " UNION ALL SELECT 'R1' AS side, a FROM " + marker(13) +
          " UNION ALL SELECT 'R2' AS side, a FROM " + marker(14));
  std::sort(union_rows.begin(), union_rows.end());
  CHECK(union_rows == rows{{"L1", "111"}, {"L2", "111"}, {"R1", "222"}, {"R2", "222"}});

  // Verify zero new SQL-peer object probes or data reads occurred during the lake UNION ALL.
  auto const sql_snap_after = sql_peer.snapshot();
  for (std::size_t i = sql_snap_before.exchanges.size(); i < sql_snap_after.exchanges.size(); ++i) {
    CHECK(sql_snap_after.exchanges[i].kind == "warmup");
  }
  CHECK(left.probes() >= left_probes_base + 2);
  CHECK(right.probes() >= right_probes_base + 2);
  CHECK(left_obs->cpu_attempts.load() == 0);
  CHECK(right_obs->cpu_attempts.load() == 0);

  {
    std::lock_guard lk(cache_mtx);
    CHECK_FALSE(ticket_error);
    CHECK(active_by_thread.empty());
    std::set<std::uint64_t> all_handles;
    for (int owner : {0, 1}) {
      CAPTURE(owner);
      CHECK(selected_by_owner[owner] ==
            std::vector<std::string>(2, owner == 0 ? left.endpoint() : right.endpoint()));
      REQUIRE(handles_by_owner[owner].size() == 2);
      all_handles.insert(handles_by_owner[owner].begin(), handles_by_owner[owner].end());
      REQUIRE(metadata_by_owner[owner].size() == 2);
      CHECK(metadata_by_owner[owner][0].first == handles_by_owner[owner][0]);
      CHECK(metadata_by_owner[owner][1].first == handles_by_owner[owner][1]);
      CHECK_FALSE(metadata_by_owner[owner][0].second);
      CHECK(metadata_by_owner[owner][1].second);
    }
    CHECK(all_handles.size() == 4);
  }
  (void)left.finalize();
  (void)right.finalize();
  (void)sql_peer.finalize();
}

TEST_CASE_METHOD(route_fixture,
                 "R14 C16: a real object probe moves the planning stat witness",
                 "[lake_route][s3][integration]")
{
  auto p = write("probe", "SELECT 47::BIGINT a");
  peer::server server(p, "\"probe\"");
  bind(1, {data(uri, std::filesystem::file_size(p))}, store(server.endpoint()));
  (void)ok("DESCRIBE SELECT * FROM " + marker(1));
  CHECK(server.probes() == 0);
  CHECK(obs->stat_attempts.load() == 0);
  CHECK(query("SELECT * FROM " + marker(1)) == rows{{"47"}});
  REQUIRE(server.probes() > 0);
  CHECK(obs->stat_attempts.load() > 0);

  // RANGE arm: four ordered 2,048-row groups (0..8191) served remotely; preserve emitted SQL order
  // via collect_rows(*ok(...), false) and compare whole declaration vs two one-byte ownership
  // ranges selecting groups 0 and 2, plus safe-index DEBUG records.
  auto ranged_file = write("ranged_8192", "SELECT range::BIGINT a FROM range(8192)");
  auto groups      = footer(ranged_file);
  REQUIRE(groups.size() == 4);
  for (std::size_t i = 0; i < groups.size(); ++i) {
    CHECK(groups[i].rows == 2048);
    if (i > 0) CHECK(groups[i - 1].start < groups[i].start);
  }

  std::string const rbucket = "bucket-r14-range-canary", rkey = "key-r14-range-canary",
                    rtag = "\"tag-r14-range-canary\"";
  auto const rpath       = "s3://" + rbucket + "/" + rkey;
  peer::server range_server(ranged_file, rtag, "/" + rbucket + "/" + rkey);
  auto const rcfg = store(range_server.endpoint(), "s3://" + rbucket + "/");

  auto whole    = data(rpath, std::filesystem::file_size(ranged_file));
  whole.version = tag(rtag);
  bind(2, {whole}, rcfg);
  auto whole_rows =
    sirius::test::collect_rows(*ok("SELECT a FROM " + marker(2) + " ORDER BY a"), false);
  REQUIRE(whole_rows.size() == 8192);
  for (std::size_t i = 0; i < 8192; ++i)
    REQUIRE(whole_rows[i] == std::vector<std::string>{std::to_string(i)});

  auto sliced    = whole;
  sliced.ranges  = std::vector<lake::byte_range>{{groups[0].start, 1}, {groups[2].start, 1}};
  auto& database = duckdb::DatabaseInstance::GetDatabase(*con->context);
  isolated_log_window window(database);
  auto const probes_before = range_server.probes();
  auto const stats_before  = obs->stat_attempts.load();
  auto const opens_before  = obs->open_attempts.load();
  auto const foot_before   = obs->footers.load();
  auto const cmp_before    = obs->ownership_comparisons.load();

  bind(3, {sliced}, rcfg);
  auto selected_rows =
    sirius::test::collect_rows(*ok("SELECT a FROM " + marker(3) + " ORDER BY a"), false);
  REQUIRE(selected_rows.size() == 4096);
  for (std::size_t i = 0; i < 2048; ++i) {
    REQUIRE(selected_rows[i] == std::vector<std::string>{std::to_string(i)});
    REQUIRE(selected_rows[2048 + i] == std::vector<std::string>{std::to_string(4096 + i)});
  }
  CHECK(obs->cpu_attempts.load() == 0);
  CHECK(range_server.probes() > probes_before);
  CHECK(obs->stat_attempts.load() > stats_before);
  CHECK(obs->open_attempts.load() > opens_before);
  CHECK(obs->footers.load() > foot_before);
  CHECK(obs->ownership_comparisons.load() > cmp_before);

  // Post-scan filtered result control (sirius_lake_scan enables projection_pushdown only, so WHERE
  // runs above the scan rather than invoking table_filters stats pruning).
  auto filtered_rows = sirius::test::collect_rows(
    *ok("SELECT a FROM " + marker(3) + " WHERE a >= 5000 AND a IS NOT NULL ORDER BY a"), false);
  REQUIRE(filtered_rows.size() == 1144);
  for (std::size_t i = 0; i < 1144; ++i)
    REQUIRE(filtered_rows[i] == std::vector<std::string>{std::to_string(5000 + i)});

  auto logs = window.drain_and_verify_controls();
  auto const range_bans =
    make_sensitive_bans(range_server, rcfg, {rpath, rbucket, rkey}, {rtag, "tag-r14-range-canary"});
  for (auto const& rec : logs.bridge) {
    check_all_sensitive_fields(rec.message, range_bans);
  }
  bool saw_safe_range_db = false;
  for (auto const& [lvl, msg] : logs.duckdb_rows) {
    (void)lvl;
    check_all_sensitive_fields(msg, range_bans);
    saw_safe_range_db |=
      msg.find("[parquet_gpu_ingestible] 2 byte range(s) of 0 own 2 row group(s)") != msg.npos;
    // Both sibling pruning sites share log_file(file_index) at core:2287-2292; if any pruning row
    // is emitted, verify it also formats safe index 0 rather than a path.
    if (msg.find("[parquet_gpu_ingestible] Row group pruning ") != std::string::npos) {
      CHECK(msg.find("Row group pruning 0:") != std::string::npos);
    }
    if (msg.find("[parquet_gpu_ingestible] null_count row group pruning ") != std::string::npos) {
      CHECK(msg.find("null_count row group pruning 0:") != std::string::npos);
    }
  }
  CHECK(saw_safe_range_db);
  window.finish_and_restore();
  (void)server.finalize();
  (void)range_server.finalize();

  {
    observer_callbacks_guard obs_guard{*obs};
    auto const sirius_ctx = sirius::test::get_registered_sirius_context(*con);
    REQUIRE(sirius_ctx != nullptr);
    auto const warmup_shape = resolve_and_record_warmup_pool_shape(*sirius_ctx);
    auto const so_file      = write("r14_size_only", "SELECT range::BIGINT a FROM range(262144)");
    auto const so_size      = std::filesystem::file_size(so_file);
    std::string const so_bucket      = "bkt-r14-size-only-path";
    std::string const so_key         = "leaf-r14-size-only-path";
    std::string const so_bucket_path = "/" + so_bucket;
    std::string const so_obj_path    = so_bucket_path + "/" + so_key;
    std::string const so_uri         = "s3://" + so_bucket + "/" + so_key;
    std::string const so_tag         = "\"etag-r14-size-only\"";
    peer::server so_server(so_file, so_tag, so_obj_path);
    auto const so_cfg = store(so_server.endpoint(), "s3://" + so_bucket + "/");
    auto so_decl      = data(so_uri, so_size);
    REQUIRE_FALSE(so_decl.version.has_value());
    bind(4, {so_decl}, so_cfg);
    std::uint64_t so_warmup_cut = 0;
    {
      scoped_warmup_open_barrier so_warm(
        *obs, so_server, so_uri, so_bucket_path, 0, warmup_shape.expected_warmups);
      CHECK(query("SELECT sum(a) FROM " + marker(4)) == rows{{"34359607296"}});
      so_warmup_cut = so_warm.verify_and_disarm();
    }
    CHECK(obs->cpu_attempts.load() == 0);
    auto const& so_snap        = so_server.finalize();
    bool seen_so_probe         = false;
    std::uint64_t so_probe_id  = 0;
    std::uint64_t so_probe_gen = 0;
    std::size_t so_probe_first = 0;
    std::size_t so_data_count  = 0;
    std::size_t so_outside     = 0;
    for (auto const& ex : so_snap.exchanges) {
      check_clean_peer_exchange(ex);
      if (ex.kind == "probe") {
        CHECK(ex.id > so_warmup_cut);
        CHECK(ex.if_match.empty());
        so_probe_first = check_valid_open_probe(ex, so_obj_path, so_tag, so_size);
        seen_so_probe  = true;
        so_probe_id    = ex.id;
        so_probe_gen   = ex.generation;
      } else if (ex.kind == "data") {
        REQUIRE(seen_so_probe);
        CHECK(ex.id > so_probe_id);
        CHECK(ex.generation == so_probe_gen);
        CHECK_FALSE(ex.tag_mutated);
        auto const [req_first, req_last] =
          check_valid_206_data_exchange(ex, so_obj_path, so_tag, so_tag, so_tag, so_size);
        (void)req_last;
        if (req_first < so_probe_first) ++so_outside;
        ++so_data_count;
      } else {
        CHECK(ex.kind == "warmup");
        CHECK(ex.id <= so_warmup_cut);
      }
    }
    REQUIRE(seen_so_probe);
    REQUIRE(so_data_count >= 1);
    REQUIRE(so_outside >= 1);
  }
}

TEST_CASE_METHOD(route_fixture,
                 "R07: SQL credentials cannot rescue the wrong attempt credentials",
                 "[lake_route][s3][integration]")
{
  using namespace sirius::test;
  if (s3::skip_or_fail_unless(ensure_s3_test_env(), "R07 needs the managed S3 test service"))
    return;
  auto p = write("live", "SELECT 73::BIGINT a");
  std::ifstream in(p, std::ios::binary);
  std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(in), {}};
  REQUIRE_FALSE(bytes.empty());
  auto key = "reader-a/" + scratch.path().filename().string() + ".parquet";
  REQUIRE(put_s3_test_object(key, bytes));
  auto prefix    = "s3://" + s3::require_env("SIRIUS_TEST_S3_BUCKET") + "/reader-a/";
  auto loc       = prefix + std::filesystem::path(key).filename().string();
  auto cfg       = store(s3::require_env("SIRIUS_TEST_S3_ENDPOINT"), prefix);
  auto const& a  = s3_prefix_readers[0];
  auto const& b  = s3_prefix_readers[1];
  cfg.access_key = a.access_key;
  cfg.secret_key = a.secret_key;
  bind(1, {data(loc, bytes.size())}, cfg);
  CHECK(query("SELECT * FROM " + marker(1)) == rows{{"73"}});
  auto name = "auth_" + scratch.path().filename().string();
  struct drop {
    duckdb::Connection& con;
    std::string name;
    ~drop() { con.Query("DROP SECRET IF EXISTS " + name); }
  } cleanup{*con, name};
  run_ok("CREATE SECRET " + name + " (TYPE SIRIUS_S3, SCOPE " + sql_literal(prefix) + ", KEY_ID " +
         sql_literal(cfg.access_key) + ", SECRET " + sql_literal(cfg.secret_key) +
         ", REGION 'us-east-2', ENDPOINT " + sql_literal(cfg.endpoint) + ", USE_SSL false)");
  CHECK(query("SELECT * FROM read_parquet(" + sql_literal(loc) + ")") == rows{{"73"}});
  cfg.access_key = b.access_key;
  cfg.secret_key = b.secret_key;
  std::mutex mutex;
  std::vector<std::string> events;
  obs->on_factory_request = [&](auto endpoint) {
    std::lock_guard lock(mutex);
    events.emplace_back(endpoint);
  };
  auto before    = obs->factory_requests.load();
  auto denied    = data(loc, bytes.size());
  denied.version = tag("\"private-open-tag\"");
  bind(2, {denied}, cfg);
  auto result = con->Query("SELECT * FROM " + marker(2));
  REQUIRE(result->HasError());
  CHECK(result->RowCount() == 0);
  auto failures = seen->snapshot();
  REQUIRE(failures.size() == 1);
  auto [cls, reason, phase] = failures.front();
  CHECK(cls == C::failed);
  CHECK(phase == P::execution);
  INFO("wrong scoped reader: " << lake::reason_name(reason));
  // NVIDIA/cuCascade#329: this pin does not expose the store's 403 as a typed status.
  CHECK(reason == R::lake_io);
  check_private_text(*result,
                     {loc, key, s3::require_env("SIRIUS_TEST_S3_BUCKET"), "private-open-tag"});
  std::lock_guard lock(mutex);
  REQUIRE_FALSE(events.empty());
  CHECK(events.size() == obs->factory_requests.load() - before);
  for (auto const& e : events)
    CHECK(e == cfg.endpoint);
}

TEST_CASE_METHOD(route_fixture,
                 "R08: a concurrent SQL publication cannot redirect a paused lake open",
                 "[lake_route][s3][integration]")
{
  auto a = write("bound", "SELECT 111::BIGINT a"), b = write("sql", "SELECT 222::BIGINT a");
  peer::server left(a, "\"a\""), right(b, "\"b\"");
  peer::gate hold;
  std::mutex mutex;
  std::vector<std::string> opened;
  obs->before_open = [&](auto, auto endpoint) {
    {
      std::lock_guard lock(mutex);
      opened.emplace_back(endpoint);
    }
    hold.arrive();
  };
  bind(7, {data(uri, std::filesystem::file_size(a))}, store(left.endpoint()));
  auto pub         = sirius::test::g_integration_env->make_connection();
  std::string name = "lake_pub_" + scratch.path().filename().string();
  auto publish     = [&](std::string const& endpoint) {
    auto r = pub.Query("CREATE OR REPLACE SECRET " + name +
                       " (TYPE SIRIUS_S3,SCOPE 's3://lake-peer/', KEY_ID 'reader',SECRET "
                           "'only-fixture',REGION 'us-east-2',ENDPOINT " +
                       sql_literal(endpoint) + ",USE_SSL false)");
    REQUIRE_FALSE(r->HasError());
  };
  struct drop {
    duckdb::Connection& con;
    std::string name;
    ~drop() { con.Query("DROP SECRET IF EXISTS " + name); }
  } cleanup{pub, name};
  auto counters = sirius::test::get_registered_sirius_context(pub)->physical_counters();
  std::atomic<bool> watch{false}, installed{false};
  struct reset_hook {
    scan::physical_check_counters& counters;
    ~reset_hook() { counters.s3_config_installed_for_testing = {}; }
  } reset{*counters};
  // Binding publishes before GPU admission. Waiting for the competing rows here would
  // deadlock on a single-window runtime; the publication itself is the boundary.
  counters->s3_config_installed_for_testing = [&](std::string const& path) {
    if (watch.load() && path == uri) {
      installed = true;
      hold.release();
    }
  };
  auto task = start(7);
  peer::release_guard release{hold};
  REQUIRE(hold.wait());
  publish(left.endpoint());
  publish(right.endpoint());
  REQUIRE_FALSE(pub.Query("DROP SECRET " + name)->HasError());
  publish(right.endpoint());
  REQUIRE_FALSE(pub.Query("SET gpu_execution=true")->HasError());
  REQUIRE_FALSE(pub.Query("SET enable_duckdb_fallback=false")->HasError());
  watch          = true;
  auto competing = pub.Query("SELECT * FROM read_parquet('s3://lake-peer/object')");
  REQUIRE(installed.load());
  REQUIRE_FALSE(competing->HasError());
  CHECK(collect_rows(*competing) == rows{{"222"}});
  auto actual = task.get();
  REQUIRE_FALSE(actual->HasError());
  CHECK(collect_rows(*actual) == rows{{"111"}});
  {
    std::lock_guard lock(mutex);
    REQUIRE_FALSE(opened.empty());
    for (auto const& e : opened)
      CHECK(e == left.endpoint());
  }
  (void)left.finalize();
  (void)right.finalize();
}

TEST_CASE_METHOD(route_fixture,
                 "R09 R10: size and strong validator are checked on the opened object",
                 "[lake_route][s3][integration]")
{
  auto p                = write("object", "SELECT 7::BIGINT a");
  auto& database        = duckdb::DatabaseInstance::GetDatabase(*con->context);
  auto const sirius_ctx = sirius::test::get_registered_sirius_context(*con);
  REQUIRE(sirius_ctx != nullptr);
  auto const warmup_shape = resolve_and_record_warmup_pool_shape(*sirius_ctx);
  auto id                 = 0;

  for (auto const& observed : std::vector<std::string>{"\"a\"", "\"b\""}) {
    bool const match_arm     = (observed == "\"a\"");
    std::string const bucket = match_arm ? "bkt-r09-match-size-path" : "bkt-r10-diff-ver-path";
    std::string const key    = match_arm ? "leaf-r09-match-size-path" : "leaf-r10-diff-ver-path";
    std::string const bucket_path = "/" + bucket;
    std::string const obj_path    = bucket_path + "/" + key;
    std::string const opath       = "s3://" + bucket + "/" + key;
    std::atomic<unsigned> verified_opens{0};
    observer_callbacks_guard obs_guard{*obs};
    peer::server server(p, observed, obj_path);
    auto f                   = data(opath, std::filesystem::file_size(p));
    f.version                = tag("\"a\"");
    auto opts                = store(server.endpoint(), "s3://" + bucket + "/");
    obs->after_verified_open = [&](auto loc, auto) {
      if (loc == opath) ++verified_opens;
    };
    bind(++id, {f}, opts);
    std::uint64_t w0_warm_cut = 0;
    std::uint64_t after_ok_id = 0;
    std::uint64_t w1_warm_cut = 0;
    if (match_arm) {
      {
        scoped_warmup_open_barrier warm_ok(
          *obs, server, opath, bucket_path, 0, warmup_shape.expected_warmups);
        CHECK(query("SELECT * FROM " + marker(id)) == rows{{"7"}});
        w0_warm_cut = warm_ok.verify_and_disarm();
      }
      CHECK(verified_opens.load() == 1);
      after_ok_id = server.max_completed_id();
      auto wrong  = f;
      ++wrong.size;
      bind(++id, {wrong}, opts);
      {
        scoped_warmup_open_barrier warm_size(
          *obs, server, opath, bucket_path, after_ok_id, warmup_shape.expected_warmups);
        fails("SELECT * FROM " + marker(id), C::failed, R::lake_object_size, P::execution);
        w1_warm_cut = warm_size.verify_and_disarm();
      }
      CHECK(verified_opens.load() == 1);
    } else {
      scoped_warmup_open_barrier warm_ver(
        *obs, server, opath, bucket_path, 0, warmup_shape.expected_warmups);
      fails("SELECT * FROM " + marker(id), C::failed, R::lake_object_version, P::execution);
      w0_warm_cut = warm_ver.verify_and_disarm();
      CHECK(verified_opens.load() == 0);
    }
    obs->after_verified_open = {};
    auto const& final_snap   = server.finalize();
    std::size_t w0_probes = 0, w1_probes = 0, w1_data = 0;
    for (auto const& ex : final_snap.exchanges) {
      check_clean_peer_exchange(ex);
      bool const in_w1 = match_arm && ex.id > after_ok_id;
      if (ex.kind == "probe") {
        CHECK(ex.id > (in_w1 ? w1_warm_cut : w0_warm_cut));
        (void)check_valid_open_probe(ex, obj_path, observed, f.size);
        if (in_w1)
          ++w1_probes;
        else
          ++w0_probes;
      } else if (ex.kind == "data") {
        CHECK(match_arm);
        if (in_w1) {
          ++w1_data;
        } else {
          (void)check_valid_206_data_exchange(ex, obj_path, "\"a\"", "\"a\"", "\"a\"", f.size);
        }
      } else {
        CHECK(ex.kind == "warmup");
        CHECK(ex.id <= (in_w1 ? w1_warm_cut : w0_warm_cut));
      }
    }
    CHECK(w0_probes == 1);
    CHECK(w1_probes == (match_arm ? 1u : 0u));
    CHECK(w1_data == 0);
  }

  // WARN arms: independent missing ETag and weak ETag on fresh contexts with log capture enabled
  // before first use of each context and completely disjoint object-path vs validator tokens.
  struct warn_arm {
    std::string suffix;
    std::string window_id;
    std::string bucket;
    std::string key;
    std::string decl_unquoted;
    std::string observed_tag;
    std::string observed_unquoted;
    std::string expected_phrase;
  };
  for (auto const& arm : {warn_arm{"none",
                                   "R09_WARN_NONE",
                                   "bkt-r09-none-path",
                                   "leaf-r09-none-path",
                                   "decl-r09-none-val",
                                   "",
                                   "",
                                   "opened with no ETag"},
                          warn_arm{"weak",
                                   "R09_WARN_WEAK",
                                   "bkt-r09-weak-path",
                                   "leaf-r09-weak-path",
                                   "decl-r09-weak-val",
                                   "W/\"obs-r09-weak-validator\"",
                                   "obs-r09-weak-validator",
                                   "opened with a weak ETag"}}) {
    CAPTURE(arm.suffix);
    observer_callbacks_guard obs_guard{*obs};
    std::string const decl_tag    = "\"" + arm.decl_unquoted + "\"";
    std::string const bucket_path = "/" + arm.bucket;
    std::string const obj_path    = bucket_path + "/" + arm.key;
    std::string const wpath       = "s3://" + arm.bucket + "/" + arm.key;
    peer::server server(p, arm.observed_tag, obj_path);
    auto f         = data(wpath, std::filesystem::file_size(p));
    f.version      = tag(decl_tag);
    auto cfg       = store(server.endpoint(), "s3://" + arm.bucket + "/");
    cfg.access_key = "ak-r09-" + arm.suffix + "-cred";
    cfg.secret_key = "sk-r09-" + arm.suffix + "-cred";
    auto const bans =
      make_sensitive_bans(server,
                          cfg,
                          {wpath, arm.bucket, arm.key},
                          {decl_tag, arm.decl_unquoted, arm.observed_tag, arm.observed_unquoted});
    std::atomic<unsigned> verified_count{0};
    obs->after_verified_open = [&](auto loc, auto) {
      if (loc == wpath) ++verified_count;
    };
    auto const foot_before = obs->footers.load();
    auto const dec_before  = obs->decodes.load();
    auto const cpu_before  = obs->cpu_attempts.load();

    scoped_backend_observation open_receipt(
      arm.window_id, "rest_ioctx.cpp:" + std::to_string(kRestIoctxOpenTagWarnLine));
    isolated_log_window window(database);
    bind(++id, {f}, cfg);
    std::uint64_t warn_warmup_cut = 0;
    duckdb::unique_ptr<duckdb::QueryResult> r;
    {
      scoped_warmup_open_barrier warm_arm_gate(
        *obs, server, wpath, bucket_path, 0, warmup_shape.expected_warmups);
      r               = con->Query("SELECT * FROM " + marker(id));
      warn_warmup_cut = warm_arm_gate.verify_and_disarm();
    }
    obs->after_verified_open = {};
    failed(*r, C::failed, R::lake_object_version, P::execution);
    CHECK(r->RowCount() == 0);
    check_all_sensitive_fields(r->GetError(), bans);

    // Drain and persist backend observation receipt before fatal REQUIRE assertions can abort.
    auto logs                       = window.drain_and_verify_controls();
    std::size_t open_warns          = 0;
    bool open_identity_observed     = false;
    std::size_t bridge_reason_count = 0;
    std::uint32_t reason_line       = 0;
    for (auto const& rec : logs.bridge) {
      auto const eval = evaluate_open_etag_record(
        rec, arm.expected_phrase, arm.bucket, arm.key, arm.observed_unquoted);
      CHECK_FALSE(eval.validator_disclosed);
      if (eval.site_matched) {
        check_always_banned_fields(rec.message, bans);
        ++open_warns;
        open_identity_observed |= eval.identity_observed;
      } else {
        check_all_sensitive_fields(rec.message, bans);
      }
      if (is_sirius_remote_read_reason_error(rec, "lake_object_version")) {
        ++bridge_reason_count;
        reason_line = rec.line;
      }
    }
    open_receipt.complete(open_warns, open_identity_observed);

    auto const snap        = server.snapshot();
    std::size_t probe_seen = 0;
    for (auto const& ex : snap.exchanges) {
      CHECK(ex.kind != "data");
      check_clean_peer_exchange(ex);
      if (ex.kind == "probe") {
        CHECK(ex.id > warn_warmup_cut);
        check_valid_open_probe(ex, obj_path, arm.observed_tag, f.size);
        ++probe_seen;
      } else {
        CHECK(ex.kind == "warmup");
        CHECK(ex.id <= warn_warmup_cut);
      }
    }
    CHECK(probe_seen >= 1);
    CHECK(verified_count.load() == 0);
    CHECK(obs->footers.load() == foot_before);
    CHECK(obs->decodes.load() == dec_before);
    CHECK(obs->cpu_attempts.load() == cpu_before);

    REQUIRE(open_warns == 1);
    REQUIRE(bridge_reason_count == 1);
    REQUIRE(reason_line > 0);
    std::size_t duckdb_open_warns   = 0;
    std::size_t duckdb_reason_count = 0;
    for (auto const& [lvl, msg] : logs.duckdb_rows) {
      if (is_duckdb_cucascade_open_etag_warning(
            lvl, logs.duckdb_warn_level, msg, arm.expected_phrase)) {
        check_always_banned_fields(msg, bans);
        ++duckdb_open_warns;
      } else {
        check_all_sensitive_fields(msg, bans);
      }
      if (is_duckdb_sirius_remote_read_reason_error(
            lvl, logs.duckdb_error_level, msg, reason_line, "lake_object_version")) {
        ++duckdb_reason_count;
      }
    }
    CHECK(duckdb_open_warns == 1);
    CHECK(duckdb_reason_count == 1);
    window.finish_and_restore();
    (void)server.finalize();
  }
}

TEST_CASE_METHOD(
  route_fixture,
  "R11: replacing bytes after verified open fails the conditional read on that handle",
  "[lake_route][s3][integration]")
{
  auto p                = write("before", "SELECT range::BIGINT a FROM range(262144)");
  auto const fsize      = std::filesystem::file_size(p);
  auto const sirius_ctx = sirius::test::get_registered_sirius_context(*con);
  REQUIRE(sirius_ctx != nullptr);
  auto const warmup_shape = resolve_and_record_warmup_pool_shape(*sirius_ctx);

  SECTION("post-open object replacement fails with conditional 412")
  {
    observer_callbacks_guard obs_guard{*obs};
    auto q = write("after", "SELECT (range+1)::BIGINT a FROM range(262144)");
    REQUIRE(fsize == std::filesystem::file_size(q));
    std::string const r11_bucket      = "bkt-r11-replace-path";
    std::string const r11_key         = "leaf-r11-replace-path";
    std::string const r11_bucket_path = "/" + r11_bucket;
    std::string const r11_obj_path    = r11_bucket_path + "/" + r11_key;
    std::string const r11_uri         = "s3://" + r11_bucket + "/" + r11_key;
    peer::server server(p, "\"before\"", r11_obj_path);
    auto const base_cfg = store(server.endpoint(), "s3://" + r11_bucket + "/");
    auto f              = data(r11_uri, fsize);
    f.version           = tag("\"before\"");
    bind(6, {f}, base_cfg);
    std::uint64_t control6_warmup_cut = 0;
    {
      scoped_warmup_open_barrier warm_ctrl6(
        *obs, server, r11_uri, r11_bucket_path, 0, warmup_shape.expected_warmups);
      CHECK(query("SELECT sum(a) FROM " + marker(6)) == rows{{"34359607296"}});
      control6_warmup_cut = warm_ctrl6.verify_and_disarm();
    }
    auto const after_control6_id = check_clean_206_control_window(
      server.snapshot(), control6_warmup_cut, r11_obj_path, "\"before\"", fsize);

    auto const replace_bans = make_sensitive_bans(server,
                                                  base_cfg,
                                                  {r11_uri, r11_bucket, r11_key},
                                                  {"\"before\"", "\"after\"", "before", "after"});
    peer::gate hold;
    std::mutex mutex;
    std::vector<std::uint64_t> verified, reads;
    std::optional<std::uint64_t> conditional;
    obs->after_verified_open = [&](auto path, auto handle) {
      if (path == r11_uri) {
        std::lock_guard lock(mutex);
        verified.push_back(handle);
      }
    };
    obs->before_conditional_read = [&](auto path, auto handle) {
      if (path == r11_uri) {
        {
          std::lock_guard lock(mutex);
          conditional = handle;
          reads.push_back(handle);
        }
        hold.arrive();
      }
    };
    bind(7, {f}, base_cfg);
    scoped_warmup_open_barrier warm_replace(
      *obs, server, r11_uri, r11_bucket_path, after_control6_id, warmup_shape.expected_warmups);
    auto task = start(7);
    struct drain_async_task {
      peer::gate& g;
      decltype(task)& fut;
      ~drain_async_task() noexcept
      {
        g.release();
        if (fut.valid()) {
          try {
            (void)fut.get();
          } catch (...) {
          }
        }
      }
    } async_drain{hold, task};
    REQUIRE(hold.wait());
    {
      std::lock_guard lock(mutex);
      REQUIRE(conditional);
      REQUIRE(verified == std::vector<std::uint64_t>{*conditional});
    }
    server.publish(q, "\"after\"");
    auto const gen_after = server.generation();
    hold.release();
    auto result                   = task.get();
    auto const replace_warmup_cut = warm_replace.verify_and_disarm();
    failed(*result, C::failed, R::lake_object_changed, P::execution);
    check_all_sensitive_fields(result->GetError(), replace_bans);
    CHECK(reads == verified);
    auto const snap              = server.snapshot();
    bool seen_fresh_probe        = false;
    std::uint64_t fresh_probe_id = 0;
    std::size_t count_gen_412    = 0;
    for (auto const& ex : snap.exchanges) {
      if (ex.id <= after_control6_id) continue;
      check_clean_peer_exchange(ex);
      if (ex.kind == "probe") {
        CHECK(ex.id > replace_warmup_cut);
        CHECK(ex.generation < gen_after);
        (void)check_valid_open_probe(ex, r11_obj_path, "\"before\"", fsize);
        seen_fresh_probe = true;
        fresh_probe_id   = ex.id;
      } else if (ex.kind == "data") {
        REQUIRE(seen_fresh_probe);
        check_post_cut_412_exchange(
          ex, fresh_probe_id, gen_after, r11_obj_path, "\"before\"", "\"after\"", fsize);
        ++count_gen_412;
      } else {
        CHECK(ex.kind == "warmup");
        CHECK(ex.id <= replace_warmup_cut);
      }
    }
    REQUIRE(seen_fresh_probe);
    CHECK(fresh_probe_id > replace_warmup_cut);
    REQUIRE(count_gen_412 >= 1);
    finalize_and_check_clean(server);
  }

  SECTION("complete non-suffix 206 with omitted or wrong strong ETag fails as lake_object_changed")
  {
    bool const omit_etag = GENERATE(true, false);
    observer_callbacks_guard obs_guard{*obs};
    auto& database                = duckdb::DatabaseInstance::GetDatabase(*con->context);
    std::string const bucket      = omit_etag ? "bkt-r11-omit-path" : "bkt-r11-wrong-path";
    std::string const key         = omit_etag ? "leaf-r11-omit-path" : "leaf-r11-wrong-path";
    std::string const orig        = "\"etag-r11-orig-canary\"";
    std::string const wrong       = "\"etag-r11-wrong-canary\"";
    std::string const bucket_path = "/" + bucket;
    std::string const obj_path    = bucket_path + "/" + key;
    std::string const tpath       = "s3://" + bucket + "/" + key;

    peer::server tag_server(p, orig, obj_path);
    auto tf         = data(tpath, fsize);
    tf.version      = tag(orig);
    auto tcfg       = store(tag_server.endpoint(), "s3://" + bucket + "/");
    tcfg.access_key = "ak-r11-tag206-cred";
    tcfg.secret_key = "sk-r11-tag206-cred";
    auto const tbans =
      make_sensitive_bans(tag_server,
                          tcfg,
                          {tpath, bucket, key},
                          {orig, wrong, "etag-r11-orig-canary", "etag-r11-wrong-canary"});

    bind(8, {tf}, tcfg);
    std::uint64_t control8_warmup_cut = 0;
    {
      scoped_warmup_open_barrier warm_ctrl8(
        *obs, tag_server, tpath, bucket_path, 0, warmup_shape.expected_warmups);
      CHECK(query("SELECT sum(a) FROM " + marker(8)) == rows{{"34359607296"}});
      control8_warmup_cut = warm_ctrl8.verify_and_disarm();
    }
    auto const after_control8_id = check_clean_206_control_window(
      tag_server.snapshot(), control8_warmup_cut, obj_path, orig, fsize);

    std::mutex mutex;
    std::vector<std::uint64_t> verified, reads;
    std::uint64_t mutant_gen = 0;
    obs->after_verified_open = [&](auto loc, auto handle) {
      if (loc == tpath) {
        std::lock_guard lock(mutex);
        verified.push_back(handle);
      }
    };
    obs->before_conditional_read = [&](auto loc, auto handle) {
      if (loc == tpath) {
        std::lock_guard lock(mutex);
        reads.push_back(handle);
        if (omit_etag) {
          tag_server.publish_response_tag_omitted(p, orig);
        } else {
          tag_server.publish_response_tag_replaced(p, orig, wrong);
        }
        mutant_gen = tag_server.generation();
      }
    };

    auto const pre_mutant_gen = tag_server.generation();
    auto const stats_before   = sirius_ctx->get_transparent_execution_stats();
    auto const cpu_before     = obs->cpu_attempts.load();

    isolated_log_window window(database);
    bind(9, {tf}, tcfg);
    std::uint64_t mutant_warmup_cut = 0;
    duckdb::unique_ptr<duckdb::QueryResult> result;
    {
      scoped_warmup_open_barrier warm_mutant(
        *obs, tag_server, tpath, bucket_path, after_control8_id, warmup_shape.expected_warmups);
      result            = con->Query("SELECT sum(a) FROM " + marker(9));
      mutant_warmup_cut = warm_mutant.verify_and_disarm();
    }
    obs->after_verified_open     = {};
    obs->before_conditional_read = {};

    failed(*result, C::failed, R::lake_object_changed, P::execution);
    CHECK(result->RowCount() == 0);
    CHECK(obs->cpu_attempts.load() == cpu_before);
    check_all_sensitive_fields(result->GetError(), tbans);

    {
      std::lock_guard lock(mutex);
      REQUIRE(verified.size() == 1);
      CHECK(reads == verified);
      REQUIRE(mutant_gen == pre_mutant_gen + 1);
    }

    auto const stats_after = sirius_ctx->get_transparent_execution_stats();
    auto const changed_idx = static_cast<size_t>(late::object_changed);
    CHECK(stats_after.late_failures[changed_idx] == stats_before.late_failures[changed_idx] + 1);
    CHECK(stats_after.late_replays == stats_before.late_replays);

    auto const snap                = tag_server.snapshot();
    bool seen_mutant_probe         = false;
    std::uint64_t mutant_probe_id  = 0;
    std::uint64_t mutant_probe_gen = 0;
    std::size_t mutant_probe_first = 0;
    std::vector<std::pair<peer::paired_exchange, std::size_t>> altered_206s;
    std::size_t normal_206s = 0;
    for (auto const& ex : snap.exchanges) {
      if (ex.id <= after_control8_id) continue;
      CHECK(ex.status != 412);
      check_clean_peer_exchange(ex);
      if (ex.kind == "probe") {
        CHECK(ex.id > mutant_warmup_cut);
        CHECK(ex.generation + 1 == mutant_gen);
        mutant_probe_first = check_valid_open_probe(ex, obj_path, orig, fsize);
        seen_mutant_probe  = true;
        mutant_probe_id    = ex.id;
        mutant_probe_gen   = ex.generation;
      } else if (ex.kind == "data") {
        REQUIRE(seen_mutant_probe);
        CHECK(ex.generation == mutant_gen);
        CHECK(ex.generation == mutant_probe_gen + 1);
        CHECK(ex.id > mutant_probe_id);
        if (ex.response_tag == orig) {
          CHECK_FALSE(ex.tag_mutated);
          (void)check_valid_206_data_exchange(ex, obj_path, orig, orig, orig, fsize);
          ++normal_206s;
        } else {
          auto const want_resp = omit_etag ? std::string_view{} : std::string_view{wrong};
          CHECK(ex.tag_mutated);
          auto const [req_first, req_last] =
            check_valid_206_data_exchange(ex, obj_path, orig, orig, want_resp, fsize);
          (void)req_last;
          altered_206s.emplace_back(ex, req_first);
        }
      } else {
        CHECK(ex.kind == "warmup");
        CHECK(ex.id <= mutant_warmup_cut);
      }
    }
    REQUIRE(seen_mutant_probe);
    CHECK(mutant_probe_id > mutant_warmup_cut);
    REQUIRE(altered_206s.size() == 1);
    auto const& [altered_ex, altered_first] = altered_206s.front();
    CHECK(altered_ex.id > mutant_probe_id);
    CHECK(altered_first < mutant_probe_first);
    (void)normal_206s;

    auto logs = window.drain_and_verify_controls();
    check_paired_remote_reason_error(logs, tbans, "lake_object_changed");
    window.finish_and_restore();
    (void)tag_server.finalize();
  }
}

TEST_CASE_METHOD(route_fixture,
                 "R11: two scans of one path each open and verify their own handle",
                 "[lake_route][s3][integration]")
{
  auto p = write("two", "SELECT 31::BIGINT a");
  peer::server server(p, "\"v1\"");
  auto f    = data(uri, std::filesystem::file_size(p));
  f.version = tag("\"v1\"");
  auto cfg  = store(server.endpoint());
  bind(1, {f}, cfg);
  bind(2, {f}, cfg);
  std::mutex mutex;
  std::vector<std::uint64_t> verified, reads;
  obs->after_verified_open = [&](auto, auto handle) {
    std::lock_guard lock(mutex);
    verified.push_back(handle);
  };
  obs->before_conditional_read = [&](auto, auto handle) {
    std::lock_guard lock(mutex);
    reads.push_back(handle);
  };
  CHECK(query("SELECT * FROM " + marker(1) + " UNION ALL SELECT * FROM " + marker(2)) ==
        rows{{"31"}, {"31"}});
  std::sort(verified.begin(), verified.end());
  std::sort(reads.begin(), reads.end());
  REQUIRE(verified.size() == 2);
  CHECK(verified[0] != verified[1]);
  CHECK(reads == verified);
  // A matching scan cannot vouch for another declaration of the very same object.
  f.version = tag("\"old\"");
  bind(3, {f}, cfg);
  fails("SELECT * FROM " + marker(1) + " UNION ALL SELECT * FROM " + marker(3),
        C::failed,
        R::lake_object_version,
        P::execution);
  (void)server.finalize();
}

TEST_CASE_METHOD(route_fixture,
                 "R13: stop vetoes the first or the next not-yet-issued data open",
                 "[lake_route][s3][integration]")
{
  auto p = write("stop", "SELECT range::BIGINT a FROM range(2048)");
  peer::server server(p, "\"a\"");
  auto size = std::filesystem::file_size(p);
  std::stop_source stop;
  auto first = data(uri, size), second = data("s3://lake-peer/second", size);
  std::mutex mutex;
  std::vector<std::string> issued;
  peer::gate hold;
  obs->after_open_issued = [&](auto location) {
    std::lock_guard lock(mutex);
    issued.emplace_back(location);
  };
  SECTION("before the first open")
  {
    bind(1, {first}, store(server.endpoint()), stop.get_token());
    stop.request_stop();
    auto r = con->Query("SELECT * FROM " + marker(1));
    REQUIRE(r->HasError());
    auto failures = seen->snapshot();
    REQUIRE(failures.size() == 1);
    CHECK(failures[0] == std::make_tuple(C::cancelled, R::lake_cancelled, P::execution));
    std::lock_guard lock(mutex);
    CHECK(issued.empty());
  }
  SECTION("between two opens")
  {
    std::condition_variable cv;
    obs->after_open_issued = [&](auto location) {
      std::lock_guard lock(mutex);
      issued.emplace_back(location);
      cv.notify_all();
    };
    obs->before_open = [&](auto location, auto) {
      if (location == second.location) {
        std::unique_lock lock(mutex);
        if (!cv.wait_for(lock, std::chrono::seconds(10), [&] {
              return std::find(issued.begin(), issued.end(), first.location) != issued.end();
            }))
          throw std::runtime_error("first data open was not issued");
        lock.unlock();
        hold.arrive();
      }
    };
    bind(1, {first, second}, store(server.endpoint()), stop.get_token());
    auto task = start(1);
    peer::release_guard release{hold};
    REQUIRE(hold.wait());
    stop.request_stop();
    hold.release();
    auto result = task.get();
    failed(*result, C::cancelled, R::lake_cancelled, P::execution);
    std::lock_guard lock(mutex);
    REQUIRE_FALSE(issued.empty());
    CHECK(std::find(issued.begin(), issued.end(), second.location) == issued.end());
  }
  {
    std::lock_guard lock(mutex);
    issued.clear();
  }
  obs->before_open       = {};
  obs->after_open_issued = [&](auto location) {
    std::lock_guard lock(mutex);
    issued.emplace_back(location);
  };
  bind(2, {first, second}, store(server.endpoint()));
  CHECK(query("SELECT sum(a) FROM " + marker(2)) == rows{{"4192256"}});
  std::sort(issued.begin(), issued.end());
  CHECK(issued == std::vector<std::string>{first.location, second.location});
  (void)server.finalize();
}

TEST_CASE_METHOD(route_fixture,
                 "G5: a caller stop wins before the last result is published",
                 "[lake_route][s3][integration]")
{
  auto p = write("last", "SELECT 29::BIGINT a");
  auto f = data(uri, std::filesystem::file_size(p));
  peer::server server(p, "\"last\"");
  auto opts = store(server.endpoint());
  std::stop_source stop;
  std::atomic<unsigned> hits{0};
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  struct reset_hook {
    scan::physical_check_counters& c;
    decltype(c.parquet_phase_for_testing) saved;
    ~reset_hook() { c.parquet_phase_for_testing = std::move(saved); }
  } reset{*counters, std::move(counters->parquet_phase_for_testing)};
  SECTION("last remote decode")
  {
    bind(1, {f}, opts);
    CHECK(query("SELECT * FROM " + marker(1)) == rows{{"29"}});
    counters->parquet_phase_for_testing = [&](auto const& name, bool footer) {
      if (!footer && name == uri) {
        ++hits;
        stop.request_stop();
      }
    };
    bind(2, {f}, opts, stop.get_token());
  }
  SECTION("no assigned files")
  {
    bind(1, {}, opts);
    CHECK(query("SELECT count(*) FROM " + marker(1)) == rows{{"0"}});
    stop.request_stop();
    bind(2, {}, opts, stop.get_token());
  }
  SECTION("issued open before size refusal")
  {
    bind(1, {f}, opts);
    CHECK(query("SELECT * FROM " + marker(1)) == rows{{"29"}});
    ++f.size;
    bind(2, {f}, opts, stop.get_token());
    obs->after_open_issued = [&](auto path) {
      if (path == uri) {
        ++hits;
        stop.request_stop();
      }
    };
  }
  auto r = con->Query("SELECT count(*) FROM " + marker(2));
  failed(*r, C::cancelled, R::lake_cancelled, P::execution);
  CHECK(r->RowCount() == 0);
  CHECK(seen->snapshot().size() == 1);
  CHECK(stop.stop_requested());
  CHECK(hits.load() == (obs->open_attempts.load() ? 1 : 0));
  CHECK(obs->cpu_attempts.load() == 0);
  (void)server.finalize();
}

TEST_CASE_METHOD(route_fixture,
                 "G6: an untyped body failure does not expose the remote object",
                 "[lake_route][s3][integration]")
{
  auto p                = write("body", "SELECT range::BIGINT a FROM range(262144)");
  std::string path      = "s3://lake-peer/second";
  std::string validator = "\"private-body-tag\"";
  peer::server server(p, validator);
  auto const cfg  = store(server.endpoint());
  auto const bans = make_sensitive_bans(
    server, cfg, {path, "lake-peer", "second"}, {validator, "private-body-tag"});
  auto f    = data(path, std::filesystem::file_size(p));
  f.version = tag(validator);
  bind(1, {f}, cfg);
  CHECK(query("SELECT sum(a) FROM " + marker(1)) == rows{{"34359607296"}});
  REQUIRE(server.body_get(validator, validator, 206));
  server.publish(p, validator, 404);
  auto result = con->Query("SELECT sum(a) FROM " + marker(1));
  failed(*result, C::failed, R::lake_executor, P::execution);
  CHECK(server.body_get(validator, validator, 404));
  check_all_sensitive_fields(result->GetError(), bans);
  (void)server.finalize();
}

TEST_CASE_METHOD(route_fixture,
                 "G11: a real route startup failure reaches the marker",
                 "[.][lake_allocation_witness][integration]")
{
  using fault = sirius::test::scoped_rest_start_fault;
  REQUIRE(fault::available());
  REQUIRE(fault::target_resolved());
  auto p                    = write("startup", "SELECT 53::BIGINT a");
  std::string const sbucket = "bucket-g11-start-canary";
  std::string const skey    = "key-g11-start-canary";
  std::string const spath   = "s3://" + sbucket + "/" + skey;
  peer::server server(p, "\"startup\"", "/" + sbucket + "/" + skey);
  auto cfg          = store(server.endpoint(), "s3://" + sbucket + "/");
  cfg.access_key    = "ak-g11-start-canary";
  cfg.secret_key    = "sk-g11-start-canary";
  cfg.session_token = "st-g11-start-canary";
  auto const sbans =
    make_sensitive_bans(server, cfg, {spath, sbucket, skey}, {"\"startup\"", "startup"});
  bind(1, {data(spath, std::filesystem::file_size(p))}, cfg);
  auto sql = "SELECT * FROM " + marker(1);
  REQUIRE(query(sql) == rows{{"53"}});
  auto const probes = server.probes();
  auto& database    = duckdb::DatabaseInstance::GetDatabase(*con->context);
  {
    isolated_log_window window(database);
    fault injection;
    auto r = con->Query(sql);
    REQUIRE(injection.stop() == 1);
    failed(*r, C::failed, R::lake_io, P::execution);
    CHECK(r->RowCount() == 0);
    CHECK(r->GetError().find("no backend serves a declared file") != std::string::npos);
    check_all_sensitive_fields(r->GetError(), sbans);
    CHECK(server.probes() == probes);

    auto logs                       = window.drain_and_verify_controls();
    std::size_t sirius_startup_errs = 0;
    std::uint32_t startup_err_line  = 0;
    for (auto const& rec : logs.bridge) {
      check_all_sensitive_fields(rec.message, sbans);
      if (is_sirius_route_startup_error(rec)) {
        ++sirius_startup_errs;
        startup_err_line = rec.line;
      }
    }
    REQUIRE(sirius_startup_errs == 1);
    REQUIRE(startup_err_line > 0);
    CHECK_FALSE(is_duckdb_sirius_route_startup_error(
      logs.duckdb_error_level,
      logs.duckdb_error_level,
      "[sirius_scan_manager.cpp:" + std::to_string(startup_err_line) + "] " +
        std::string(kRouteStartupErrorText),
      startup_err_line + 1));

    std::size_t duckdb_startup_errs = 0;
    for (auto const& [lvl, msg] : logs.duckdb_rows) {
      check_all_sensitive_fields(msg, sbans);
      if (is_duckdb_sirius_route_startup_error(
            lvl, logs.duckdb_error_level, msg, startup_err_line)) {
        ++duckdb_startup_errs;
      } else {
        CHECK(msg.find(kRouteStartupErrorText) == std::string::npos);
      }
    }
    CHECK(duckdb_startup_errs == 1);
    window.finish_and_restore();
  }
  CHECK(query(sql) == rows{{"53"}});
  (void)server.finalize();
}
}  // namespace
