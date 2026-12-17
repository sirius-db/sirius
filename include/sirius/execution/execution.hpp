// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Own a running plan and wait for its outcome.
 */
#pragma once

#include <sirius-c/execution/execution.h>
#include <sirius/error.hpp>

#include <cstdint>
#include <expected>
#include <memory>
#include <vector>

namespace sirius {

/// Counts of rows and batches that reached the end of a successful execution.
struct ExecutionReport {
  std::uint64_t rows;
  std::uint64_t batches;
};

/// A running plan. Move-only. It may be transferred between threads and must be used by one
/// thread at a time.
class Execution {
 public:
  Execution(Execution&&) noexcept            = default;
  Execution& operator=(Execution&&) noexcept = default;

  /// Request cancellation and wait for safe retirement if the query is still running.
  ~Execution() = default;

  /// Consume the execution and block until it finishes and retires.
  [[nodiscard]] std::expected<ExecutionReport, Error> wait() && noexcept
  {
    auto* execution = handle_.release();
    sirius_execution_report report{};
    sirius_error* error = nullptr;
    const auto status   = sirius_execution_wait(&execution, &report, &error);
    handle_.reset(execution);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, error));
    return ExecutionReport{report.rows, report.batches};
  }

 private:
  explicit Execution(sirius_execution* handle) noexcept : handle_(handle) {}

  struct Release {
    void operator()(sirius_execution* handle) const noexcept { sirius_execution_destroy(handle); }
  };
  std::unique_ptr<sirius_execution, Release> handle_;
  friend class PreparedPlan;
};

/// Reserved for output delivery. The current start API returns an empty output list.
class OutputReader {
  OutputReader() = delete;
};

struct StartedExecution {
  Execution execution;
  std::vector<OutputReader> outputs;
};

}  // namespace sirius
