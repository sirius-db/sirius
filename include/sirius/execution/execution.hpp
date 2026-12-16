// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Own a running plan and wait for its outcome.
 */
#pragma once

#include <sirius-c/execution/execution.h>
#include <sirius/error.hpp>

#include <cerrno>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius {

/// Counts of rows and batches that reached the end of a successful execution.
/// Counts of rows and nonempty result batches from a successful execution.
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

/// An owned host Arrow batch. Its buffers can outlive the reader and execution handles.
/// Its host buffers remain valid after the engine shuts down.
class RecordBatch {
 public:
  RecordBatch(RecordBatch&& other) noexcept : array_(other.release()) {}
  RecordBatch& operator=(RecordBatch&& other) noexcept
  {
    if (this != &other) {
      if (array_.release) array_.release(&array_);
      array_ = other.release();
    }
    return *this;
  }
  ~RecordBatch()
  {
    if (array_.release) array_.release(&array_);
  }

  /// Borrow the Arrow array until this object is moved, released or destroyed.
  [[nodiscard]] const ArrowArray& array() const noexcept { return array_; }

  /// Transfer ownership to an Arrow consumer. The consumer must release the returned array.
  [[nodiscard]] ArrowArray release() noexcept { return std::exchange(array_, ArrowArray{}); }

 private:
  explicit RecordBatch(ArrowArray array) noexcept : array_(array) {}
  ArrowArray array_;
  friend class BatchReader;
};

/// One materialized host result. Move-only. Use from one thread at a time.
/// A reader retains the engine until destroyed, including after end of output.
class BatchReader {
 public:
  BatchReader(BatchReader&& other) noexcept : stream_(other.release()) {}
  BatchReader& operator=(BatchReader&& other) noexcept
  {
    if (this != &other) {
      if (stream_.release) stream_.release(&stream_);
      stream_ = other.release();
    }
    return *this;
  }

  /// Drop unread batches and skip new conversions. In-flight work can still finish or fail.
  ~BatchReader()
  {
    if (stream_.release) stream_.release(&stream_);
  }

  /// Transfer ownership to an Arrow consumer, which must release the stream.
  /// The stream retains the engine until released, even after end of output.
  [[nodiscard]] ArrowArrayStream release() noexcept { return std::exchange(stream_, {}); }

  /// Export an owned Arrow schema. Release it through out.release.
  [[nodiscard]] std::expected<void, Error> get_schema(ArrowSchema& out) const noexcept
  {
    out = {};
    if (!stream_.release) return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    if (int rc = stream_.get_schema(&stream_, &out)) return std::unexpected(error(rc));
    return {};
  }

  /// Wait for retirement and return a batch, or an empty optional at end of output.
  [[nodiscard]] std::expected<std::optional<RecordBatch>, Error> next() noexcept
  {
    if (!stream_.release) return std::unexpected(Error{ErrorCode::invalid_argument, {}});
    ArrowArray array{};
    if (int rc = stream_.get_next(&stream_, &array)) return std::unexpected(error(rc));
    if (!array.release) return std::nullopt;
    return RecordBatch(array);
  }

 private:
  explicit BatchReader(ArrowArrayStream stream) noexcept : stream_(stream) {}

  Error error(int rc) const noexcept
  {
    auto code = ErrorCode::internal_error;
    switch (rc) {
      case ECANCELED: code = ErrorCode::cancelled; break;
      case ENOMEM: code = ErrorCode::allocation_failure; break;
      case EIO: code = ErrorCode::source_mismatch; break;
      case EINVAL: code = ErrorCode::invalid_argument; break;
    }
    const char* message = stream_.get_last_error(&stream_);
    try {
      return {code, message ? message : ""};
    } catch (...) {
      return {code, {}};
    }
  }

  // Arrow schema access can update the stream diagnostic without advancing the reader.
  mutable ArrowArrayStream stream_;
  friend class PreparedPlan;
};

struct OutputReader {
  std::string_view name;
  BatchReader reader;
};

struct StartedExecution {
  Execution execution;
  std::vector<OutputReader> outputs;
};

}  // namespace sirius
