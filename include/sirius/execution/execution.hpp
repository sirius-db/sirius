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
  BatchReader(BatchReader&&) noexcept            = default;
  BatchReader& operator=(BatchReader&&) noexcept = default;

  /// Drop unread batches and stop output materialization. The execution continues.
  ~BatchReader() = default;

  /// Export an owned Arrow schema. Release it through out.release.
  [[nodiscard]] std::expected<void, Error> get_schema(ArrowSchema& out) const noexcept
  {
    sirius_error* error = nullptr;
    const auto status   = sirius_batch_reader_get_schema(handle_.get(), &out, &error);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, error));
    return {};
  }

  /// Return the next batch, or an empty optional at end of output. In this version,
  /// results are materialized and reads wait for retirement.
  [[nodiscard]] std::expected<std::optional<RecordBatch>, Error> next() noexcept
  {
    ArrowArray array{};
    sirius_error* error = nullptr;
    const auto status   = sirius_batch_reader_next(handle_.get(), &array, &error);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, error));
    if (!array.release) return std::nullopt;
    return RecordBatch(array);
  }

 private:
  explicit BatchReader(sirius_batch_reader* handle) noexcept : handle_(handle) {}

  struct Release {
    void operator()(sirius_batch_reader* handle) const noexcept
    {
      sirius_batch_reader_destroy(handle);
    }
  };
  std::unique_ptr<sirius_batch_reader, Release> handle_;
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
