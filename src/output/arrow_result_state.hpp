// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "output/host_arrow_export.hpp"
#include "transparent/replay_admission.hpp"

#include <duckdb/common/exception.hpp>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <list>
#include <mutex>
#include <optional>
#include <stop_token>
#include <utility>
#include <variant>

namespace sirius::output {

using arrow_execution_outcome =
  std::variant<std::monostate, transparent::failure_cause, std::exception_ptr>;

struct arrow_result_state {
  using batches_type = std::list<owned_arrow_array>;

  std::mutex mutex;
  std::condition_variable ready;
  batches_type batches;
  bool accepting = true;
  std::optional<arrow_execution_outcome> outcome;
  std::atomic<uint64_t> rows{0};
  std::atomic<uint64_t> batch_count{0};

  class export_permit {
   public:
    explicit export_permit(std::unique_lock<std::mutex> lock, arrow_result_state& result)
      : lock_(std::move(lock)), result_(result)
    {
      lock_.unlock();
    }
    export_permit(export_permit&&) noexcept   = default;
    export_permit& operator=(export_permit&&) = delete;

    void publish(owned_arrow_array batch)
    {
      // Allocate the queue node before taking the lock. Splicing cannot allocate.
      batches_type ready_batch;
      ready_batch.push_back(std::move(batch));
      lock_.lock();
      if (result_.accepting) result_.batches.splice(result_.batches.end(), ready_batch);
      lock_.unlock();
    }

    // A host allocation failure matters only while the stream still accepts output.
    [[nodiscard]] bool failure_is_observable()
    {
      lock_.lock();
      const bool observable = result_.accepting;
      lock_.unlock();
      return observable;
    }

   private:
    std::unique_lock<std::mutex> lock_;
    arrow_result_state& result_;
  };

  [[nodiscard]] std::optional<export_permit> try_export(std::stop_token stop)
  {
    std::unique_lock lock(mutex);
    if (!accepting) return std::nullopt;
    if (stop.stop_requested()) {
      // An attached stream must never see a successful result with a skipped batch.
      lock.unlock();
      throw duckdb::InterruptException();
    }
    return export_permit(std::move(lock), *this);
  }

  void close_reader() noexcept
  {
    batches_type unread;
    {
      std::lock_guard lock(mutex);
      accepting = false;
      unread.swap(batches);
    }
  }

  void finish(arrow_execution_outcome terminal) noexcept
  {
    batches_type abandoned;
    {
      std::lock_guard lock(mutex);
      if (!std::holds_alternative<std::monostate>(terminal)) abandoned.swap(batches);
      outcome.emplace(std::move(terminal));
    }
    ready.notify_all();
  }
};

}  // namespace sirius::output
