/*
 * Copyright 2026, Sirius Contributors.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * See the License for the specific language governing permissions and limitations.
 */
#pragma once

#include <functional>
#include <stop_token>

namespace sirius::exec {

/// Cancellation shared by a query's host and execution window. Copies share one state;
/// cancellation is permanent and can be requested from any thread.
class cancel_token {
 public:
  void cancel() noexcept { source_.request_stop(); }
  [[nodiscard]] bool cancelled() const noexcept { return source_.stop_requested(); }

  /// Observe host cancellation without giving the listener permission to request it.
  [[nodiscard]] std::stop_token get_token() const noexcept { return source_.get_token(); }

  /// For AdmittedQuery::acquire(): admission, scan preparation and the execution owner can
  /// poll concurrently. The nonthrowing check retains its state through window retirement,
  /// even if every cancel_token is destroyed.
  [[nodiscard]] std::function<bool()> interrupt_predicate() const
  {
    return [token = get_token()]() noexcept { return token.stop_requested(); };
  }

 private:
  std::stop_source source_;
};

}  // namespace sirius::exec
