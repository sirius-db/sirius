// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <exception>
#include <stop_token>
#include <thread>
#include <type_traits>
#include <utility>

namespace sirius::exec {

/// Run on the execution owner, including admission, scan preparation and retirement.
/// The adapter chooses where the window and engine live. In particular a native engine
/// returned by value dies before finish(), while a borrowed fragment engine keeps its plan.
/// On execution failure, the adapter may report to the window and finish explicitly, or
/// rethrow to its own unwind path (e.g. to poison outputs before the window closes).
template <class Plan, class Open, class MakeEngine, class Collect, class OnError>
auto execute_once(Plan& plan, Open open, MakeEngine make_engine, Collect collect, OnError on_error)
{
  decltype(auto) window = open();
  try {
    decltype(auto) engine = make_engine(window);
    engine.initialize(std::move(plan));
    engine.execute();
    collect(engine);
  } catch (...) {
    on_error(window, std::current_exception());
  }
  return std::move(window).finish();
}

/// Thread creation is the commit point. Return ownership without further fallible work.
/// Publish once on this same thread, after the adapter has unwound all execution scopes.
/// The outcome stores an exception_ptr directly or as an alternative to a classified result.
template <class Run, class Publish>
[[nodiscard]] std::jthread submit_execution(Run run, Publish publish)
{
  using outcome = std::invoke_result_t<Run&, std::stop_token>;
  static_assert(std::is_nothrow_constructible_v<outcome, std::exception_ptr> &&
                std::is_nothrow_invocable_v<Publish&, outcome>);
  return std::jthread(
    [run = std::move(run), publish = std::move(publish)](std::stop_token stop) mutable noexcept {
      auto attempt = [&]() noexcept -> outcome {
        try {
          return run(stop);
        } catch (...) {
          return std::current_exception();
        }
      };
      publish(attempt());
    });
}

}  // namespace sirius::exec
