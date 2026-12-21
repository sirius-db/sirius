// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Bind a physical plan to an engine. Prepare with Context::prepare() or Plan::prepare()
 * from `<sirius/context/context.hpp>`.
 */
#pragma once

#include <sirius-c/plan/prepare.h>
#include <sirius/execution/execution.hpp>
#include <sirius/plan/plan.hpp>

#include <memory>
#include <optional>

namespace sirius {

/// Execution placement for a prepared plan. Values may be copied between threads.
/// @code{.cpp}
/// auto prepared = plan->prepare(**context, sirius::Bindings::local());
/// @endcode
class Bindings {
 public:
  /// Use the context's local runtime to select GPUs when execution starts.
  /// @code{.cpp}
  /// auto bindings = sirius::Bindings::local();
  /// @endcode
  [[nodiscard]] static constexpr Bindings local() noexcept { return Bindings{}; }

 private:
  constexpr Bindings() noexcept = default;
};

/// When to check a bound Parquet file against the plan's schema. Values may be copied between
/// threads.
/// @code{.cpp}
/// auto options = sirius::PrepareOptions::defaults().with_source_check(
///   sirius::SourceCheck::at_prepare);
/// @endcode
enum class SourceCheck : sirius_source_check {
  /// Check each file only when execution opens it.
  at_open = SIRIUS_SOURCE_CHECK_AT_OPEN,
  /// Also read every bound file's footer during preparation. Execution still checks at open.
  at_prepare = SIRIUS_SOURCE_CHECK_AT_PREPARE,
};

/// Delivery policy for the plan's local output.
enum class OutputDelivery : sirius_output_delivery {
  materialized_host_arrow = SIRIUS_OUTPUT_MATERIALIZED_HOST_ARROW,
  discard                 = SIRIUS_OUTPUT_DISCARD
};

/// Options for one preparation. They change how a plan is checked, never what it computes.
/// Values may be copied between threads.
/// @code{.cpp}
/// auto options = sirius::PrepareOptions::defaults();
/// @endcode
class PrepareOptions {
 public:
  /// Check sources at open and materialize host Arrow output.
  /// @code{.cpp}
  /// auto options = sirius::PrepareOptions::defaults();
  /// @endcode
  [[nodiscard]] static constexpr PrepareOptions defaults() noexcept { return PrepareOptions{}; }
  /// Return a copy of these options with the given source check.
  /// @code{.cpp}
  /// auto options = sirius::PrepareOptions::defaults().with_source_check(
  ///   sirius::SourceCheck::at_prepare);
  /// @endcode
  [[nodiscard]] constexpr PrepareOptions with_source_check(SourceCheck check) const noexcept
  {
    auto options   = *this;
    options.check_ = check;
    return options;
  }

  /// Return a copy with the given result delivery policy.
  [[nodiscard]] constexpr PrepareOptions with_output_delivery(
    OutputDelivery delivery) const noexcept
  {
    auto options      = *this;
    options.delivery_ = delivery;
    return options;
  }

 private:
  constexpr PrepareOptions() noexcept = default;
  SourceCheck check_                  = SourceCheck::at_open;
  OutputDelivery delivery_            = OutputDelivery::materialized_host_arrow;
  friend class Context;
};

/** @brief A plan bound to an engine.
 *
 * Returned by Context::prepare() and Plan::prepare(). Retains the engine and the plan, so it
 * stays valid after the Context and the caller's Plan are destroyed. While it exists, the
 * engine counts as active for the one-engine-per-process rule of Context.
 *
 * @par Thread safety
 * Move-only. A prepared plan may be transferred between threads but must be used by one
 * thread at a time.
 */
class PreparedPlan {
 public:
  /// Take ownership from another prepared plan, leaving it moved-from.
  /// @code{.cpp}
  /// sirius::PreparedPlan owned = std::move(*prepared);
  /// @endcode
  PreparedPlan(PreparedPlan&&) noexcept = default;
  /// Release this prepared plan and take ownership from another.
  /// @code{.cpp}
  /// owned = std::move(*other);
  /// @endcode
  PreparedPlan& operator=(PreparedPlan&&) noexcept = default;
  /// Release this prepared plan. Releasing the engine's last owner shuts it down as
  /// Context's destructor does, and an unrecoverable failure terminates the process.
  /// @code{.cpp}
  /// { auto owned = std::move(*prepared); }
  /// @endcode
  ~PreparedPlan() = default;

  /// Share ownership of the plan as prepared. Requires a prepared plan that is not moved-from.
  /// @code{.cpp}
  /// auto description = prepared->plan().describe();
  /// @endcode
  [[nodiscard]] Plan plan() const noexcept
  {
    return Plan(sirius_prepared_plan_plan(handle_.get()));
  }

  /// Consume the prepared plan, lower it synchronously and dispatch execution.
  /// Materialized delivery returns one reader across the admitted GPUs. Discard returns none.
  /// Query failures are returned by BatchReader::next() and Execution::wait().
  [[nodiscard]] std::expected<StartedExecution, Error> start() && noexcept
  {
    auto* prepared              = handle_.release();
    sirius_execution* execution = nullptr;
    sirius_batch_reader* reader = nullptr;
    sirius_error* error         = nullptr;
    const auto status = sirius_prepared_plan_start(&prepared, &execution, &reader, &error);
    handle_.reset(prepared);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, error));

    StartedExecution started{Execution(execution), std::nullopt};
    if (reader) started.output.emplace(BatchReader(reader));
    return started;
  }

 private:
  explicit PreparedPlan(sirius_prepared_plan* handle) noexcept : handle_(handle) {}

  struct Release {
    void operator()(sirius_prepared_plan* handle) const noexcept
    {
      sirius_prepared_plan_destroy(handle);
    }
  };
  std::unique_ptr<sirius_prepared_plan, Release> handle_;
  friend class Context;
};

}  // namespace sirius
