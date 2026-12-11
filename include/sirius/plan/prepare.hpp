// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sirius-c/plan/prepare.h>
#include <sirius/plan/plan.hpp>

#include <memory>
#include <span>

namespace sirius {

/// Placement policy for a physical plan.
class Bindings {
 public:
  /// Place the plan's logical worker on the context's first configured device.
  [[nodiscard]] static constexpr Bindings local() noexcept { return Bindings{}; }

 private:
  Bindings() = default;
};

enum class SourceCheck : sirius_source_check {
  /// Check each file only when execution opens it.
  at_open = SIRIUS_SOURCE_CHECK_AT_OPEN,
  /// Also read every bound file's footer during preparation. Execution still checks at open.
  at_prepare = SIRIUS_SOURCE_CHECK_AT_PREPARE,
};

/// Options specific to one preparation.
class PrepareOptions {
 public:
  [[nodiscard]] static constexpr PrepareOptions defaults() noexcept { return PrepareOptions{}; }
  [[nodiscard]] constexpr PrepareOptions with_source_check(SourceCheck check) const noexcept
  {
    return PrepareOptions{check};
  }

 private:
  explicit constexpr PrepareOptions(SourceCheck check = SourceCheck::at_open) noexcept
    : check_(check)
  {
  }

  SourceCheck check_;
  friend class Context;
};

/// The worker's set name and logical index. The set name is borrowed from the prepared plan.
using WorkerRef = ::sirius_worker_ref;

/// A physical plan bound to an initialized engine. Owns its plan and engine references.
class PreparedPlan {
 public:
  PreparedPlan(PreparedPlan&&) noexcept            = default;
  PreparedPlan& operator=(PreparedPlan&&) noexcept = default;

  /// Return an owning reference to the original immutable plan.
  /// Requires a live, non-moved-from PreparedPlan.
  [[nodiscard]] Plan plan() const noexcept
  {
    return Plan(sirius_prepared_plan_plan(handle_.get()));
  }

  /// Borrow the logical workers hosted by this process for the lifetime of the prepared handle.
  [[nodiscard]] std::span<const WorkerRef> local_workers() const noexcept
  {
    std::size_t count   = 0;
    const auto* workers = sirius_prepared_plan_local_workers(handle_.get(), &count);
    return {workers, count};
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
