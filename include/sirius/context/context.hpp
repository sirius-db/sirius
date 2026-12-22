// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Construct and own an initialized Sirius engine instance.
 * Requires C++23 and standard-library support for std::expected.
 */
#pragma once

#include <sirius-c/context/context.h>
#include <sirius/context/config.hpp>
#include <sirius/error.hpp>
#include <sirius/plan/prepare.hpp>

#include <expected>
#include <memory>
#include <new>

namespace sirius {

/**
 * @brief Own the resources of an initialized Sirius engine.
 *
 * Construction resolves configuration against available hardware and starts the
 * engine. Releasing the last engine owner shuts down the engine on the releasing thread.
 *
 * Only one active Sirius engine is supported per process, including engines
 * managed by other Sirius integrations. Overlapping creation is rejected with
 * ErrorCode::context_initialization, including during initialization and teardown. Before creating
 * another engine, destroy the Context and all of its PreparedPlan, Execution, and BatchReader
 * objects that still own their handles, including readers at end of output. Release any Arrow
 * streams transferred by BatchReader::release() as well. Exported RecordBatch objects and Arrow
 * arrays own independent host memory. Multiple configurations may exist independently of the active
 * context. Destruction does not reset all process-wide settings: changing
 * `sirius.executor.downgrade.copy_chunk_bytes` after a successful creation is unsupported.
 * Spill-compression defaults are process-wide and persist after destruction or
 * failed creation; the next initialization replaces them from its configuration.
 *
 * CUDA/NVTX initialization persists even after failed creation; NVTX injection settings
 * must remain unchanged for the process lifetime.
 * Forking a process with an active engine is unsupported.
 *
 * Context has unique ownership: move its std::unique_ptr handle to transfer
 * ownership. The configuration supplied to create() need not outlive the context.
 * Do not destroy the context concurrently with its use.
 */
class Context {
 public:
  /**
   * @brief Create an initialized engine from a validated configuration.
   * @param config Requested engine settings; hardware limits are checked here.
   * @return An owned context, or an Error with code ErrorCode::context_initialization
   *         or ErrorCode::allocation_failure.
   *
   * Allocation diagnostics are best-effort and may be empty. An unrecoverable failure
   * during rollback can terminate the process, as in destruction.
   *
   * @code{.cpp}
   * #include <sirius/context/config_builder.hpp>
   * #include <sirius/context/context.hpp>
   * #include <iostream>
   *
   * int main()
   * {
   *   auto config = sirius::ContextConfigBuilder{}.build();
   *   if (!config) {
   *     std::cerr << config.error().message << '\n';
   *     return 1;
   *   }
   *   auto context = sirius::Context::create(*config);
   *   if (!context) {
   *     std::cerr << context.error().message << '\n';
   *     return 1;
   *   }
   * }
   * @endcode
   */
  [[nodiscard]] static std::expected<std::unique_ptr<Context>, Error> create(
    const ContextConfig& config) noexcept
  {
    try {
      // Allocate the consumer's wrapper before starting the engine.
      auto context             = std::unique_ptr<Context>(new Context);
      sirius_error* diagnostic = nullptr;
      auto status = sirius_context_create(config.handle_, &context->handle_, &diagnostic);
      if (status != SIRIUS_SUCCESS) { return std::unexpected(Error::from_c(status, diagnostic)); }
      return context;
    } catch (const std::bad_alloc&) {
      return std::unexpected(Error{ErrorCode::allocation_failure, {}});
    }
  }

  /// Release this handle's engine reference without throwing.
  /// An unrecoverable failure to stop workers or destroy resources terminates the process.
  ///
  /// @code{.cpp}
  /// #include <sirius/context/config_builder.hpp>
  /// #include <sirius/context/context.hpp>
  ///
  /// auto config = sirius::ContextConfigBuilder{}.build();
  /// if (config) {
  ///   auto context = sirius::Context::create(*config);
  ///   // Use the context if creation succeeded.
  /// } // The owned context is destroyed on leaving this scope.
  /// @endcode
  ~Context() noexcept { sirius_context_destroy(handle_); }

  /**
   * @brief Check that the engine can run a plan and bind its resources.
   * @param plan The plan to prepare. The prepared plan retains it.
   * @param bindings How the runtime places workers when execution starts.
   * @return A prepared plan, or an Error with code:
   *         - ErrorCode::unsupported if the plan has a node or source the engine cannot run;
   *         - ErrorCode::binding_mismatch if a resource cannot be bound;
   *         - ErrorCode::allocation_failure if memory runs out;
   *         - ErrorCode::internal_error if the engine has failed and can no longer run
   *           plans, or on an unexpected failure.
   *
   * The plan root must be an explicit named output terminal over a local Parquet scan
   * with optional filters. Preparation resolves relative scan paths against the working directory,
   * and never changes the plan, opens files, builds operators or admits a query. The same as
   * prepare_with() with PrepareOptions::defaults().
   *
   * @code{.cpp}
   * auto prepared = (*context)->prepare(*plan, sirius::Bindings::local());
   * if (!prepared) return std::unexpected(prepared.error());
   * @endcode
   */
  [[nodiscard]] std::expected<PreparedPlan, Error> prepare(const Plan& plan,
                                                           Bindings bindings) const noexcept
  {
    return prepare_with(plan, bindings, PrepareOptions::defaults());
  }

  /**
   * @brief Prepare a plan with explicit options.
   * @param plan The plan to prepare. The prepared plan retains it.
   * @param bindings How the runtime places workers when execution starts.
   * @param options How to check the plan's sources.
   * @return A prepared plan, or an Error as for prepare(). With SourceCheck::at_prepare, a
   *         bound file that cannot be read or does not match the plan's schema returns
   *         ErrorCode::source_mismatch. An unknown SourceCheck value returns
   *         ErrorCode::invalid_argument.
   *
   * @code{.cpp}
   * auto options = sirius::PrepareOptions::defaults().with_source_check(
   *   sirius::SourceCheck::at_prepare);
   * auto prepared = (*context)->prepare_with(*plan, sirius::Bindings::local(), options);
   * @endcode
   */
  [[nodiscard]] std::expected<PreparedPlan, Error> prepare_with(
    const Plan& plan, Bindings bindings, PrepareOptions options) const noexcept
  {
    static_cast<void>(bindings);  // Bindings::local() is the only placement.
    sirius_error* diagnostic         = nullptr;
    sirius_bindings* bindings_handle = nullptr;
    auto status                      = sirius_bindings_local(&bindings_handle, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    std::unique_ptr<sirius_bindings, decltype(&sirius_bindings_destroy)> owned_bindings{
      bindings_handle, sirius_bindings_destroy};

    sirius_prepare_options* options_handle = nullptr;
    status                                 = sirius_prepare_options_create_with_output_delivery(
      static_cast<sirius_source_check>(options.check_),
      static_cast<sirius_output_delivery>(options.delivery_),
      &options_handle,
      &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    std::unique_ptr<sirius_prepare_options, decltype(&sirius_prepare_options_destroy)>
      owned_options{options_handle, sirius_prepare_options_destroy};

    sirius_prepared_plan* prepared = nullptr;
    status                         = sirius_context_prepare_with(
      handle_, plan.handle_, owned_bindings.get(), owned_options.get(), &prepared, &diagnostic);
    if (status != SIRIUS_SUCCESS) return std::unexpected(Error::from_c(status, diagnostic));
    return PreparedPlan(prepared);
  }

  Context(const Context&)            = delete;
  Context& operator=(const Context&) = delete;
  Context(Context&&)                 = delete;
  Context& operator=(Context&&)      = delete;

 private:
  Context() noexcept        = default;
  ::sirius_context* handle_ = nullptr;
};

inline std::expected<PreparedPlan, Error> Plan::prepare(const Context& context,
                                                        Bindings bindings) const noexcept
{
  return context.prepare(*this, bindings);
}

inline std::expected<PreparedPlan, Error> Plan::prepare_with(const Context& context,
                                                             Bindings bindings,
                                                             PrepareOptions options) const noexcept
{
  return context.prepare_with(*this, bindings, options);
}

}  // namespace sirius
