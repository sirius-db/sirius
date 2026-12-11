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

namespace sirius {

/**
 * @brief Own the resources of an initialized Sirius engine.
 *
 * Construction resolves configuration against available hardware and starts the
 * engine. Destruction releases its resources. There is no partially initialized
 * public state and no explicit initialization or shutdown operation.
 *
 * Only one active Sirius engine context is supported per process, including
 * contexts managed by other Sirius integrations. This restriction is not enforced:
 * callers must ensure context lifetimes do not overlap. Constructing another
 * context may succeed, but shared runtime resources can interfere with each other.
 * Multiple configurations may exist independently of the active context.
 * Destruction does not reset all process-wide settings: changing
 * `sirius.executor.downgrade.copy_chunk_bytes` after a successful creation is unsupported.
 * Spill-compression defaults are process-wide and persist after destruction or
 * failed creation; the next initialization replaces them from its configuration.
 *
 * CUDA/NVTX initialization persists even after failed creation; NVTX injection settings
 * must remain unchanged for the process lifetime.
 * Forking a process with an active context is unsupported.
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
  /// Prepared plans retain the engine until the last owner releases it.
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

  /// Bind a builder-created physical plan without opening files or admitting a query.
  [[nodiscard]] std::expected<PreparedPlan, Error> prepare(const Plan& plan,
                                                           Bindings bindings) const noexcept
  {
    return prepare_with(plan, bindings, PrepareOptions::defaults());
  }

  /// Bind a physical plan and apply the selected Parquet footer verification policy.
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
    status                                 = sirius_prepare_options_create(
      static_cast<sirius_source_check>(options.check_), &options_handle, &diagnostic);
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
