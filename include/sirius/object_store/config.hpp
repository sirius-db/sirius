// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief An immutable, validated object-store configuration.
 *
 * Include `<sirius/object_store/config_builder.hpp>` to build one.
 */
#pragma once

#include <sirius-c/error.h>
#include <sirius-c/object_store/config.h>
#include <sirius/error.hpp>

namespace sirius {

class ObjectStoreConfigBuilder;
class ObjectStoreRegistry;

/// @brief The validated settings of one object store: endpoint, region, credentials, transport,
/// signing mode and trust anchor.
///
/// A configuration is immutable and has no accessor. ObjectStoreConfigBuilder::build() produces
/// it and ObjectStoreRegistry::with_store() registers it for a URI prefix. Copies share the same
/// settings. It is a different type from `sirius::ffi::ObjectStoreConfig` in `<sirius/ffi.hpp>`.
///
/// Distinct configurations, also when they share settings, may be copied and destroyed from any
/// thread; do not assign to or destroy a configuration while another thread uses it.
class ObjectStoreConfig {
 public:
  /// Share the settings with another configuration.
  ObjectStoreConfig(const ObjectStoreConfig& other) noexcept : handle_(other.handle_)
  {
    sirius_object_store_config_retain(handle_);
  }

  /// Replace these settings with another configuration's.
  ObjectStoreConfig& operator=(const ObjectStoreConfig& other) noexcept
  {
    sirius_object_store_config_retain(other.handle_);
    sirius_object_store_config_release(handle_);
    handle_ = other.handle_;
    return *this;
  }

  /// Release this reference. A registry that holds the settings keeps them.
  ~ObjectStoreConfig() noexcept { sirius_object_store_config_release(handle_); }

 private:
  explicit ObjectStoreConfig(::sirius_object_store_config* owned) noexcept : handle_(owned) {}

  // The category comes from the status alone: if the diagnostic's text cannot be copied, the
  // message stays empty and the category stands.
  static Error error_from(::sirius_status status, ::sirius_error* diagnostic) noexcept
  {
    auto code = ErrorCode::internal_error;
    switch (status) {
      case SIRIUS_CONFIGURATION_IO: code = ErrorCode::configuration_io; break;
      case SIRIUS_MALFORMED_YAML: code = ErrorCode::malformed_yaml; break;
      case SIRIUS_INVALID_CONFIGURATION: code = ErrorCode::invalid_configuration; break;
      case SIRIUS_ALLOCATION_FAILURE: code = ErrorCode::allocation_failure; break;
      case SIRIUS_INVALID_ARGUMENT: code = ErrorCode::invalid_argument; break;
      case SIRIUS_CONTEXT_INITIALIZATION: code = ErrorCode::context_initialization; break;
      default: break;
    }
    Error error{code, {}};
    if (diagnostic != nullptr) {
      try {
        error.message.assign(sirius_error_message(diagnostic),
                             sirius_error_message_size(diagnostic));
      } catch (...) {
        error.message.clear();
      }
      sirius_error_destroy(diagnostic);
    }
    return error;
  }

  ::sirius_object_store_config* handle_;
  friend class ObjectStoreConfigBuilder;
  friend class ObjectStoreRegistry;
};

}  // namespace sirius
