// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief An immutable, validated object-store configuration.
 *
 * Include `<sirius/object_store/config_builder.hpp>` to build one.
 */
#pragma once

#include <sirius-c/object_store/config.h>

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
/// @par Thread safety
/// Objects may be transferred between threads, including for destruction. Const operations and
/// copying may run concurrently while the source stays alive. Assignment and destruction require
/// exclusive access to that object; separate copies may be used independently on different
/// threads.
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

  ::sirius_object_store_config* handle_;
  friend class ObjectStoreConfigBuilder;
  friend class ObjectStoreRegistry;
};

}  // namespace sirius
