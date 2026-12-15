// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Immutable registries that map URI prefixes to object-store configurations.
 *
 * Requires C++23 and the monadic operations of std::expected (`__cpp_lib_expected >= 202211L`).
 */
#pragma once

#include <sirius-c/object_store/registry.h>
#include <sirius/error.hpp>
#include <sirius/object_store/config.hpp>

#include <expected>
#include <new>
#include <stdexcept>
#include <string_view>

#if !defined(__cpp_lib_expected) || __cpp_lib_expected < 202211L
#error "sirius::ObjectStoreRegistry requires the monadic operations of std::expected"
#endif

namespace sirius {

/// @brief An immutable list of object stores. A store is a URI prefix and the configuration that
/// serves the URIs under it.
///
/// Every registry is complete: the empty registry means that no store is configured.
/// with_store() returns a new registry with one store added or replaced and leaves this one
/// unchanged. No member returns a store, a prefix or a count. A registry reads no file and
/// consults no I/O backend: whether a CA bundle can be read and whether a transport is available
/// is checked where the registry is used. No engine API consumes a registry yet; see
/// [#2461](https://github.com/sirius-db/sirius/issues/2461).
///
/// The default constructor may throw; with_store() reports failures as sirius::Error.
///
/// @par Thread safety
/// Objects may be transferred between threads, including for destruction. Const operations and
/// copying may run concurrently while the source stays alive. Assignment and destruction require
/// exclusive access to that object; separate copies may be used independently on different
/// threads.
///
/// @code{.cpp}
/// #include <sirius/object_store/registry.hpp>
///
/// std::expected<sirius::ObjectStoreRegistry, sirius::Error> make_registry(
///   const sirius::ObjectStoreConfig& config)
/// {
///   return sirius::ObjectStoreRegistry{}.with_store("s3://bucket/data/", config);
/// }
/// @endcode
class ObjectStoreRegistry {
 public:
  /// Create the empty registry.
  /// @throws std::bad_alloc if registry storage cannot be allocated.
  /// @throws std::runtime_error for an unexpected implementation failure.
  ObjectStoreRegistry()
  {
    ::sirius_error* diagnostic = nullptr;
    auto status                = sirius_object_store_registry_create(&handle_, &diagnostic);
    if (status != SIRIUS_SUCCESS) {
      auto error = Error::from_c(status, diagnostic);
      if (error.code == ErrorCode::allocation_failure) { throw std::bad_alloc{}; }
      throw std::runtime_error(error.message);
    }
  }

  /// Share the stores with another registry.
  ObjectStoreRegistry(const ObjectStoreRegistry& other) noexcept : handle_(other.handle_)
  {
    sirius_object_store_registry_retain(handle_);
  }

  /// Replace these stores with another registry's.
  ObjectStoreRegistry& operator=(const ObjectStoreRegistry& other) noexcept
  {
    sirius_object_store_registry_retain(other.handle_);
    sirius_object_store_registry_release(handle_);
    handle_ = other.handle_;
    return *this;
  }

  /// Release the registry without affecting registries derived from it.
  ~ObjectStoreRegistry() noexcept { sirius_object_store_registry_release(handle_); }

  /// Derive a registry in which @p config is the store for @p uri_prefix.
  ///
  /// See [sirius_object_store_registry_with_store in the C reference](../c/registry_8h.html) for
  /// the prefix grammar and the rules by which a registry matches a URI.
  ///
  /// A store the registry already holds for the same prefix bytes is replaced; the other stores
  /// are kept. The registry keeps its own copy of the configuration's settings, so one
  /// configuration can serve several prefixes.
  ///
  /// @return A new registry, otherwise an Error with code ErrorCode::invalid_configuration for a
  ///         prefix that violates that grammar, ErrorCode::invalid_argument for a prefix that
  ///         holds a NUL byte, ErrorCode::allocation_failure or ErrorCode::internal_error. For
  ///         ErrorCode::invalid_configuration, a nonempty diagnostic names `uri_prefix` and the
  ///         reason. Diagnostics do not echo the supplied value.
  [[nodiscard]] std::expected<ObjectStoreRegistry, Error> with_store(
    std::string_view uri_prefix, const ObjectStoreConfig& config) const noexcept
  {
    ::sirius_object_store_registry* next = nullptr;
    ::sirius_error* diagnostic           = nullptr;
    auto status                          = sirius_object_store_registry_with_store(
      handle_, uri_prefix.data(), uri_prefix.size(), config.handle_, &next, &diagnostic);
    if (status != SIRIUS_SUCCESS) { return std::unexpected(Error::from_c(status, diagnostic)); }
    // Created inside the result, the new registry adopts the handle without a retain.
    return std::expected<::sirius_object_store_registry*, Error>(next).transform(
      [](::sirius_object_store_registry* owned) noexcept { return ObjectStoreRegistry(owned); });
  }

 private:
  explicit ObjectStoreRegistry(::sirius_object_store_registry* owned) noexcept : handle_(owned) {}

  ::sirius_object_store_registry* handle_ = nullptr;
};

}  // namespace sirius
