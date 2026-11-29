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

namespace sirius {

/// @brief An immutable list of object stores. A store is a URI prefix and the configuration that
/// serves the URIs under it.
///
/// Every registry is complete: the empty registry means that no store is configured.
/// with_store() returns a new registry with one store added or replaced and leaves this one
/// unchanged. No member returns a store, a prefix or a count. A registry reads no file and
/// consults no I/O backend: whether a CA bundle can be read and whether a transport is available
/// is checked where the registry is used.
///
/// The default constructor may throw; with_store() reports failures as sirius::Error.
///
/// Distinct registries, also when they share stores, may be copied, derived from and destroyed
/// from any thread; do not assign to or destroy a registry while another thread uses it.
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
      auto error = ObjectStoreConfig::error_from(status, diagnostic);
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
  /// A nonempty prefix must have the form `s3://bucket/` or `s3://bucket/prefix/`, with the
  /// `s3://` scheme in lowercase. The bucket must consist of one or more ASCII letters, digits,
  /// `.`, `_` or `-` and must not be `.` or `..`. The prefix must not contain `?` or `#`. Each
  /// segment after the bucket must be nonempty and followed by `/`; it must not be `.` or `..`
  /// or contain a `%` byte. The empty prefix is valid.
  ///
  /// A store the registry already holds for the same prefix bytes is replaced; the other stores
  /// are kept. The registry keeps its own copy of the configuration's settings, so one
  /// configuration can serve several prefixes.
  ///
  /// With at least one store registered, the matcher refuses an empty key after the bucket/key
  /// separator, a trailing slash, an empty, `.` or `..` key segment, or any literal `%` byte in
  /// the key. This applies even when the empty prefix is the only entry. No key bytes are
  /// decoded or rewritten. Otherwise the longest matching prefix wins; only the lookup URI's
  /// scheme is compared without regard to ASCII case. The empty prefix, if registered, is a
  /// fallback only for URIs beginning with `s3://` in either ASCII case.
  ///
  /// @return A new registry, otherwise an Error with code ErrorCode::invalid_configuration for a
  ///         prefix that violates the rules above, ErrorCode::invalid_argument for a prefix that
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
    if (status != SIRIUS_SUCCESS) {
      return std::unexpected(ObjectStoreConfig::error_from(status, diagnostic));
    }
    // Created inside the result, the new registry adopts the handle without a retain.
    return std::expected<::sirius_object_store_registry*, Error>(next).transform(
      [](::sirius_object_store_registry* owned) noexcept { return ObjectStoreRegistry(owned); });
  }

 private:
  explicit ObjectStoreRegistry(::sirius_object_store_registry* owned) noexcept : handle_(owned) {}

  ::sirius_object_store_registry* handle_ = nullptr;
};

}  // namespace sirius
