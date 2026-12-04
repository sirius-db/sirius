// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Assemble and validate immutable object-store configurations.
 *
 * Requires C++23 and the monadic operations of std::expected (`__cpp_lib_expected >= 202211L`).
 */
#pragma once

#include <sirius-c/object_store/config_builder.h>
#include <sirius/error.hpp>
#include <sirius/object_store/config.hpp>

#include <expected>
#include <new>
#include <stdexcept>
#include <string_view>
#include <utility>

#if !defined(__cpp_lib_expected) || __cpp_lib_expected < 202211L
#error "sirius::ObjectStoreConfigBuilder requires the monadic operations of std::expected"
#endif

namespace sirius {

/// @brief The wire transport of an object store.
enum class ObjectStoreTransport : ::sirius_object_store_transport {
  /// No preference.
  automatic = SIRIUS_OBJECT_STORE_TRANSPORT_AUTO,
  /// HTTP or HTTPS.
  http = SIRIUS_OBJECT_STORE_TRANSPORT_HTTP,
  /// S3 over RDMA.
  rdma = SIRIUS_OBJECT_STORE_TRANSPORT_RDMA,
};

/// @brief Where SigV4 authentication travels.
enum class ObjectStoreSigningMode : ::sirius_object_store_signing_mode {
  /// In the URL query.
  presigned = SIRIUS_OBJECT_STORE_SIGNING_PRESIGNED,
  /// In the `Authorization` header.
  header = SIRIUS_OBJECT_STORE_SIGNING_HEADER,
};

/// @brief An immutable, possibly incomplete set of object-store settings.
///
/// A new builder has empty text settings, ObjectStoreTransport::automatic and
/// ObjectStoreSigningMode::presigned. Each `with_` member returns a new builder with one setting
/// replaced and leaves this one unchanged; no member returns a setting. Text is taken as the
/// bytes of the view: nothing is trimmed and no terminator is needed.
///
/// The default constructor may throw. A `with_` member checks only its argument: it fails with
/// ErrorCode::invalid_argument for a view that holds a NUL byte or a selector that is not a
/// declared enumerator, with ErrorCode::allocation_failure, or with ErrorCode::internal_error.
/// The settings themselves are validated by build(), not when they are supplied. Diagnostics do
/// not echo caller-supplied settings.
///
/// @par Thread safety
/// Objects may be transferred between threads, including for destruction. Const operations and
/// copying may run concurrently while the source stays alive. Assignment and destruction require
/// exclusive access to that object; separate copies may be used independently on different
/// threads.
///
/// @code{.cpp}
/// #include <sirius/object_store/config_builder.hpp>
///
/// std::expected<sirius::ObjectStoreConfig, sirius::Error> make_store_config()
/// {
///   sirius::ObjectStoreConfigBuilder builder;
///   auto endpoint = builder.with_endpoint("https://s3.example.com");
///   if (!endpoint) { return std::unexpected(std::move(endpoint).error()); }
///   auto region = endpoint->with_region("us-east-1");
///   if (!region) { return std::unexpected(std::move(region).error()); }
///   auto access = region->with_access_key("example-access-key");
///   if (!access) { return std::unexpected(std::move(access).error()); }
///   auto secret = access->with_secret_key("example-secret-key");
///   if (!secret) { return std::unexpected(std::move(secret).error()); }
///   return secret->build();
/// }
/// @endcode
class ObjectStoreConfigBuilder {
 public:
  /// Start with no settings.
  /// @throws std::bad_alloc if builder storage cannot be allocated.
  /// @throws std::runtime_error for an unexpected implementation failure.
  ObjectStoreConfigBuilder()
  {
    ::sirius_error* diagnostic = nullptr;
    auto status                = sirius_object_store_config_builder_create(&handle_, &diagnostic);
    if (status != SIRIUS_SUCCESS) {
      auto error = Error::from_c(status, diagnostic);
      if (error.code == ErrorCode::allocation_failure) { throw std::bad_alloc{}; }
      throw std::runtime_error(error.message);
    }
  }

  /// Share the current settings with another builder.
  ObjectStoreConfigBuilder(const ObjectStoreConfigBuilder& other) noexcept : handle_(other.handle_)
  {
    sirius_object_store_config_builder_retain(handle_);
  }

  /// Replace these settings with another builder's.
  ObjectStoreConfigBuilder& operator=(const ObjectStoreConfigBuilder& other) noexcept
  {
    sirius_object_store_config_builder_retain(other.handle_);
    sirius_object_store_config_builder_release(handle_);
    handle_ = other.handle_;
    return *this;
  }

  /// Release the builder without affecting builders or configurations derived from it.
  ~ObjectStoreConfigBuilder() noexcept { sirius_object_store_config_builder_release(handle_); }

  /// Replace the service endpoint. Required by build(), where it must be `http://host[:port]` or
  /// `https://host[:port]`: no path, query, fragment or user-info, no spaces or control bytes,
  /// and a port, if given, in 1..65535.
  [[nodiscard]] std::expected<ObjectStoreConfigBuilder, Error> with_endpoint(
    std::string_view endpoint) const noexcept
  {
    return derive(
      sirius_object_store_config_builder_with_endpoint, endpoint.data(), endpoint.size());
  }

  /// Replace the SigV4 signing region. Required by build().
  [[nodiscard]] std::expected<ObjectStoreConfigBuilder, Error> with_region(
    std::string_view region) const noexcept
  {
    return derive(sirius_object_store_config_builder_with_region, region.data(), region.size());
  }

  /// Replace the access key. Required by build().
  [[nodiscard]] std::expected<ObjectStoreConfigBuilder, Error> with_access_key(
    std::string_view access_key) const noexcept
  {
    return derive(
      sirius_object_store_config_builder_with_access_key, access_key.data(), access_key.size());
  }

  /// Replace the secret key. Required by build().
  [[nodiscard]] std::expected<ObjectStoreConfigBuilder, Error> with_secret_key(
    std::string_view secret_key) const noexcept
  {
    return derive(
      sirius_object_store_config_builder_with_secret_key, secret_key.data(), secret_key.size());
  }

  /// Replace the session token of temporary credentials. Empty for long-lived keys.
  [[nodiscard]] std::expected<ObjectStoreConfigBuilder, Error> with_session_token(
    std::string_view session_token) const noexcept
  {
    return derive(sirius_object_store_config_builder_with_session_token,
                  session_token.data(),
                  session_token.size());
  }

  /// Replace the path of the PEM CA bundle that verifies the endpoint's TLS certificate. Empty
  /// selects the system trust store. build() does not open the path.
  [[nodiscard]] std::expected<ObjectStoreConfigBuilder, Error> with_ca_bundle_path(
    std::string_view ca_bundle_path) const noexcept
  {
    return derive(sirius_object_store_config_builder_with_ca_bundle_path,
                  ca_bundle_path.data(),
                  ca_bundle_path.size());
  }

  /// Replace the transport. Whether an I/O backend serves it is not checked here.
  [[nodiscard]] std::expected<ObjectStoreConfigBuilder, Error> with_transport(
    ObjectStoreTransport transport) const noexcept
  {
    return derive(sirius_object_store_config_builder_with_transport, std::to_underlying(transport));
  }

  /// Replace where SigV4 authentication travels.
  [[nodiscard]] std::expected<ObjectStoreConfigBuilder, Error> with_signing_mode(
    ObjectStoreSigningMode signing_mode) const noexcept
  {
    return derive(sirius_object_store_config_builder_with_signing_mode,
                  std::to_underlying(signing_mode));
  }

  /// Check the settings and produce a configuration without reading files, contacting the
  /// endpoint or consulting an I/O backend. The endpoint, region, access key and secret key are
  /// checked in that order. The builder is not consumed, and the configuration outlives it.
  /// @return A configuration, otherwise an Error with code ErrorCode::invalid_configuration for
  ///         the first setting that fails its check, ErrorCode::allocation_failure or
  ///         ErrorCode::internal_error. For ErrorCode::invalid_configuration, a nonempty
  ///         diagnostic names the setting and the reason. Diagnostics do not echo the supplied
  ///         value.
  [[nodiscard]] std::expected<ObjectStoreConfig, Error> build() const noexcept
  {
    ::sirius_object_store_config* config = nullptr;
    ::sirius_error* diagnostic           = nullptr;
    auto status = sirius_object_store_config_builder_build(handle_, &config, &diagnostic);
    if (status != SIRIUS_SUCCESS) { return std::unexpected(Error::from_c(status, diagnostic)); }
    // Created inside the result, the configuration adopts the handle without a retain.
    return std::expected<::sirius_object_store_config*, Error>(config).transform(
      [](::sirius_object_store_config* owned) noexcept { return ObjectStoreConfig(owned); });
  }

 private:
  explicit ObjectStoreConfigBuilder(::sirius_object_store_config_builder* owned) noexcept
    : handle_(owned)
  {
  }

  template <typename Derivation, typename... Args>
  [[nodiscard]] std::expected<ObjectStoreConfigBuilder, Error> derive(Derivation derivation,
                                                                      Args... args) const noexcept
  {
    ::sirius_object_store_config_builder* next = nullptr;
    ::sirius_error* diagnostic                 = nullptr;
    auto status                                = derivation(handle_, args..., &next, &diagnostic);
    if (status != SIRIUS_SUCCESS) { return std::unexpected(Error::from_c(status, diagnostic)); }
    return std::expected<::sirius_object_store_config_builder*, Error>(next).transform(
      [](::sirius_object_store_config_builder* owned) noexcept {
        return ObjectStoreConfigBuilder(owned);
      });
  }

  ::sirius_object_store_config_builder* handle_ = nullptr;
};

}  // namespace sirius
