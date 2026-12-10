// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
// Keep the public includes in the opposite order from the consumer's main.
// clang-format off
#include <sirius/object_store/registry.hpp>
#include <sirius/object_store/config_builder.hpp>
#include <sirius/object_store/config.hpp>
// clang-format on

#include <cstdint>
#include <expected>
#include <string_view>
#include <type_traits>
#include <utility>

namespace {
using B = sirius::ObjectStoreConfigBuilder;
using C = sirius::ObjectStoreConfig;
using R = sirius::ObjectStoreRegistry;
using T = sirius::ObjectStoreTransport;
using S = sirius::ObjectStoreSigningMode;
template <class U>
using result = std::expected<U, sirius::Error>;
template <class U>
constexpr bool value = std::is_nothrow_copy_constructible_v<U> &&
                       std::is_nothrow_copy_assignable_v<U> && std::is_nothrow_destructible_v<U>;
static_assert(value<B> && value<C> && value<R>);
static_assert(!std::is_default_constructible_v<C>);
static_assert(std::is_default_constructible_v<B> && !std::is_nothrow_default_constructible_v<B>);
static_assert(std::is_default_constructible_v<R> && !std::is_nothrow_default_constructible_v<R>);
static_assert(std::is_same_v<std::underlying_type_t<T>, std::uint32_t>);
static_assert(std::is_same_v<std::underlying_type_t<S>, std::uint32_t>);
static_assert(std::to_underlying(T::automatic) == SIRIUS_OBJECT_STORE_TRANSPORT_AUTO);
static_assert(std::to_underlying(T::http) == SIRIUS_OBJECT_STORE_TRANSPORT_HTTP);
static_assert(std::to_underlying(T::rdma) == SIRIUS_OBJECT_STORE_TRANSPORT_RDMA);
static_assert(std::to_underlying(S::presigned) == SIRIUS_OBJECT_STORE_SIGNING_PRESIGNED);
static_assert(std::to_underlying(S::header) == SIRIUS_OBJECT_STORE_SIGNING_HEADER);
template <auto Member, class U, class V, class... Args>
constexpr bool signature =
  std::is_same_v<decltype(Member), result<V> (U::*)(Args...) const noexcept> &&
  noexcept((std::declval<U const&>().*Member)(std::declval<Args>()...));
static_assert(signature<&B::with_endpoint, B, B, std::string_view>);
static_assert(signature<&B::with_region, B, B, std::string_view>);
static_assert(signature<&B::with_access_key, B, B, std::string_view>);
static_assert(signature<&B::with_secret_key, B, B, std::string_view>);
static_assert(signature<&B::with_session_token, B, B, std::string_view>);
static_assert(signature<&B::with_ca_bundle_path, B, B, std::string_view>);
static_assert(signature<&B::with_transport, B, B, T>);
static_assert(signature<&B::with_signing_mode, B, B, S>);
static_assert(signature<&B::build, B, C>);
static_assert(signature<&R::with_store, R, R, std::string_view, C const&>);
}  // namespace

bool register_again(sirius::ObjectStoreRegistry const& r, sirius::ObjectStoreConfig const& c)
{
  return r.with_store({}, c).has_value();
}
