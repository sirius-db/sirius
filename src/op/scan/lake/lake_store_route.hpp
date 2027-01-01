/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "object_store_scope/scope.hpp"
#include "object_store_scope/settings.hpp"
#include "op/scan/lake/lake_scan_request.hpp"

#include <cucascade/io/object_store_config.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sirius::op::scan::lake {

struct scan_observer;

/// The object stores a host authorizes for its scans: checked once, immutable, shared.
class store_set {
 public:
  struct entry_identity {
    std::string_view prefix;     ///< The authorized prefix; empty for the default store.
    std::uint64_t namespace_id;  ///< Of the set that owns the entry.
    std::uint64_t generation;    ///< Of the entry's settings; no two entries share one.
  };

  /// Distinct entries in longest-prefix-first order.
  [[nodiscard]] std::size_t size() const noexcept { return _stores.size(); }
  [[nodiscard]] entry_identity identity_of(std::size_t index) const;
  [[nodiscard]] object_store_scope::settings const& settings_of(std::size_t index) const;
  /// Shared by bindings of this entry, never by two entries. Excludes the routing prefix.
  [[nodiscard]] std::shared_ptr<cucascade::io::object_store_config const> const& io_config_of(
    std::size_t index) const;

  store_set(store_set const&)            = delete;
  store_set& operator=(store_set const&) = delete;

 private:
  store_set() = default;
  friend std::shared_ptr<store_set const> make_store_set(
    std::span<object_store_scope::settings const>);
  friend class route_binder;

  struct store {
    std::uint64_t generation;
    std::shared_ptr<cucascade::io::object_store_config const> config;
  };
  std::uint64_t _namespace_id;
  object_store_scope::scope_set _scopes;
  std::vector<store> _stores;  // parallel to _scopes
};

/**
 * @brief Checks the settings of every store once and returns the set
 *
 * Checks the local CA bundle path, not a snapshot of the trust file. No network.
 * Equal duplicates of one prefix collapse; conflicting ones are refused.
 *
 * @throws std::invalid_argument naming the refused field, never a value.
 */
[[nodiscard]] std::shared_ptr<store_set const> make_store_set(
  std::span<object_store_scope::settings const> stores);

/// The routes this build can open. A test may declare one unavailable.
struct route_capabilities {
  bool http = true;
};

struct route_binding {
  bool local              = false;
  std::size_t store_index = 0;     ///< The entry of the set that serves the location.
  std::string_view prefix;         ///< Its authorized prefix; empty for the default store.
  std::uint64_t namespace_id = 0;  ///< Of the selected owner.
  std::uint64_t generation   = 0;  ///< Of its settings.
};

/// Shared by all scans in a batch, including those bound before its retirement.
class route_table {
 public:
  /// @throws lake_scan_error lake_internal for a location that was not bound
  [[nodiscard]] route_binding const& binding_for(std::string_view location) const;
  [[nodiscard]] std::size_t size() const noexcept { return _bindings.size(); }
  [[nodiscard]] std::shared_ptr<store_set const> const& stores() const noexcept { return _stores; }

 private:
  friend class route_binder;
  std::shared_ptr<store_set const> _stores;  // keeps the prefixes of the bindings alive
  std::map<std::string, route_binding, std::less<>> _bindings;
};

/**
 * @brief Binds every data and delete location of @p requests to its route, without I/O
 *
 * An absolute path or an authority-free `file:` URI gets the local route. An `s3://`
 * location gets its longest matching prefix or the explicitly supplied default.
 *
 * @throws lake_scan_error in phase validation: lake_store_unconfigured, lake_location_scheme,
 * lake_version_local, lake_location_unmatchable, lake_location_out_of_scope,
 * lake_route_unavailable, lake_version_weak_validator, lake_version_id_unserved. No text of an
 * error holds a location, a key, a tag or a credential.
 */
[[nodiscard]] std::shared_ptr<route_table const> bind_routes(
  std::span<request const* const> requests,
  std::shared_ptr<store_set const> const& stores,
  route_capabilities const& capabilities = {},
  scan_observer* observer                = nullptr);

}  // namespace sirius::op::scan::lake
