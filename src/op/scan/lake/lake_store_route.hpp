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
  /// What a binding to an entry reports.
  struct entry_identity {
    std::string_view prefix;     ///< The authorized prefix; empty for the default store.
    std::uint64_t namespace_id;  ///< Of the set that owns the entry.
    std::uint64_t generation;    ///< Of the entry's settings; no two entries share one.
  };

  /// Entries, after equal duplicates were collapsed. Ordered longest prefix first.
  [[nodiscard]] std::size_t size() const noexcept { return _identities.size(); }
  [[nodiscard]] entry_identity identity_of(std::size_t index) const;
  /// The checked settings of an entry.
  [[nodiscard]] object_store_scope::settings const& settings_of(std::size_t index) const;
  /// What a backend that serves an entry is configured with: the entry's transport, signing, CA
  /// and credentials, copied when the set was made. The prefix routes and is not part of it.
  [[nodiscard]] std::shared_ptr<cucascade::io::object_store_config const> const& io_config_of(
    std::size_t index) const;

  store_set(store_set const&)            = delete;
  store_set& operator=(store_set const&) = delete;

 private:
  store_set() = default;  // only make_store_set() makes one: a set is always a checked one
  friend std::shared_ptr<store_set const> make_store_set(
    std::span<object_store_scope::settings const>);
  friend class route_binder;

  struct identity {
    std::uint64_t namespace_id = 0;
    std::uint64_t generation   = 0;
  };
  std::shared_ptr<object_store_scope::scope_set const> _scopes;
  std::vector<identity> _identities;  // parallel to *_scopes
  std::vector<std::shared_ptr<cucascade::io::object_store_config const>> _io_configs;  // parallel
};

/**
 * @brief Checks the settings of every store once and returns the set
 *
 * Checks required fields, the endpoint's shape, that a CA bundle is readable, the prefix's shape
 * and the options the IO backend honours. No network. Equal duplicates of one prefix collapse;
 * conflicting ones are refused.
 *
 * @throws std::invalid_argument naming the refused field, never a value. It is not a scan
 * outcome and has no phase.
 */
[[nodiscard]] std::shared_ptr<store_set const> make_store_set(
  std::span<object_store_scope::settings const> stores);

/// The routes this build can open. A test may declare one unavailable.
struct route_capabilities {
  bool http = true;
  bool rdma = false;
};

/// How one location is reached.
struct route_binding {
  bool local              = false;
  std::size_t store_index = 0;     ///< The entry of the set that serves the location.
  std::string_view prefix;         ///< Its authorized prefix; empty for the default store.
  std::uint64_t namespace_id = 0;  ///< Of the selected owner.
  std::uint64_t generation   = 0;  ///< Of its settings.
};

/// The bindings of the locations of one declaration. A location is opened only through its
/// binding: one without a binding is not opened at all.
class route_table {
 public:
  /// For data and delete locations alike.
  /// @throws lake_scan_error lake_internal for a location that was not bound
  [[nodiscard]] route_binding const& binding_for(std::string_view location) const;
  [[nodiscard]] std::size_t size() const noexcept { return _bindings.size(); }
  /// The set the remote bindings refer to; null when no store was given.
  [[nodiscard]] std::shared_ptr<store_set const> const& stores() const noexcept { return _stores; }

 private:
  friend class route_binder;
  std::shared_ptr<store_set const> _stores;  // keeps the prefixes of the bindings alive
  std::map<std::string, route_binding, std::less<>> _bindings;
};

/**
 * @brief Binds every data and delete location of @p requests to its route, without I/O
 *
 * A local file — an absolute path or a `file:` URI without an authority — gets the local
 * route. An `s3://` location gets the store with the longest authorized prefix that holds it.
 * The local route is never a substitute for a remote one that cannot be bound.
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
