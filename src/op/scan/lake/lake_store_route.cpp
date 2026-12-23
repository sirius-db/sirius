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

#include "op/scan/lake/lake_store_route.hpp"

#include "io/s3/scope_policy.hpp"
#include "object_store_scope/validation.hpp"
#include "op/scan/lake/lake_scan_catalog.hpp"
#include "op/scan/lake/lake_scan_outcome.hpp"

#include <cucascade/io/rest/rest_reactor.hpp>

#include <algorithm>
#include <atomic>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace sirius::op::scan::lake {

namespace {

std::atomic<std::uint64_t> next_namespace{1};
std::atomic<std::uint64_t> next_generation{1};

[[noreturn]] void refuse(reason why, char const* what)
{
  throw lake_scan_error(why, phase::validation, what);
}

bool same_settings(object_store_scope::settings const& a,
                   object_store_scope::settings const& b) noexcept
{
  return a.endpoint == b.endpoint && a.region == b.region && a.access_key == b.access_key &&
         a.secret_key == b.secret_key && a.session_token == b.session_token &&
         a.transport == b.transport && a.signing_mode == b.signing_mode &&
         a.ca_bundle_path == b.ca_bundle_path && a.uri_prefix == b.uri_prefix;
}

cucascade::io::object_store_config io_config_of_settings(object_store_scope::settings const& value)
{
  using config = cucascade::io::object_store_config;
  config result;
  result.endpoint        = value.endpoint;
  result.region          = value.region;
  result.access_key      = value.access_key;
  result.secret_key      = value.secret_key;
  result.session_token   = value.session_token;
  result.s3_transport    = value.transport == object_store_scope::transport_http
                             ? config::transport::HTTP
                             : config::transport::AUTO;
  result.s3_signing_mode = value.signing_mode == object_store_scope::signing_header
                             ? config::signing_mode::header
                             : config::signing_mode::presigned;
  result.ca_bundle_path  = value.ca_bundle_path;
  return result;
}

}  // namespace

store_set::entry_identity store_set::identity_of(std::size_t index) const
{
  return {settings_of(index).uri_prefix, _namespace_id, _stores[index].generation};
}

object_store_scope::settings const& store_set::settings_of(std::size_t index) const
{
  return *_scopes.at(index)->value;
}

std::shared_ptr<cucascade::io::object_store_config const> const& store_set::io_config_of(
  std::size_t index) const
{
  return _stores.at(index).config;
}

std::shared_ptr<store_set const> make_store_set(
  std::span<object_store_scope::settings const> stores)
{
  auto set = std::shared_ptr<store_set>(new store_set());
  std::unordered_map<std::string_view, object_store_scope::settings const*> prefixes;
  for (auto const& value : stores) {
    if (auto const refused = object_store_scope::check_settings(value, {})) {
      throw std::invalid_argument(std::string(refused->field) + ": " +
                                  object_store_scope::describe(*refused));
    }
    auto const [it, inserted] = prefixes.emplace(value.uri_prefix, &value);
    if (!inserted) {
      if (!same_settings(*it->second, value))
        throw std::invalid_argument("uri_prefix: two stores with different settings share it");
      continue;
    }
    set->_scopes.push_back(
      std::make_shared<object_store_scope::entry const>(object_store_scope::entry{
        std::make_shared<object_store_scope::settings const>(value), nullptr}));
  }
  // Build one immutable scope_set, not a sequence of copy-on-write publications.
  std::stable_sort(set->_scopes.begin(), set->_scopes.end(), [](auto const& a, auto const& b) {
    return a->value->uri_prefix.size() > b->value->uri_prefix.size();
  });
  set->_namespace_id = next_namespace.fetch_add(1, std::memory_order_relaxed);
  set->_stores.reserve(set->_scopes.size());
  for (auto const& entry : set->_scopes) {
    set->_stores.push_back({next_generation.fetch_add(1, std::memory_order_relaxed),
                            std::make_shared<cucascade::io::object_store_config const>(
                              io_config_of_settings(*entry->value))});
  }
  return set;
}

route_binding const& route_table::binding_for(std::string_view location) const
{
  auto const found = _bindings.find(location);
  if (found == _bindings.end())
    throw lake_scan_error(reason::lake_internal, phase::execution, "a location has no route");
  return found->second;
}

class route_binder {
 public:
  route_binder(std::shared_ptr<store_set const> const& stores, route_capabilities const& serves)
    : _serves(serves), _table(std::make_shared<route_table>())
  {
    _table->_stores = stores;
  }

  void bind(std::string const& location, std::optional<object_version> const& version)
  {
    if (!local_path_of(location).empty()) {
      if (version) refuse(reason::lake_version_local, "a version on a local file");
      _table->_bindings.insert_or_assign(location, route_binding{.local = true});
      return;
    }
    if (!sirius::io::s3::has_s3_scheme(location))
      refuse(reason::lake_location_scheme, "a location is neither a local file nor s3://");
    // Even the prefixless store requires a complete object name.
    auto const rest      = std::string_view(location).substr(5);
    auto const separator = rest.find('/');
    if (separator == std::string_view::npos || separator + 1 == rest.size() ||
        sirius::io::s3::check_bucket(rest.substr(0, separator)) !=
          sirius::io::s3::bucket_defect::none)
      refuse(reason::lake_location_unmatchable, "an object key cannot be matched byte for byte");
    auto const& stores = _table->_stores;
    if (!stores) refuse(reason::lake_store_unconfigured, "no object store serves this location");
    auto const& scopes  = stores->_scopes;
    auto const resolved = object_store_scope::resolve(scopes, location);
    if (resolved.refused)
      refuse(reason::lake_location_unmatchable, "an object key cannot be matched byte for byte");
    if (!resolved.hit)
      refuse(reason::lake_location_out_of_scope, "a location is outside every authorized prefix");
    if (!_serves.http)
      refuse(reason::lake_route_unavailable, "this build cannot open the route a store needs");
    if (version) {
      if (version->kind == version_kind::object_version_id)
        refuse(reason::lake_version_id_unserved, "objects cannot be read by version id");
      if (!cucascade::io::rest::rest_io_object::is_strong_tag(version->value))
        refuse(reason::lake_version_weak_validator, "an entity tag is weak or malformed");
    }
    auto const index =
      static_cast<std::size_t>(std::ranges::find(scopes, resolved.hit) - scopes.begin());
    auto const identity = stores->identity_of(index);
    _table->_bindings.insert_or_assign(
      location,
      route_binding{false, index, identity.prefix, identity.namespace_id, identity.generation});
  }

  std::shared_ptr<route_table const> finish() { return std::move(_table); }

 private:
  route_capabilities _serves;
  std::shared_ptr<route_table> _table;
};

std::shared_ptr<route_table const> bind_routes(std::span<request const* const> requests,
                                               std::shared_ptr<store_set const> const& stores,
                                               route_capabilities const& capabilities,
                                               scan_observer*)
{
  route_binder binder(stores, capabilities);
  for (auto const* request : requests) {
    if (!request) refuse(reason::lake_invalid_field, "a route needs a request");
    for (auto const& file : request->files())
      binder.bind(file.location, file.version);
    for (auto const& file : request->delete_files())
      binder.bind(file.location, file.version);
  }
  return binder.finish();
}

}  // namespace sirius::op::scan::lake
