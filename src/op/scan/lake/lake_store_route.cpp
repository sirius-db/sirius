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

#include "object_store_scope/validation.hpp"
#include "op/scan/lake/lake_scan_catalog.hpp"
#include "op/scan/lake/lake_scan_outcome.hpp"

#include <atomic>
#include <cctype>
#include <optional>
#include <stdexcept>
#include <utility>

namespace sirius::op::scan::lake {

namespace {

// What the IO backend of this build honours.
constexpr object_store_scope::capabilities io_backend{};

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

bool is_s3(std::string_view location) noexcept
{
  constexpr std::string_view scheme = "s3://";
  if (location.size() < scheme.size()) return false;
  for (std::size_t i = 0; i < scheme.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(location[i])) !=
        static_cast<unsigned char>(scheme[i]))
      return false;
  }
  return true;
}

cucascade::io::object_store_config io_config_of_settings(object_store_scope::settings const& value)
{
  using config = cucascade::io::object_store_config;
  config result;
  result.endpoint      = value.endpoint;
  result.region        = value.region;
  result.access_key    = value.access_key;
  result.secret_key    = value.secret_key;
  result.session_token = value.session_token;
  result.s3_transport =
    value.transport == object_store_scope::transport_http   ? config::transport::HTTP
    : value.transport == object_store_scope::transport_rdma ? config::transport::RDMA
                                                            : config::transport::AUTO;
  result.s3_signing_mode = value.signing_mode == object_store_scope::signing_header
                             ? config::signing_mode::header
                             : config::signing_mode::presigned;
  result.ca_bundle_path  = value.ca_bundle_path;
  return result;
}

/// A strong entity tag: a quoted string without a quote inside and without the weak prefix.
bool is_strong_tag(std::string_view tag) noexcept
{
  if (tag.size() < 2 || tag.front() != '"' || tag.back() != '"') return false;
  // Between the quotes: 0x21, 0x23 to 0x7E, or 0x80 and above. No space, quote, control or DEL.
  for (auto const c : tag.substr(1, tag.size() - 2)) {
    auto const byte = static_cast<unsigned char>(c);
    if (byte != 0x21 && !(byte >= 0x23 && byte <= 0x7E) && byte < 0x80) return false;
  }
  return true;
}

}  // namespace

store_set::entry_identity store_set::identity_of(std::size_t index) const
{
  auto const& id = _identities.at(index);
  return {(*_scopes)[index]->value->uri_prefix, id.namespace_id, id.generation};
}

object_store_scope::settings const& store_set::settings_of(std::size_t index) const
{
  return *_scopes->at(index)->value;
}

std::shared_ptr<cucascade::io::object_store_config const> const& store_set::io_config_of(
  std::size_t index) const
{
  return _io_configs.at(index);
}

std::shared_ptr<store_set const> make_store_set(
  std::span<object_store_scope::settings const> stores)
{
  auto scopes = std::make_shared<object_store_scope::scope_set const>();
  for (auto const& value : stores) {
    if (auto const refused = object_store_scope::check_settings(value, io_backend)) {
      throw std::invalid_argument(std::string(refused->field) + ": " +
                                  object_store_scope::describe(*refused));
    }
    bool duplicate = false;
    for (auto const& known : *scopes) {
      if (known->value->uri_prefix != value.uri_prefix) continue;
      if (!same_settings(*known->value, value))
        throw std::invalid_argument("uri_prefix: two stores with different settings share it");
      duplicate = true;
    }
    if (duplicate) continue;
    auto entry = std::make_shared<object_store_scope::entry const>(object_store_scope::entry{
      std::make_shared<object_store_scope::settings const>(value), nullptr});
    scopes     = object_store_scope::with_entry(*scopes, std::move(entry));
  }
  auto set                = std::shared_ptr<store_set>(new store_set());
  set->_scopes            = std::move(scopes);
  auto const namespace_id = next_namespace.fetch_add(1);
  set->_identities.reserve(set->_scopes->size());
  set->_io_configs.reserve(set->_scopes->size());
  for (std::size_t i = 0; i < set->_scopes->size(); ++i) {
    set->_identities.push_back({namespace_id, next_generation.fetch_add(1)});
    set->_io_configs.push_back(std::make_shared<cucascade::io::object_store_config const>(
      io_config_of_settings(*(*set->_scopes)[i]->value)));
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

/// Builds a route_table; a class so that it can reach the set and the table.
class route_binder {
 public:
  route_binder(std::shared_ptr<store_set const> const& stores, route_capabilities const& serves)
    : _stores(stores), _serves(serves), _table(new route_table())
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
    if (!is_s3(location))
      refuse(reason::lake_location_scheme, "a location is neither a local file nor s3://");
    // A bucket, a separator and a key, before a prefix or the default is looked for: the default
    // would take a location without a key.
    auto const rest      = std::string_view(location).substr(5);
    auto const separator = rest.find('/');
    if (separator == 0 || separator == std::string_view::npos || separator + 1 == rest.size())
      refuse(reason::lake_location_unmatchable, "an object key cannot be matched byte for byte");
    if (!_stores) refuse(reason::lake_store_unconfigured, "no object store serves this location");
    auto const resolved = object_store_scope::resolve(*_stores->_scopes, location);
    if (resolved.refused)
      refuse(reason::lake_location_unmatchable, "an object key cannot be matched byte for byte");
    if (!resolved.hit)
      refuse(reason::lake_location_out_of_scope, "a location is outside every authorized prefix");
    std::size_t index = 0;
    while ((*_stores->_scopes)[index] != resolved.hit)
      ++index;
    auto const wants_rdma = resolved.hit->value->transport == object_store_scope::transport_rdma;
    if (wants_rdma ? !_serves.rdma : !_serves.http)
      refuse(reason::lake_route_unavailable, "this build cannot open the route a store needs");
    if (version) {
      if (version->kind == version_kind::object_version_id)
        refuse(reason::lake_version_id_unserved, "objects cannot be read by version id");
      if (!is_strong_tag(version->value))
        refuse(reason::lake_version_weak_validator, "an entity tag is weak or malformed");
    }
    auto const identity = _stores->identity_of(index);
    _table->_bindings.insert_or_assign(
      location,
      route_binding{false, index, identity.prefix, identity.namespace_id, identity.generation});
  }

  std::shared_ptr<route_table const> finish() { return std::move(_table); }

 private:
  std::shared_ptr<store_set const> const& _stores;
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
    for (auto const& file : request->files())
      binder.bind(file.location, file.version);
    for (auto const& file : request->delete_files())
      binder.bind(file.location, file.version);
  }
  return binder.finish();
}

}  // namespace sirius::op::scan::lake
