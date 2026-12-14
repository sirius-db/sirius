// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include <sirius/object_store/config.hpp>
#include <sirius/object_store/config_builder.hpp>
#include <sirius/object_store/registry.hpp>

#include <optional>

bool register_again(sirius::ObjectStoreRegistry const&, sirius::ObjectStoreConfig const&);

int main()
{
  std::optional<sirius::ObjectStoreConfig> config;
  std::optional<sirius::ObjectStoreRegistry> registry;
  {
    sirius::ObjectStoreConfigBuilder builder;
    auto missing = builder.build();
    if (missing || missing.error().code != sirius::ErrorCode::invalid_configuration) return 1;
    auto endpoint = builder.with_endpoint("https://objects.example.invalid");
    if (!endpoint) return 2;
    auto region = endpoint->with_region("local");
    if (!region) return 3;
    auto access = region->with_access_key("example-access");
    if (!access) return 4;
    auto secret = access->with_secret_key("example-secret");
    if (!secret) return 5;
    auto built = secret->build();
    if (!built) return 6;
    auto child = sirius::ObjectStoreRegistry{}.with_store("s3://bucket/", *built);
    if (!child) return 7;
    config.emplace(*built);
    registry.emplace(*child);
  }
  return register_again(*registry, *config) ? 0 : 8;
}
