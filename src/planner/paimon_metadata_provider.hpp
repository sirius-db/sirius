// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>

namespace duckdb {
class ClientContext;
class BoundTableFunction;
class DatabaseInstance;
struct FunctionData;
}  // namespace duckdb

namespace sirius::planner {
// Owned SQL identity. No DuckDB bind pointer or borrowed provider value survives capture.
struct paimon_binding {
  std::string path, branch, schema_json;
  int64_t schema_id;
  std::optional<int64_t> snapshot_id;
  std::map<std::string, std::string> options;
  bool operator==(paimon_binding const&) const = default;
};

class paimon_metadata_provider {
 public:
  // Each connection retains its verified module. A failed lookup is retried on the next capture.
  static std::unique_ptr<paimon_metadata_provider const> from_loaded(duckdb::DatabaseInstance&,
                                                                     char const*& refusal);
  static uint64_t digest_verifications_for_testing() noexcept;
  static bool verify_artifact_digest_for_testing(std::string const& path,
                                                 void const* initialize,
                                                 int64_t expected_size,
                                                 std::array<unsigned char, 32> const& sha256);
  ~paimon_metadata_provider();
  std::optional<paimon_binding> capture(duckdb::BoundTableFunction const&,
                                        duckdb::FunctionData const*,
                                        duckdb::ClientContext&) const;

 private:
  struct state;
  explicit paimon_metadata_provider(std::unique_ptr<state>);
  std::unique_ptr<state> state_;
};
}  // namespace sirius::planner
