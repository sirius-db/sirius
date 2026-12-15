#pragma once

#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace duckdb {
class ClientContext;
}

namespace sirius_gateway {

inline constexpr std::string_view TELEMETRY_ENV_PREFIX = "SIRIUS_GATEWAY_TELEMETRY_";

enum class telemetry_exporter { ndjson, collector };

struct telemetry_config {
  bool enable_quent{false};
  telemetry_exporter exporter{telemetry_exporter::ndjson};
  std::string target;
  std::string engine_name{"sirius-gateway"};

  [[nodiscard]] static telemetry_config from_env();
};

enum class query_outcome { success, failure };

/// Owns one statement's trace until it finishes or unwinds. An empty trace emits nothing.
class gateway_query {
 public:
  gateway_query();
  ~gateway_query();

  void running();
  void finished(query_outcome outcome);
  /// Empty traces omit the worker UUID setting.
  [[nodiscard]] std::string uuid() const;

 private:
  friend class telemetry_context;
  struct Impl;
  explicit gateway_query(std::unique_ptr<Impl> impl);
  std::optional<std::unique_ptr<Impl>> impl_;
};

class telemetry_context {
 public:
  [[nodiscard]] static std::shared_ptr<const telemetry_context> create();
  ~telemetry_context();

  /// Empty when telemetry is disabled.
  [[nodiscard]] std::string engine_id() const;

  /// Reuse the connection's QueryGroup and create a fresh Query for each statement.
  [[nodiscard]] gateway_query begin_query(duckdb::ClientContext& client,
                                          std::string_view label) const;

  /// Recovery belongs to the gateway, independent of the client that triggered it.
  [[nodiscard]] gateway_query begin_replay(std::string_view label) const;

 private:
  explicit telemetry_context(telemetry_config const& config);

  // Keep Quent's C++20 types out of the C++17 gateway headers.
  struct Impl;
  std::optional<std::unique_ptr<Impl>> impl_;
};

}  // namespace sirius_gateway
