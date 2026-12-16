#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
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

/// Owns one logical query and at most one active execution attempt.
class query_telemetry {
 public:
  query_telemetry();
  ~query_telemetry();
  query_telemetry(query_telemetry&& other) noexcept;
  query_telemetry& operator=(query_telemetry&& other) noexcept;

  // Query lifecycle
  void bound();
  void queued();
  void running();
  void finished(bool success) noexcept;

  // Attempt lifecycle
  void begin_attempt(std::uint64_t execution_number, std::uint32_t attempt_number);
  void describing_plan();
  void sharing_plan();
  void executing();
  void streaming();
  void finish_attempt(bool success) noexcept;

  /// Empty when telemetry is disabled or the corresponding lifecycle has ended.
  [[nodiscard]] std::string query_uuid() const;
  [[nodiscard]] std::string attempt_uuid() const;

 private:
  friend class telemetry_context;

  // Keep Quent's C++20 types out of the C++17 gateway headers.
  struct Impl;
  explicit query_telemetry(std::unique_ptr<Impl> impl);
  std::optional<std::unique_ptr<Impl>> impl_;
};

class telemetry_context {
 public:
  [[nodiscard]] static std::shared_ptr<const telemetry_context> create();
  ~telemetry_context();

  [[nodiscard]] bool enabled() const { return config_.enable_quent; }

  /// Empty when telemetry is disabled.
  [[nodiscard]] std::string engine_id() const;

  /// Reuse the connection's QueryGroup and create a fresh Query for each statement.
  [[nodiscard]] query_telemetry begin_query(duckdb::ClientContext& client,
                                            std::string_view label) const;

  /// Recovery belongs to the gateway, independent of the client that triggered it.
  [[nodiscard]] query_telemetry begin_replay(std::string_view label) const;

 private:
  explicit telemetry_context(telemetry_config config);

  // Keep Quent's C++20 types out of the C++17 gateway headers.
  struct Impl;
  Impl& instance() const;
  telemetry_config config_;
  mutable std::once_flag initialized_;
  mutable std::optional<std::unique_ptr<Impl>> impl_;
};

}  // namespace sirius_gateway
