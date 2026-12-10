/*
 * Copyright 2025, Sirius Contributors.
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

#include "duckdb/main/client_context_state.hpp"
#include "exec/batch_stream.hpp"
#include "exec/stream_session.hpp"
#include "op/sirius_physical_streaming_source.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace sirius::exchange {
class exchange_service;
}  // namespace sirius::exchange

namespace sirius::exec {

/// An input read from a stream of the exchange: its plan leaf is an EXCHANGE_SOURCE, which ends
/// once `sender_count` workers have ended the stream.
struct exchange_input_binding {
  std::shared_ptr<exchange::exchange_service> service;
  std::uint64_t stream;
  std::size_t sender_count;
};

/// Schema + provenance for one input stream. Caller-supplied; never inferred.
struct stream_input_binding {
  std::vector<std::string> names;
  duckdb::vector<sirius::logical_type> types;
  std::shared_ptr<cucascade::shared_data_repository> repository;
  std::set<sender_id_t> expected_senders;

  /// Back-pointer into the engine-owned plan; filled during planning for session registration.
  /// A STREAMING_SOURCE, or with `exchange` set an EXCHANGE_SOURCE.
  op::sirius_physical_operator* built = nullptr;

  /// Reported to the optimizer as the scan's cardinality, and what GPU admission sizes the
  /// stream from while it is still open; a closed stream is sized from the batches it holds.
  /// nullopt keeps DuckDB's default of 1 and leaves an open stream unsized.
  std::optional<std::uint64_t> estimated_rows;

  /// Set when the stream arrives through the exchange; `repository` and `expected_senders` are
  /// then unused.
  std::optional<exchange_input_binding> exchange;
};

/// Per-connection declared input streams. ClientContextState so DuckDB bind can resolve schema
/// before physical planning. A fragment declares its ids for the duration of its build() and
/// erases only those, so fragments sharing a connection never wipe each other's ids.
class stream_bind_catalog : public duckdb::ClientContextState {
 public:
  static constexpr const char* kStateKey = "sirius_stream_catalog";

  /// Overwrites any previous declaration for the same id.
  /// @throws sirius::invalid_input_exception on null repository, names/types size mismatch, or
  ///         empty names.
  void declare(stream_id_t id, stream_input_binding binding);

  /// Drop one declaration. No-op when `id` was never declared, so teardown paths can call it
  /// unconditionally.
  void erase(stream_id_t id);

  [[nodiscard]] bool contains(stream_id_t id) const;

  /// @throws sirius::invalid_input_exception when `id` was never declared.
  [[nodiscard]] const stream_input_binding& get(stream_id_t id) const;

  /// @throws sirius::invalid_input_exception when `id` was never declared, or when it already
  ///         has a built operator (the same declared stream read by more than one plan leaf —
  ///         fan-out reads of a single declared stream are not supported).
  void set_built(stream_id_t id, op::sirius_physical_operator* built);

  [[nodiscard]] std::vector<stream_id_t> declared_streams() const;

 private:
  mutable std::mutex _mutex;
  std::map<stream_id_t, stream_input_binding> _entries;
};

/// The catalog registered on `context`, or an error explaining that the fragment never declared
/// its inputs. Shared by the three places that need it — the bind function, the fragment, and the
/// plan generator — so they cannot drift on the message or the exception type.
/// @throws sirius::invalid_input_exception when no catalog is registered on the connection.
duckdb::shared_ptr<stream_bind_catalog> catalog_for(duckdb::ClientContext& context);

}  // namespace sirius::exec
