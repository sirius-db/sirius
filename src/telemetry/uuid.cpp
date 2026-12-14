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

#include "telemetry/uuid.hpp"

#include "duckdb/common/types/uuid.hpp"

#include <cstdint>
#include <string>

namespace sirius::telemetry {

namespace {

// DuckDB stores a UUID with this bit of its upper half flipped, so UUIDs sort as signed integers.
constexpr std::uint64_t DUCKDB_UUID_FLIPPED_BIT = std::uint64_t{1} << 63;

}  // namespace

std::optional<quent::Uuid> parse_uuid(std::string_view text)
{
  duckdb::hugeint_t value;
  if (not duckdb::UUID::FromString(std::string(text), value)) { return std::nullopt; }

  // Undo DuckDB's flip: the halves then match the bits the sender's Quent minted.
  return quent::Uuid{
    .high_bits = static_cast<std::uint64_t>(value.upper) ^ DUCKDB_UUID_FLIPPED_BIT,
    .low_bits  = value.lower,
  };
}

}  // namespace sirius::telemetry
