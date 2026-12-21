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

// Host-only (no CUDA) classification of membership dynamic-filter keys. The three membership
// filters (small IN-list, hash IN-list, Bloom), the publisher, the publish-plan validator, and the
// planner's direct-route gate consult this header instead of spelling out type lists.
//
// Two closed axes describe every supported key:
//   * the key *rep*: the device element type a set / Bloom / needle buffer is instantiated over.
//     Every supported build type maps onto one of four reps, which bounds storage-variant
//     alternatives and kernel instantiations;
//   * the key *family*: which probe adapter (see cuda/dynamic_filter_probe.cuh) converts a probe
//     column at its own carrier into the rep. A family is the correctness surface: it names the
//     probe carriers whose values are comparable to the stored keys.
//
// The numeric families are derived from the carrier domains compressed materialization uses
// (`sirius::narrow_domain_of` in helper/numeric_narrowing.hpp), and the per-element range rule the
// probe kernels apply is the one the host narrowing predicates apply
// (helper/numeric_carrier_rule.hpp), so a probe that narrowing could have produced is exactly a
// probe a filter can serve.
//
// Integer, temporal, and decimal families store the key values themselves (at their integer
// storage), so their IN-lists are exact. The string family stores a 64-bit XXHash_64 fingerprint
// of each key (cudf::hashing::xxhash_64 over the build column, the identical hash computed
// in-kernel over each probe string), so every membership filter over strings is "no false
// negatives": two distinct strings sharing a fingerprint make the probe pass a row the
// authoritative join then drops.

// cudf
#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

// cuda
#include <cuda/memory_resource>
#include <cuda/stream>

// standard library
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>

namespace sirius::op {

/// Device element type of a membership set. Every supported key family maps onto one of these.
enum class membership_key_rep : std::uint8_t { i32, i64, u32, u64 };

/// Probe-adapter selector. Each value names one device adapter (cuda/dynamic_filter_probe.cuh)
/// and one arm each of `classify_membership_key` and `membership_probe_compatible`; a new key
/// family adds a value here and those three arms.
///
/// Temporal keys are integers underneath (cudf stores `TIMESTAMP_DAYS` as int32 epoch days and
/// the other timestamp units as int64 ticks, see `sirius::integer_storage_type`), so they share
/// the signed integral adapter over the column's storage type; the family only decides which probe
/// types are comparable:
///   * `date_days`: a `DATE` key. Probes are `TIMESTAMP_DAYS` or the `INT8`/`INT16`/`INT32`
///     carriers compressed materialization stores a `DATE` in;
///   * `timestamp`: a sub-day timestamp key. Probes must carry the same unit; a different unit
///     is a planner cast and never reaches a membership probe, so it declines rather than
///     converting.
///
/// `decimal` keys are fixed-point columns compared by their unscaled integer representation: a
/// probe is comparable only at the same cudf scale, and DECIMAL128 sits on the `i64` rep, which
/// its build values must fit (see `membership_build_fits_rep`).
///
/// `string_hash` keys are `STRING` columns stored as 64-bit fingerprints on the `u64` rep; the
/// only comparable probe is a materialized `STRING` column.
enum class membership_key_family : std::uint8_t {
  signed_int,
  unsigned_int,
  date_days,
  timestamp,
  decimal,
  string_hash
};

struct membership_key_domain {
  membership_key_rep rep{membership_key_rep::i32};
  membership_key_family family{membership_key_family::signed_int};
  /// Build column type the filter was constructed from (the carrier the set was published for).
  cudf::data_type native{cudf::type_id::EMPTY};
  /// cudf scale of a `decimal` key (negative for SQL scale > 0); 0 for every other family.
  std::int32_t scale{0};

  [[nodiscard]] bool operator==(membership_key_domain const&) const = default;
};

/**
 * @brief Build-side classification of a key column type
 *
 * The rep is the narrowest listed rep that holds every value of @p build_type, so a build column
 * arriving at a narrowed carrier (compressed materialization) yields a carrier-sized set and wider
 * probes range-check down into it. STRING keys classify to the `u64` rep of the `string_hash`
 * family: the set holds fingerprints, not strings. Returns nullopt for a type no membership
 * filter supports.
 *
 * DECIMAL128 is the one type whose rep (`i64`) is narrower than its carrier: the classification is
 * provisional on the build column's unscaled values fitting int64, which
 * `membership_build_fits_rep` checks on the runtime column and the filters' constructors enforce.
 */
[[nodiscard]] std::optional<membership_key_domain> classify_membership_key(
  cudf::data_type build_type) noexcept;

/**
 * @brief Single source of truth for the membership filters' `supports()` type gate
 *
 * True iff `classify_membership_key(t)` has a value. Filters add their own non-type gates (the
 * small IN-list size cap, the DECIMAL128 range check) on top of this; nullable build columns are
 * accepted by all three, with null keys compacted out.
 */
[[nodiscard]] bool membership_key_supported(cudf::data_type t) noexcept;

/**
 * @brief True when two build carriers would land a key in the same family
 *
 * The publisher's rule for a build column arriving at a carrier other than the plan's recorded
 * storage type: when both classify to one family (and, for decimals, one scale) the filters can
 * be built at the carrier, because every probe the recorded type accepts is also comparable to a
 * set built at the carrier. When they do not (a `DATE` key stored as an `INT16` carrier classifies
 * as a signed integer), the build column has to be restored to the recorded type first, or the
 * native probe would be declined.
 */
[[nodiscard]] bool membership_same_family(cudf::data_type recorded,
                                          cudf::data_type arrived) noexcept;

/**
 * @brief cudf type the rep of @p domain holds
 *
 * INT32/INT64/UINT32/UINT64 for the integer, temporal, and string families; DECIMAL32/DECIMAL64 at
 * the domain's scale for the decimal family. This is the carrier a build column must fit for the
 * set to be exact (`membership_build_fits_rep`).
 */
[[nodiscard]] cudf::data_type membership_rep_type(membership_key_domain const& domain) noexcept;

/**
 * @brief True when every non-null value of @p keys is representable in its domain's rep
 *
 * Only a DECIMAL128 build column can fail: its unscaled values may exceed int64, and a set built by
 * truncating them would produce false negatives. That case runs a min/max reduction on @p stream
 * and reads the bounds back (synchronizing, through `sirius::column_values_fit`); every other
 * supported type answers true without GPU work. An unsupported type answers false. Callers that
 * gate publication call this once before consulting the filters' `supports()`; the constructors
 * re-check and throw on a violation.
 */
[[nodiscard]] bool membership_build_fits_rep(cudf::column_view const& keys,
                                             ::cuda::stream_ref stream,
                                             ::cuda::mr::device_resource_ref mr);

/**
 * @brief True when a probe column of type @p probe can be adapted to @p domain
 *
 * The one acceptance rule for probe types: the device dispatch (`dispatch_probe_adapter`) and fused
 * descriptor preparation (`prepare_fused_membership_probe`) consult this predicate rather than
 * keeping a list of their own, so a probe type this rejects is exactly one every filter's
 * `compute_mask` declines with a null result and no fused round accepts. Signed and unsigned
 * carriers never mix; decimal probes must carry the domain's scale (a rescale is a planner cast and
 * never reaches a filter); the string family accepts only a STRING probe (the fused decode
 * materializes dictionary and str_split carriers back into STRING before probing, so DICTIONARY32
 * never reaches a probe and declines).
 */
[[nodiscard]] bool membership_probe_compatible(membership_key_domain const& domain,
                                               cudf::data_type probe) noexcept;

/// Byte width of a rep's device element (8 for the string family's fingerprints).
[[nodiscard]] std::size_t membership_rep_bytes(membership_key_rep rep) noexcept;

/**
 * @brief The smallest and largest key a membership filter holds, readable without GPU work
 *
 * A consumer that knows the bounds of a block of probe values before reading it (a Parquet row
 * group's footer statistics) can skip the block when the two ranges do not meet: no value in it is
 * a key. `family` says what the bounds count, plain signed integers or days since the epoch; the
 * other key families have no range.
 */
struct dynamic_filter_key_range {
  std::int64_t min = 0;
  std::int64_t max = 0;
  membership_key_family family{membership_key_family::signed_int};

  [[nodiscard]] bool operator==(dynamic_filter_key_range const&) const = default;
};

/**
 * @brief The family of a key of @p type if such a key carries a range, nullopt if it carries none
 *
 * Only the `signed_int` and `date_days` families do: their values are the integers a Parquet
 * footer stores for the same column, so a range of them can be compared with file statistics as
 * it is. The one list of which types carry a range, for the join that computes it and the scan
 * that reads it.
 */
[[nodiscard]] std::optional<membership_key_family> key_range_family(cudf::data_type type) noexcept;

/**
 * @brief The smallest and largest non-null value of @p keys, read back to the host
 *
 * Runs one min/max reduction on @p stream and reads both results (synchronizing).
 *
 * @return nullopt for a type without a range (`key_range_family`) or a column without a non-null
 * value
 */
[[nodiscard]] std::optional<dynamic_filter_key_range> membership_key_range_of(
  cudf::column_view const& keys, ::cuda::stream_ref stream, ::cuda::mr::device_resource_ref mr);

/**
 * @brief The same range from bounds that are already reduced
 *
 * For a caller that holds the smallest and largest non-null key as scalars of the key column's
 * type (the zone map does), so the range costs no second pass over the column. Reads both scalars
 * (synchronizing).
 *
 * @return nullopt for a type without a range, scalars of different types, or an invalid scalar
 */
[[nodiscard]] std::optional<dynamic_filter_key_range> membership_key_range_of(
  cudf::scalar const& minimum, cudf::scalar const& maximum, ::cuda::stream_ref stream);

/**
 * @brief A build column validated and compacted for one of the membership filters
 *
 * `keys` holds the rows the filter stores: the input column when it has no nulls, otherwise a view
 * of `compacted`, which owns the null-free copy and must stay alive until the filter's copy or
 * insert has been enqueued on the construction stream.
 */
struct membership_build_keys {
  membership_key_domain domain{};
  std::unique_ptr<cudf::table> compacted;
  cudf::column_view keys;
  int source_device = -1;
};

/**
 * @brief Shared constructor prologue of the three membership filters
 *
 * Classifies @p keys, verifies its values fit the rep (`membership_build_fits_rep`), drops null
 * build keys (they match nothing under the join's `null_equality::UNEQUAL`, so the drop is exact),
 * and records the current CUDA device as the source replica's device.
 *
 * @param filter_name Bracketed filter name used as the exception message prefix
 * @throw std::invalid_argument if @p keys is unsupported or its values do not fit the key rep
 * @throw std::runtime_error if the current CUDA device cannot be identified
 */
[[nodiscard]] membership_build_keys prepare_membership_build(std::string_view filter_name,
                                                             cudf::column_view const& keys,
                                                             ::cuda::stream_ref stream,
                                                             ::cuda::mr::device_resource_ref mr);

}  // namespace sirius::op
