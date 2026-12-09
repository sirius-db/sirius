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

#include <duckdb/main/client_context_state.hpp>

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace sirius::planner {

using scan_byte_range = std::pair<std::uint64_t, std::uint64_t>;

/**
 * @brief Per-plan parquet byte ranges, carried out-of-band from the Substrait plan.
 *
 * A distributed split scan encodes each split as `FileOrFiles.start/length` in the plan's
 * LocalFiles read. DuckDB's Substrait consumer and its `parquet_scan` binding have no byte-range
 * parameter, so the range cannot ride the relation tree: `lower_substrait` extracts every range
 * from the plan bytes into this state, and `build_parquet_table_info` claims them when it lifts
 * the scan's bind data into the GPU ingestible.
 *
 * The failure mode this state's discipline prevents is silent: a range that is emitted but not
 * applied degrades to a whole-file read, and N splits of one file then read every row N times.
 * Hence claims are per-file and single-shot (a second claim throws — two scans sharing a ranged
 * file would double-read), and `assert_all_consumed` runs after plan generation so an unclaimed
 * range is a loud error. `lower_substrait` replaces the state on every plan, so a stale registry
 * can never leak ranges into the next statement.
 */
class scan_byte_ranges_state : public duckdb::ClientContextState {
 public:
  static constexpr const char* kStateKey = "sirius_scan_byte_ranges";

  explicit scan_byte_ranges_state(std::map<std::string, std::vector<scan_byte_range>> ranges)
    : _ranges(std::move(ranges))
  {
  }

  [[nodiscard]] bool has(const std::string& path) const;

  /// Claims every range registered for `path`. Single-shot per file.
  /// @throws sirius::invalid_input_exception on a second claim of the same file.
  [[nodiscard]] std::vector<scan_byte_range> claim(const std::string& path);

  /// @throws sirius::invalid_input_exception naming any file whose ranges were never claimed —
  /// the scan that should honor them would otherwise silently read whole files.
  void assert_all_consumed() const;

 private:
  std::map<std::string, std::vector<scan_byte_range>> _ranges;
  std::set<std::string> _claimed;
};

/**
 * @brief Extracts `path -> byte ranges` from every LocalFiles read in a Substrait plan.
 *
 * Only items carrying a real range (`start`/`length` not both zero) are returned. Every ReadRel
 * is found by a protobuf reflection walk, so no rel type can hide one and a plan without ranges
 * is never refused for its shape.
 *
 * @throws sirius::invalid_input_exception when a ranged path cannot be attributed safely:
 *         - it is read by more than one ReadRel (whole-file reads count), since ranges are
 *           claimed per path after binding and the optimizer may drop or merge reads;
 *         - one read names it both whole (`(0,0)`) and by range;
 *         - it has a non-`file` URI scheme;
 *         - a range's `start + length` overflows, or a ranged item is not a `uri_file`.
 */
[[nodiscard]] std::map<std::string, std::vector<scan_byte_range>> extract_scan_byte_ranges(
  const std::string& plan_bytes);

/// The type a named-table read states for a column of its base schema, as far as a declared
/// scan can have it. A type with a variation, and every other type, is `other`.
enum class named_column_type : std::uint8_t {
  other,
  boolean,
  i8,
  i16,
  i32,
  i64,
  fp32,
  fp64,
  string
};

/// One named-table read of a plan.
struct named_table_read {
  /// The parts of the table's name.
  std::vector<std::string> names;
  /// Whether the read has a base schema, and the names and the types that schema lists, each in
  /// its order. The schema of a nested column lists more names than types.
  bool has_schema = false;
  std::vector<std::string> columns;
  std::vector<named_column_type> types;
  /// Whether the read carries an output mapping (`common.emit`). The plan's consumer applies
  /// one to a projection only: on a read it is dropped, and the read gives its columns in the
  /// order of its schema.
  bool has_emit = false;
  /// Whether the read, its common part or its named table carries an enhancement: an extension that
  /// alters what the read means, which the plan's consumer does not know.
  bool has_enhancement = false;
};

/// LocalFiles and Iceberg inputs needed by an embedding context before DuckDB binding,
/// gathered in one parse.
struct scan_plan_inputs {
  /// Local byte-range attribution; remote ranges are never returned here.
  std::map<std::string, std::vector<scan_byte_range>> byte_ranges;
  /// Canonical remote LocalFiles paths (uri_file or uri_path) and raw non-empty
  /// iceberg_table.direct.metadata_uri values, in first-encounter order with duplicates removed.
  /// A local metadata path does not prove that its data files are local. Empty metadata URIs
  /// are left to the consumer's validation. A nonempty inventory must be refused before
  /// binding or using byte_ranges; the direct extractor retains its range-validation policy.
  std::vector<std::string> remote_paths;
  /// Every named-table read, in plan order: a table that is read twice is here twice. Gathered
  /// before anything else, so a plan that is refused for its remote reads has them too.
  std::vector<named_table_read> named_tables;
};

/// Parse LocalFiles and Iceberg inputs once for the embedding pre-pass. A nonempty remote_paths
/// inventory must be refused by the caller before binding or using byte_ranges.
/// Local-only plans retain extract_scan_byte_ranges validation; the direct extractor
/// separately retains its remote-range refusal.
[[nodiscard]] scan_plan_inputs inspect_scan_plan_inputs(const std::string& plan_bytes);

}  // namespace sirius::planner
