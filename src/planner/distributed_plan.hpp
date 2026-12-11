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

#include "exchange/fabric.hpp"
#include "op/dynamic_filter/dynamic_filter_publish_plan.hpp"
#include "op/sirius_physical_operator.hpp"

#include <cudf/io/parquet_schema.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cucascade::memory {
class memory_space;
}

namespace sirius::exchange {
class exchange_service;
}

namespace sirius::exec {
class query_lifecycle_registry;
}

namespace duckdb {
class ClientContext;
}

namespace sirius::op {
class sirius_physical_exchange_sink;
class sirius_physical_hash_join;
class sirius_physical_sort_sample;
class sirius_physical_table_scan;
}  // namespace sirius::op

namespace sirius::op::scan {
class parquet_ingestible_table_info;
}

namespace sirius {
struct operator_params;
}

namespace sirius::planner {

struct connector;

using parquet_footer_reader =
  std::function<std::shared_ptr<cudf::io::parquet::FileMetaData const>(std::string const& path)>;

/// What distribute_plan needs to defer a join's probe scan (partition_exchange::defer_scan).
struct deferred_scan_policy {
  parquet_footer_reader footers;  ///< Reads the scan's row counts. Empty turns deferral off.
  std::uint64_t min_bytes = 0;    ///< The smallest scan, over all workers, that is deferred.
};

/**
 * @brief Rewrites a plan, after insert_gpu_pipeline_operators, to run on every worker of
 * @p service, each over its own share of the scanned files.
 *
 * Exchanges go where the single-process plan already partitions; "The plan rewrite" in
 * docs/super-sirius/distributed-sirius.md lists every plan shape and its exchange. Worker 0's
 * result is the query's; the other workers' are empty, or meaningless after a gather.
 *
 * A HAVING over a grouped aggregate whose group key a Parquet scan reads also drops, before the
 * exchange, the partial groups already whole and failing it, when @p footers shows that no key
 * strictly inside a row group's key range is in another row group (see complete_group_having).
 *
 * Every worker must plan the same query: before returning, this blocks until every worker of
 * @p service has planned it, comparing the plans' shapes in an all-gather.
 *
 * Whatever it throws, it first aborts @p query on every worker and retires it on this one: the
 * query is numbered by then, and the other workers would wait for this one in the all-gather.
 *
 * @param query This query's number, the same on every worker: its exchanges' stream ids.
 * @param lifecycle Gates the exchange sources' landing into their ports' repositories.
 * @param sort_sample_bytes Input a sort whose rows are range-exchanged sees before its
 *        boundaries are chosen, if its plan left that at 0 (all input): the workers weight their
 *        samples by it. 0 leaves such a sort as planned. A sort that stays on worker 0 is not
 *        changed.
 * @param footers Reads a Parquet file's footer; may be empty.
 * @throws sirius::not_implemented_exception on an operator distributed execution does not
 *         support, rather than a wrong answer; this worker throws before the all-gather.
 * @throws sirius::invalid_input_exception when another worker planned a different shape, on every
 *         worker.
 */
void distribute_plan(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                     std::shared_ptr<exchange::exchange_service> service,
                     cucascade::memory::memory_space& gpu,
                     std::uint64_t query,
                     exec::query_lifecycle_registry& lifecycle,
                     std::uint64_t sort_sample_bytes = 0,
                     parquet_footer_reader footers   = {},
                     deferred_scan_policy deferred   = {});

/// Bytes `[start, start + length)` of file `file` (an index into the table's files).
struct file_byte_range {
  std::size_t file     = 0;
  std::uint64_t start  = 0;
  std::uint64_t length = 0;

  bool operator==(file_byte_range const&) const = default;
};

/**
 * @brief The byte ranges worker @p worker of @p world scans, of files of @p file_bytes bytes each.
 *
 * The files are laid end to end and cut into @p world equal spans; worker r gets span r, as one
 * range per file it touches, in file order. The spans tile every file exactly, so with row groups
 * owned by the range holding their start offset (`parquet_byte_range.hpp`), every row group is
 * read by exactly one worker. A worker may get no row group at all, e.g. of a one-row-group table.
 */
[[nodiscard]] std::vector<file_byte_range> byte_ranges_for_worker(
  std::span<std::uint64_t const> file_bytes, std::size_t worker, std::size_t world);

/**
 * @brief Sets @p info's files to this worker's share of @p files, or to all of them when
 * @p op_params is not distributed.
 *
 * Every worker binds every file of a table. Local files are split by byte range
 * (`byte_ranges_for_worker`), so a worker may get no range at all; remote ones, which take no byte
 * ranges, are dealt whole: files worker, worker + world, ...
 *
 * @param listed_bytes The size of each of @p files where the listing that found them gave one
 *        (a glob's does), in the order of @p files. A file without one, and every file when this
 *        is empty, is asked of the file system: one call per file.
 *
 * @throws sirius::not_implemented_exception for a remote table of fewer files than workers, or a
 *         scan that reads `filename` or `file_index`, which each worker would number from 0.
 */
void assign_files_to_worker(op::scan::parquet_ingestible_table_info& info,
                            std::vector<std::string> files,
                            operator_params const& op_params,
                            std::vector<std::optional<std::uint64_t>> const& listed_bytes = {});

/**
 * @brief Refuses, in distributed mode, a scan that @p source would lower to a read no worker split:
 * a DuckDB table, `sirius_read_parquet` of one URI, or a Parquet scan whose plan carries its own
 * byte ranges. Each worker would read all of it, and the query's answer would count it once per
 * worker.
 *
 * The plan generator calls it once per scan, before lowering, only when distributed; the other
 * refusals (`filename`/`file_index`, too few remote files) need the bound files and stay in
 * assign_files_to_worker.
 *
 * @throws sirius::not_implemented_exception naming what cannot be split.
 */
void check_distributed_scan(op::sirius_physical_table_scan const& scan,
                            connector const& source,
                            duckdb::ClientContext& context);

/// The keys a join's Blooms are sized for when @p world workers merge them: its estimated
/// @p build_rows, within fixed bounds and within @p budget_bytes of Bloom arrays on one GPU. The
/// publisher's per-GPU cap does not apply to a fixed size, and a worker holds, for each of the
/// join's @p keys keys, its own Bloom, the copy it sends and one from every other worker: a peer
/// sends its next key's while this worker still merges the one before. Empty when the budget does
/// not hold those Blooms at their smallest size: the join then merges no filters.
[[nodiscard]] std::optional<std::size_t> merged_bloom_keys(std::size_t build_rows,
                                                           std::uint64_t budget_bytes,
                                                           std::size_t world,
                                                           std::size_t keys);

/// Has @p join merge its dynamic filters across workers with @p merge, its Blooms sized for
/// @p bloom_keys keys, and close its publication when its build CONCAT (`children[1]`) finalizes:
/// a peer's merge waits on this worker's part, and that peer's probe may be what this worker's
/// probe waits on, so the join's own finalize is too late.
void install_filter_merge(op::sirius_physical_hash_join& join,
                          std::shared_ptr<op::cross_worker_filter_merge> merge,
                          std::size_t bloom_keys);

/// Has @p sample take its boundaries from every worker's sample, all-gathered on @p stream, and
/// give the range exchange's boundaries to @p sink, the EXCHANGE_SINK after it, in whose order
/// the samples are merged. @p sink must outlive @p sample's boundary task. A sample left at all
/// input takes @p sort_sample_bytes of it instead, unless that is 0.
void install_sort_boundaries(op::sirius_physical_sort_sample& sample,
                             op::sirius_physical_exchange_sink& sink,
                             std::shared_ptr<exchange::exchange_service> service,
                             exchange::stream_id stream,
                             cucascade::memory::memory_space& gpu,
                             std::uint64_t sort_sample_bytes = 0);

}  // namespace sirius::planner
