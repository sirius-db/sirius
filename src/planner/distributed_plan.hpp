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
#include "io/scoped_object_store_configs.hpp"
#include "op/dynamic_filter/dynamic_filter_publish_plan.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_operator.hpp"
#include "transparent/parquet_footer_statistics.hpp"

#include <cudf/io/parquet_schema.hpp>

#include <duckdb/main/client_context_state.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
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
class plan_scans;

/// Reads the footer of the Parquet file @p path; @p planned, when set, is the S3 configuration the
/// scan of the file was planned with, which it opens with instead of the path's current one.
using parquet_footer_reader = std::function<std::shared_ptr<cudf::io::parquet::FileMetaData const>(
  std::string const& path, sirius::io::scoped_object_store_configs::snapshot const* planned)>;

/// A split, the unit of scan work: bytes `[start, start + length)` of file `file` (an index into
/// the table's files). In the shard of a remote table, whose files have no sizes, a split is a
/// whole file and its length is 0.
struct file_byte_range {
  std::size_t file     = 0;
  std::uint64_t start  = 0;
  std::uint64_t length = 0;

  bool operator==(file_byte_range const&) const = default;
};

/**
 * @brief What a distributed plan decides, as plain data: nothing in it points into a process.
 *
 * Workers that hold the same description build the same exchanges, filter merges and sort
 * boundaries. describe_plan makes it and instantiate_plan builds it; each kind of record is in the
 * order the walk over the plan meets its place, so the two walk alike.
 */
struct plan_description {
  /// An exchange: how its rows are routed, and whether its source keeps the senders' order.
  struct exchange {
    op::exchange_spec spec;
    bool ordered                           = false;
    bool operator==(exchange const&) const = default;
  };
  /// A hash join: the one decision that the plan's shape alone does not give. It comes from the
  /// estimated sizes of the join's inputs.
  struct join {
    /// What becomes of the dynamic filters of a join whose sides are hash-exchanged.
    enum class filter_publication : std::uint8_t {
      none,       ///< The join publishes none, or its build is broadcast and holds every key.
      cancelled,  ///< Too small a build, or a join type whose filter cannot wait for a merge.
      merged,     ///< Every worker's Bloom filter is merged.
    };
    /// The build side goes whole to every worker, and the probe side stays where it is.
    bool broadcast             = false;
    filter_publication filters = filter_publication::none;
    /// merged: the keys the Bloom filters are sized for, and the streams the merge takes, one per
    /// admitted key.
    std::uint64_t bloom_keys           = 0;
    std::uint64_t filter_streams       = 0;
    bool operator==(join const&) const = default;
  };
  /// A sort whose rows are range-exchanged: the input it sees before its boundaries are chosen.
  struct sort {
    std::uint64_t sample_bytes         = 0;
    bool operator==(sort const&) const = default;
  };

  /// A Parquet scan: every file of its table, the size of each if they are local, and the shard
  /// of each worker: the splits it reads (build_shards). A worker that follows the description
  /// reads its shard and chooses nothing, after it made the same record from its own files.
  struct scan {
    std::vector<std::string> files;
    std::vector<std::uint64_t> bytes;
    std::vector<std::vector<file_byte_range>> shards;
    bool operator==(scan const&) const = default;
  };

  /// Of the plan the description was made for (plan_fingerprint).
  std::uint64_t fingerprint = 0;
  std::vector<exchange> exchanges;
  std::vector<join> joins;
  std::vector<sort> sorts;
  /// In the order the scans are lowered, which is before the walk.
  std::vector<scan> scans;

  bool operator==(plan_description const&) const = default;
};

/// The bytes of @p description: what the workers compare, and what one worker sends another.
[[nodiscard]] std::string encode(plan_description const& description);

/// The description that encode made @p bytes of.
/// @throws sirius::invalid_input_exception for bytes of another layout, cut short, with more
///         after the description, or with a value that no description holds.
[[nodiscard]] plan_description decode(std::string_view bytes);

/// A number for the operators of @p plan and how they nest, before any exchange is in it.
/// A hash join adds its type and the dynamic filter keys it publishes. The logical joins in
/// @p swapped_joins changed sides before lowering (swap_unfiltered_builds). The physical shape
/// alone cannot distinguish the two orientations of a self-join.
[[nodiscard]] std::uint64_t plan_fingerprint(op::sirius_physical_operator const& plan,
                                             std::span<std::uint64_t const> swapped_joins = {});

/**
 * @brief Decides how @p plan, after insert_gpu_pipeline_operators, runs on @p world workers.
 *
 * Reads the plan and changes nothing: not the plan, and nothing of this process. "The plan
 * rewrite" in docs/super-sirius/distributed-sirius.md lists every plan shape and its exchange.
 *
 * @param sort_sample_bytes As distribute_plan's.
 * @param swapped_joins As plan_fingerprint's.
 * @throws sirius::not_implemented_exception on an operator distributed execution does not
 *         support, rather than a wrong answer.
 */
[[nodiscard]] plan_description describe_plan(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                                             std::size_t world,
                                             std::uint64_t sort_sample_bytes              = 0,
                                             std::span<std::uint64_t const> swapped_joins = {});

/**
 * @brief Builds @p description into @p plan: this worker's exchanges, filter merges and sort
 * boundaries, on @p service, with the stream ids of @p query. It decides nothing.
 *
 * @param lifecycle Gates the exchange sources' landing into their ports' repositories.
 * @param prefetch Reads the footers of each INNER hash join's plain Parquet probe scan into the
 *        scan manager's cache before the scan needs them; empty reads none.
 * @param swapped_joins As plan_fingerprint's, from this worker's own plan.
 * @throws sirius::invalid_input_exception if @p description was made for another plan: its
 *         fingerprint is not this plan's, or one of its records does not fit its place.
 */
void instantiate_plan(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                      plan_description const& description,
                      std::shared_ptr<exchange::exchange_service> service,
                      cucascade::memory::memory_space& gpu,
                      std::uint64_t query,
                      exec::query_lifecycle_registry& lifecycle,
                      parquet_footer_reader prefetch               = {},
                      std::span<std::uint64_t const> swapped_joins = {});

/**
 * @brief Fails @p query on every worker unless every worker built the same description.
 *
 * Every worker of @p service calls it before it runs the query, with the description that it
 * built: its own, or the one it was given. It blocks until every worker has called it, in an
 * all-gather of a hash of the descriptions' bytes and of @p complete_groups on the query's last
 * stream id.
 *
 * @param complete_groups Whether this worker can take part in the proofs of the plan's
 *        complete-group HAVINGs (operator_params.enable_complete_group_having).
 * @return Whether every worker can. The proofs gather from every worker, so every worker takes
 *         part or none does.
 * @throws sirius::invalid_input_exception when another worker's payload is incompatible or its
 *         description differs; the exchange's error if the query was aborted meanwhile.
 */
bool require_same_description(plan_description const& description,
                              exchange::exchange_service& service,
                              cucascade::memory::memory_space& gpu,
                              std::uint64_t query,
                              bool complete_groups = false);

/// The most footers the complete-group HAVING proof opens on one worker for one scan, of remote
/// and of local files; past either the worker opens none and the proof fails on every worker.
/// Engine-owned: every planned open counts, since a cached footer is not known to be current.
inline constexpr transparent::footer_read_limits complete_group_footer_limits{.remote = 1024,
                                                                              .local  = 16384};

/// What the complete-group HAVING proof asks the engine on each worker; an empty one answers no.
struct complete_group_guards {
  /// Whether a GPU pin could serve this worker's scan of @p files. A pin is a snapshot, so the
  /// rows it serves can differ from what the current footers describe; such a worker proves
  /// nothing, and so no worker does.
  std::function<bool(std::span<std::string const> files)> pinned;
  /// Whether the query was cancelled. The proof then schedules no more footer reads: on a slow
  /// store the rest could outlast the gateway's cancellation grace period.
  std::function<bool()> interrupted;
};

/**
 * @brief Rewrites a plan, after insert_gpu_pipeline_operators, to run on every worker of
 * @p service, each over its own shard of the scanned files. It prepares the plan, which talks to
 * no other worker: describe_plan unless a description is given, then instantiate_plan. Then it
 * starts it: the workers compare the descriptions that they built, their own or the given one.
 *
 * Exchanges go where the single-process plan already partitions; "The plan rewrite" in
 * docs/super-sirius/distributed-sirius.md lists every plan shape and its exchange. Worker 0's
 * result is the query's; the other workers' are empty, or meaningless after a gather.
 *
 * A HAVING over a grouped aggregate whose group key a Parquet scan reads also drops, before the
 * exchange, the partial groups already whole and failing it, when @p footers shows that no key
 * strictly inside a row group's key range is in another row group (see complete_group_having).
 * That is proved as the plan starts, with or without a given description: every worker sends the
 * key ranges of the files of its shard in an all-gather, and blocks until every worker has. No
 * worker does unless every worker has @p footers; the workers agree on that with the descriptions.
 *
 * Every worker must build the same plan: this blocks before it returns until every worker of
 * @p service has built one, comparing the bytes of their descriptions in an all-gather. So no
 * worker moves a row of the query before every worker is ready to run it.
 *
 * Whatever it throws, it first aborts @p query on every worker and retires it on this one: the
 * query is numbered by then, and the other workers would wait for this one in the all-gather.
 *
 * @param query This query's number, the same on every worker: its exchanges' stream ids.
 * @param lifecycle Gates the exchange sources' landing into their ports' repositories.
 * @param scans The records of the plan's scans, as they were lowered: part of what the workers
 *        compare, or the count of the given records that the scans took. Null is a plan of no
 *        scans.
 * @param given A description that another worker made of this plan, or null. With one, this
 *        worker builds it and decides nothing, and the all-gather compares it. Its scans have
 *        taken their records of it by then (plan_scans::bind).
 * @param sort_sample_bytes Input a sort whose rows are range-exchanged sees before its
 *        boundaries are chosen, if its plan left that at 0 (all input): the workers weight their
 *        samples by it. 0 leaves such a sort as planned. A sort that stays on worker 0 is not
 *        changed.
 * @param footers Reads a Parquet file's footer for the complete-group HAVING proof; may be empty.
 * @param prefetch As instantiate_plan's.
 * @param swapped_joins As plan_fingerprint's, from this worker's own plan.
 * @param limits Caps attempted remote and local footer opens separately for each worker's scan;
 *        tests lower it.
 * @param guards When the complete-group HAVING proof must give up on this worker.
 * @throws sirius::not_implemented_exception on an operator distributed execution does not
 *         support, rather than a wrong answer; this worker throws before the all-gather.
 * @throws sirius::invalid_input_exception when another worker's description differs or its
 *         payload is incompatible.
 */
void distribute_plan(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                     std::shared_ptr<exchange::exchange_service> service,
                     cucascade::memory::memory_space& gpu,
                     std::uint64_t query,
                     exec::query_lifecycle_registry& lifecycle,
                     std::uint64_t sort_sample_bytes              = 0,
                     plan_scans* scans                            = nullptr,
                     plan_description const* given                = nullptr,
                     parquet_footer_reader footers                = {},
                     parquet_footer_reader prefetch               = {},
                     std::span<std::uint64_t const> swapped_joins = {},
                     transparent::footer_read_limits limits       = complete_group_footer_limits,
                     complete_group_guards guards                 = {});

/**
 * @brief The records of a plan's scans while the scans are lowered, which is before
 * distribute_plan sees the plan. The plan generator registers one on the connection for that
 * time.
 */
class plan_scans : public duckdb::ClientContextState {
 public:
  static constexpr const char* kStateKey = "sirius_distributed_plan_scans";

  /// The scans of a description that another worker made, or null.
  std::vector<plan_description::scan> const* given = nullptr;
  /// The records this worker made for its own description, in the order the scans are lowered.
  std::vector<plan_description::scan> made;
  /// How many scans of `given` this worker's scans took, in that order.
  std::size_t bound = 0;
  /// The plan is only described (sirius_worker_describe): no worker runs its query yet, so a
  /// scan that fails aborts none.
  bool describing = false;

  /**
   * @brief The record the scan being lowered reads its shard from.
   *
   * Without a given description that is @p own, which joins this worker's own description. With
   * one it is the next given record, which @p own must equal: every worker lowers a plan's scans
   * in one order, and every worker must see the same files.
   *
   * @param own The record this worker made of the scan (build_shards).
   * @throws sirius::invalid_input_exception naming how @p own differs from the given record:
   *         its files, the size of a file, or its shards.
   */
  [[nodiscard]] plan_description::scan const& bind(plan_description::scan own);
};

/**
 * @brief The size of each of @p files, for the split of local files by byte range; empty for
 * remote files, which are dealt whole.
 *
 * @param listed_bytes As assign_files_to_worker's.
 * @throws sirius::invalid_input_exception for a file that the file system cannot size.
 */
[[nodiscard]] std::vector<std::uint64_t> local_file_bytes(
  std::vector<std::string> const& files,
  std::vector<std::optional<std::uint64_t>> const& listed_bytes);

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
 * @brief The record of a scan of @p files on @p world workers: the files, the size of each local
 * one, and every worker's shard. Opens no file.
 *
 * Local files are split by byte range (`byte_ranges_for_worker`), so a worker may get no split at
 * all; remote ones, which take no byte ranges, are dealt whole: file i to worker i mod world.
 *
 * @param listed_bytes As assign_files_to_worker's.
 * @throws sirius::invalid_input_exception for a local file that the file system cannot size.
 */
[[nodiscard]] plan_description::scan build_shards(
  std::vector<std::string> files,
  std::vector<std::optional<std::uint64_t>> const& listed_bytes,
  std::size_t world);

/**
 * @brief Sets @p info's files to this worker's shard of @p files, or to all of them when
 * @p op_params is not distributed.
 *
 * Every worker binds every file of a table and makes the scan's record from them (build_shards).
 * The shard comes from the record @p scans binds: this worker's own, or the one a given
 * description holds, which this worker's own must equal.
 *
 * @param scans The records of the plan being lowered; null takes this worker's own record.
 * @param listed_bytes The size of each of @p files where the listing that found them gave one
 *        (a glob's does), in the order of @p files. A file without one, and every file when this
 *        is empty, is asked of the file system: one call per file.
 *
 * @throws sirius::not_implemented_exception for a remote table of fewer files than workers, or a
 *         scan that reads `filename` or `file_index`, which each worker would number from 0.
 * @throws sirius::invalid_input_exception as build_shards and plan_scans::bind do.
 */
void assign_files_to_worker(op::scan::parquet_ingestible_table_info& info,
                            std::vector<std::string> files,
                            operator_params const& op_params,
                            std::vector<std::optional<std::uint64_t>> const& listed_bytes = {},
                            plan_scans* scans = nullptr);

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
/// @p sink, the EXCHANGE_SINK after it, route by the exchange boundaries of @p sample's range
/// layout. The samples are merged in @p sink's order. A sample left at all input takes
/// @p sort_sample_bytes of it instead, unless that is 0.
void install_sort_boundaries(op::sirius_physical_sort_sample& sample,
                             op::sirius_physical_exchange_sink& sink,
                             std::shared_ptr<exchange::exchange_service> service,
                             exchange::stream_id stream,
                             cucascade::memory::memory_space& gpu,
                             std::uint64_t sort_sample_bytes = 0);

}  // namespace sirius::planner
