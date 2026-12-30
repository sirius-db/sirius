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

#include "duckdb/catalog/dependency_list.hpp"
#include "duckdb/common/column_index.hpp"
#include "duckdb/common/common.hpp"
#include "duckdb/common/enums/join_type.hpp"
#include "duckdb/common/unordered_map.hpp"
#include "duckdb/common/unordered_set.hpp"
#include "expression/ast/order_modifier.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "op/sirius_physical_operator.hpp"
#include "planner/delim_cte_proof.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::op {
class sirius_physical_table_scan;
}  // namespace sirius::op
namespace sirius::transparent {
class read_view_registry;
}

namespace duckdb {
class ClientContext;
class Expression;
class FunctionData;
class LogicalType;
struct TableColumn;
class Value;
class LogicalOperator;
class LogicalAggregate;
class LogicalAnyJoin;
class LogicalColumnDataGet;
class LogicalComparisonJoin;
class LogicalCrossProduct;
class LogicalCopyToFile;
class LogicalDistinct;
class LogicalDummyScan;
class LogicalEmptyResult;
class LogicalExpressionGet;
class LogicalFilter;
class LogicalGet;
class LogicalLimit;
class LogicalOrder;
class LogicalTopN;
class LogicalWindow;
class LogicalProjection;
class LogicalSetOperation;
class LogicalMaterializedCTE;
class LogicalCTERef;
class TableFilterSet;
class Binder;
}  // namespace duckdb

namespace sirius::planner {

struct plan_description;

/// Rewrite nested decorrelated `[NOT] EXISTS (... WHERE t.k = outer.k AND t.x <> outer.x)`
/// subqueries over the same table in the optimized, unresolved plan into one scan of `t`: the outer
/// rows become a CTE, LEFT JOINed against `MIN(t.x), MAX(t.x) GROUP BY k` per subquery over `t`
/// restricted to the CTE's distinct keys, plus a filter. Operators above that read the outer rows'
/// columns are repointed to the CTE's scan. Subqueries over a table pinned in GPU memory are merged
/// only when their SEMI or ANTI joins are estimated to exceed @p gpu_memory_budget bytes; 0 merges
/// them regardless. Returns the number of subqueries rewritten.
std::size_t rewrite_correlated_inequality_exists(duckdb::ClientContext& context,
                                                 duckdb::Binder& binder,
                                                 duckdb::unique_ptr<duckdb::LogicalOperator>& plan,
                                                 std::uint64_t gpu_memory_budget = 0);

/// Attribution attached to every scan contract created by one plan build.
/// Execution-time plans carry a window id; plans built before an execution
/// window carry a non-zero planning/finalize generation instead.
struct scan_contract_provenance {
  std::optional<uint64_t> window_id;
  uint64_t finalize_generation = 0;
  op::scan::certification_budget budget;
  op::scan::test_injections injections;
  uint64_t setting_lookups          = 0;
  uint64_t certification_scan_index = 0;
  uint64_t lineage_time_us          = 0;
  std::optional<std::pair<op::scan::verdict_reason, std::string>> first_pre_decline;
  // A fragment publishes cuDF batches directly; it has no DuckDB host exporter.
  bool host_export_available = true;
};

/// True when virtual column @p id of an `iceberg_scan` is a row-lineage column of a V3 table:
/// `_row_id`, bound to the row-id column id, or `_last_updated_sequence_number`.
[[nodiscard]] bool is_iceberg_row_lineage_column(duckdb::column_t id,
                                                 duckdb::TableColumn const& column);

/// Row lineage of every file of the scan's bound file list, read off what the Iceberg extension
/// attached to it. Throws std::invalid_argument naming what a file's entry does not prove.
[[nodiscard]] op::scan::bound_row_lineage bound_file_row_lineage(
  duckdb::FunctionData const* bind_data);

/// Provenance for the scans of one plan built outside an execution window. It reserves a planning
/// generation: call it once per plan and give every scan of that plan the same value.
[[nodiscard]] scan_contract_provenance standalone_scan_contract_provenance();

/// Resolved parquet file set identifying a parquet-family scan
/// ("parquet_scan" / "read_parquet" / "sirius_read_parquet"), derived exactly
/// as the scan's ingestible_table_info derives it — so a plan-time cache probe
/// and the prepare-time cache match see the same identity. Returns empty when
/// the identity cannot be resolved (non-parquet function, missing bind data,
/// empty file list, or a missing/NULL sirius_read_parquet URI parameter);
/// callers treat empty as "no identity", never as an error.
[[nodiscard]] std::vector<std::string> resolve_parquet_scan_file_paths(
  std::string_view function_name,
  duckdb::FunctionData const* bind_data,
  duckdb::vector<duckdb::Value> const& parameters);

/// Whether a parquet scan, bound as @p bind_data, returns the files' own columns, read by name. A
/// scan that maps, renames, merges or synthesizes columns (iceberg_scan resolves them by field id
/// and fills in added columns and partition values; union_by_name and an explicit schema merge and
/// remap the files') may return different values under the same name, so facts read from the files
/// under a column's name hold for the scan only when this holds. An allowlist, so a scan this does
/// not know answers false.
[[nodiscard]] bool returns_raw_parquet_columns(std::string_view function_name,
                                               duckdb::FunctionData const* bind_data);

/// The columns, by index into the scan's names, that a multi-file scan bound as @p bind_data fills
/// from Hive partition directories. Such a column takes its value from the directory name even when
/// the files also hold a column of that name.
[[nodiscard]] std::unordered_set<duckdb::idx_t> hive_partition_columns(
  duckdb::FunctionData const* bind_data);

//! Bind unpushed filters to output positions; the scan projection must include their columns.
duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> extract_unpushed_scan_filters(
  duckdb::LogicalGet const& op, duckdb::TableFilterSet& table_filters);

//! The physical plan generator generates a physical execution plan from a
//! logical query plan
class sirius_physical_plan_generator {
 public:
  explicit sirius_physical_plan_generator(duckdb::ClientContext& context);
  sirius_physical_plan_generator(duckdb::ClientContext& context,
                                 scan_contract_provenance provenance);
  ~sirius_physical_plan_generator();

  // Original frontend SQL for validating COPY options consumed by DuckDB binding.
  std::string copy_statement_sql;

  duckdb::LogicalDependencyList dependencies;
  //! The CTE_SCANs planned so far for each materialized CTE, keyed by the CTE's table index.
  duckdb::unordered_map<
    duckdb::TableIndex,
    duckdb::vector<duckdb::const_reference<sirius::op::sirius_physical_operator>>>
    materialized_ctes;

 public:
  //! Creates a plan from the logical operator. This involves resolving column bindings and
  //! generating physical operator nodes.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::unique_ptr<duckdb::LogicalOperator> logical);

  //! Whether or not we can (or should) use a batch-index based operator for executing the given
  //! sink
  static bool use_batch_index(duckdb::ClientContext& context,
                              sirius::op::sirius_physical_operator& plan);

  //! Throws sirius::not_implemented_exception (CPU fallback) unless each @p planned column is its
  //! @p declared type; @p subject names the input in the message.
  static void require_planned_schema(std::span<sirius::logical_type const> planned,
                                     duckdb::vector<duckdb::LogicalType> const& declared,
                                     std::string_view subject);

 protected:
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalOperator& op);

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalAggregate& op);
  //! Plan an INNER ANY join as a cross product filtered by its condition; other join types throw.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalAnyJoin& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalColumnDataGet& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalComparisonJoin& op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalCopyToFile& op);
  // create_plan(duckdb::LogicalCopyDatabase &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalCreate
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalCreateTable &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalCreateIndex
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalCreateSecret &op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalCrossProduct& op);
  //! Lower a join with no conditions to the nested loop join's cross product. Shared by the
  //! LogicalCrossProduct overload and by plan_comparison_join for a LogicalComparisonJoin whose
  //! condition list is empty, so the two entry points cannot drift. Leaves
  //! op.estimated_cardinality to the caller.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> make_cross_product_join(
    duckdb::LogicalOperator& op,
    duckdb::unique_ptr<sirius::op::sirius_physical_operator> left,
    duckdb::unique_ptr<sirius::op::sirius_physical_operator> right,
    duckdb::JoinType join_type,
    std::size_t estimated_cardinality,
    duckdb::vector<std::size_t> left_projection_map,
    duckdb::vector<std::size_t> right_projection_map);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalDelete
  // &op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalDistinct& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalDummyScan& expr);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalEmptyResult& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalExpressionGet& op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalExport
  // &op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalFilter& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalGet& op);

  //! Builds the STREAMING_SOURCE a `sirius_stream_source(id)` read stands for, wired to the
  //! repository and expected sender set the fragment declared for that id on this connection.
  //! Records the built operator back into the catalog so the fragment can register it with its
  //! stream_session once the plan tree owns it.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_streaming_source_plan(
    duckdb::LogicalGet& op);

  //! Builds the GENERATOR source a `sirius_generate(...)` read stands for from its bound spec.
  //! It generates only the columns the query references. The leaf has no scan metadata; its
  //! contract is allocated and recorded as supported so plan-wide contract accounting sees it.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_generator_plan(
    duckdb::LogicalGet& op);

  //! Captures the read view of a source that produces its batches itself (a stream or a
  //! generator), allocates its scan contract over @p column_ids under the stream materializer
  //! with @p profile, and records it as supported. Returns the contract id.
  sirius::op::scan::scan_contract_id allocate_stream_contract(
    duckdb::LogicalGet& op, duckdb::vector<duckdb::ColumnIndex> column_ids, std::string profile);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalLimit& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalOrder& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalTopN& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalWindow& op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalPositionalJoin &op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalProjection& op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalInsert
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalCopyToFile &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalExplain
  // &op);
  //! Dispatches a set operation on its type.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalSetOperation& op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalUpdate
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalPrepare &expr);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalWindow
  // &expr); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalExecute &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalPragma
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalSample &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalSet &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalReset &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalSimple
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalVacuum &op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalUnnest
  // &op); duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // create_plan(duckdb::LogicalRecursiveCTE &op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(
    duckdb::LogicalMaterializedCTE& op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalCTERef& op);
  // duckdb::unique_ptr<sirius::op::sirius_physical_operator> create_plan(duckdb::LogicalPivot &op);

  // duckdb::unique_ptr<sirius::op::sirius_physical_operator>
  // plan_asof_join(duckdb::LogicalComparisonJoin &op);
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan_comparison_join(
    duckdb::LogicalComparisonJoin& op);
  //! Lowers distinct EXCEPT / INTERSECT to full-row deduplication over a null-safe ANTI / SEMI hash
  //! join, and their ALL forms to tag, UNION ALL, per-group tag sums, and
  //! `sirius_physical_replicate`.
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan_except_intersect(
    duckdb::LogicalSetOperation& op);

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan_union(
    duckdb::LogicalSetOperation& op);

  //! One key of the row order under which `plan_dedup` carries each group's row.
  struct dedup_order_key {
    duckdb::idx_t column;                  //!< Child column of the key
    sirius::ast::order_modifier modifier;  //!< Direction and NULL placement
  };

  //! A grouped aggregate over @p child keyed on its @p key_columns, in that order, carrying each of
  //! @p carried_columns through a FIRST; its output is the keys, then the carried columns. Every
  //! carried column comes from each group's first row under @p order, or from any row when it is
  //! empty.
  static duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan_dedup(
    duckdb::unique_ptr<sirius::op::sirius_physical_operator> child,
    std::span<duckdb::idx_t const> key_columns,
    std::span<duckdb::idx_t const> carried_columns,
    std::span<dedup_order_key const> order,
    duckdb::idx_t estimated_cardinality);

  //! `plan_dedup` keyed on every column of @p child, in order, with nothing carried: the
  //! deduplication a distinct `UNION`, `EXCEPT` or `INTERSECT` applies to its result.
  static duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan_full_row_dedup(
    duckdb::unique_ptr<sirius::op::sirius_physical_operator> child,
    duckdb::idx_t estimated_cardinality);

  //! Whether `plan_union` / `plan_except_intersect` end the plan of @p op with
  //! `plan_full_row_dedup`, so its rows are already distinct. A `LogicalDistinct` over such a set
  //! operation emits no second deduplication.
  static bool set_operation_deduplicates(duckdb::LogicalSetOperation const& op) noexcept;

  //! Whether every row @p op produces is distinct because, below any identity projections, it is
  //! a set operation for which `set_operation_deduplicates` holds.
  static bool input_rows_are_distinct(duckdb::LogicalOperator const& op);

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> try_plan_dense_count_join(
    duckdb::LogicalAggregate& op);

  // Sirius reads and projects nested (STRUCT/LIST/MAP) columns but cannot operate
  // on them yet: WHERE / GROUP BY / DISTINCT / JOIN ON over a nested column must fail with a
  // clear error naming the column instead of crashing or returning wrong results.
  // @p operation names the context, e.g. "a filter predicate".
  static void reject_nested_column_operation(duckdb::Expression const& expr,
                                             std::string_view operation);

  // Whether @p expression calls a GPU lower() or upper(), directly or through a column of the
  // projections below @p child, where DuckDB can move it. NOCASE collates a key as lower(key).
  static bool reads_case_mapping(duckdb::Expression const& expression,
                                 duckdb::LogicalOperator const& child);

  // Same check when only a column type + name are available (e.g. a predicate
  // pushed into LogicalGet::table_filters).
  static void reject_nested_column_type(duckdb::LogicalType const& type,
                                        std::string_view column_name,
                                        std::string_view operation);

  // private:
  // bool use_batch_index(sirius::op::sirius_physical_operator &plan);
 public:
  //! Delim CTE reads whose rows may be restricted (see planner/delim_cte_proof.hpp). Null when the
  //! plan was not captured with proofs; then no read is treated as restrictable.
  std::shared_ptr<delim_cte_proofs const> cte_reader_proofs;

  //! Set by sirius_worker_describe: a distributed plan is then only described into this, for
  //! another worker to build (planner/distributed_plan.hpp). No query is numbered, and the plan
  //! that create_plan returns has no exchanges.
  plan_description* describe_into = nullptr;

  //! Base scans that joins above the operator being planned expect to bind a dynamic filter to
  //! (see expected_probe_targets). A join adds its own while it plans its probe side.
  std::vector<duckdb::LogicalGet const*> expected_filter_targets;
  //! An expected target a join published on as its only build evidence.
  struct relied_filter_target {
    std::string name;        ///< for the planner log
    bool confirmed = false;  ///< a join has since bound a dynamic filter to the scan
  };
  //! Those targets. One still unconfirmed when planning ends is counted in
  //! `expected_targets_unbound`.
  duckdb::unordered_map<duckdb::LogicalGet const*, relied_filter_target> relied_filter_targets;
  //! The logical scan each table scan planned so far came from, so that a join binding a dynamic
  //! filter to a scan can confirm a relied-on target. Valid only while this plan is generated.
  duckdb::unordered_map<sirius::op::sirius_physical_operator const*, duckdb::LogicalGet const*>
    planned_scan_sources;

  std::shared_ptr<sirius::transparent::read_view_registry> read_views;
  uint64_t next_scan_node_id = 0;
  scan_contract_provenance contract_provenance;
  //! Whether framed windows plan onto full-key sort cuts (including unpartitioned windows).
  bool allow_full_key_window_cuts = true;

 public:
  duckdb::ClientContext& context;

 public:
  //! Recursive post-pass that derives each operator's `_parent_op` from the final tree after
  //! rewrites finish. The engine calls it again after adding the RESULT_COLLECTOR wrapper to
  //! update the wrapped child's parent for tree-parent wiring.
  static void set_parent_ops(sirius::op::sirius_physical_operator& op,
                             sirius::op::sirius_physical_operator* parent);

  //! Mark eligible merge operators for downstream pipeline fusion.
  static void mark_fusable_merge_pipelines(duckdb::ClientContext& context,
                                           sirius::op::sirius_physical_operator& op);

  static bool merge_fusion_enabled(duckdb::ClientContext& context);
  static void mark_fusable_merge_pipelines(sirius::op::sirius_physical_operator& op,
                                           bool fusion_enabled);

  //! Walk the plan tree and insert the GPU pipeline operators (PARTITION, CONCAT, sort chain,
  //! merge operators, scan companions, GPU_VALUES) so the tree carries the full execution
  //! structure before the pipeline converter runs. Public so wrap-contract tests can drive the
  //! rewrite over hand-built operator trees and assert the wrapper shapes and physical-sidecar
  //! copies directly.
  void insert_gpu_pipeline_operators(
    duckdb::unique_ptr<sirius::op::sirius_physical_operator>& plan);
};
}  // namespace sirius::planner
