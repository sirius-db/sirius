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

#include "data/data_repository_manager_registry.hpp"
#include "duckdb/common/common.hpp"
#include "duckdb/common/mutex.hpp"
#include "duckdb/common/pair.hpp"
#include "duckdb/common/reference_map.hpp"
#include "duckdb/execution/task_error_manager.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "pipeline/completion_handler.hpp"
#include "pipeline/pipeline_build_context.hpp"
#include "pipeline/repository_wiring.hpp"
#include "pipeline/sirius_meta_pipeline.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "planner/query.hpp"
#include "sirius_context.hpp"
#include "telemetry-bridge/gen/quent.hpp"
#include "telemetry-bridge/gen/query.rs.h"
#include "telemetry-bridge/gen/uuid.rs.h"
#include "telemetry/telemetry_context.hpp"

#include <cucascade/data/data_repository_manager.hpp>

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace duckdb {
class ClientContext;
class SiriusContext;
}  // namespace duckdb

namespace sirius::op {
class sirius_physical_table_scan;
}  // namespace sirius::op

namespace sirius {

struct operator_params;

class sirius_engine {
  friend class pipeline::sirius_pipeline_build_state;
  friend class pipeline::sirius_pipeline;
  friend class pipeline::sirius_meta_pipeline;

 public:
  /// @p query_label and @p session_label name the query and its session in telemetry.
  sirius_engine(duckdb::ClientContext& context,
                sirius::query_id_t query_id,
                const std::optional<std::string>& query_label   = std::nullopt,
                const std::optional<std::string>& session_label = std::nullopt);
  struct execution_inputs {
    std::shared_ptr<const operator_params> operator_options;
    bool fuse_merges = true;
    bool meld_units  = false;
  };
  /// The active window must outlive the engine and all its operations.
  sirius_engine(const duckdb::SiriusContext::ActiveQuery& window,
                execution_inputs inputs,
                const std::optional<std::string>& query_label   = std::nullopt,
                const std::optional<std::string>& session_label = std::nullopt);
  ~sirius_engine();

  /// \brief The query_id this engine belongs to.
  [[nodiscard]] sirius::query_id_t query_id() const noexcept { return query_id_; }

  std::shared_ptr<op::sirius_physical_operator> sirius_owned_plan;
  duckdb::optional_ptr<op::sirius_physical_operator> sirius_physical_plan;

  //! All pipelines of the query plan
  std::vector<std::shared_ptr<pipeline::sirius_pipeline>> sirius_pipelines;
  //! The root pipelines of the query
  std::vector<std::shared_ptr<pipeline::sirius_pipeline>> sirius_root_pipelines;
  //! The current root pipeline index
  std::size_t root_pipeline_idx;
  //! The total amount of pipelines in the query
  std::size_t total_pipelines;
  //! Whether or not the root of the pipeline is a result collector object
  bool has_result_collector();
  //! Returns the query result - can only be used if `HasResultCollector` returns true
  duckdb::unique_ptr<duckdb::QueryResult> get_result();
  /// Bind the fragment's exact root pointer type by reference. If control-block
  /// allocation fails, the fragment still owns the operators its session borrows.
  void initialize(duckdb::unique_ptr<op::sirius_physical_operator>&& plan);
  //! Initialize the sirius engine internally
  void initialize_internal(op::sirius_physical_operator& physical_result_collector);
  //! Execute with the scheduling order registered when this window opened.
  void execute();
  // Cleanup of side-effecting sinks is safe only after all plan users retire.
  [[nodiscard]] bool plan_users_quiescent() const noexcept { return plan_users_quiescent_; }
  //! Reset the sirius engine
  void reset();
  //! Cancel the tasks
  void cancel_tasks();
  //! Create a child pipeline
  std::shared_ptr<pipeline::sirius_pipeline> create_child_pipeline(
    pipeline::sirius_pipeline& current, op::sirius_physical_operator& op);
  std::vector<std::shared_ptr<pipeline::sirius_pipeline>> new_scheduled;
  //! The wirings of `new_scheduled`, kept until execute() installs the query's spill order.
  std::vector<pipeline::repository_wiring> repository_wirings;
  //! Wait for the query to finish
  void wait_for_query_finish();
  //! Mutex for thread-safe access to query finish
  std::mutex query_finish_mutex;
  //! Condition variable for thread-safe access to query finish
  std::condition_variable query_finish_cv;
  //! Whether the query has finished
  bool query_finished;

 private:
  void cancel_dynamic_filter_publications() noexcept;
  void quiesce_plan_users();
  sirius_engine(duckdb::SiriusContext& runtime,
                query_id_t query_id,
                execution_inputs inputs,
                const std::optional<std::string>& query_label,
                const std::optional<std::string>& session_label);
  duckdb::SiriusContext& runtime_;
  execution_inputs inputs_;
  bool plan_users_quiescent_ = true;
  sirius::query_id_t query_id_;
  /// The planner query for this execution: the pipeline set plus the operator->pipeline and
  /// scan-operator indices built over `sirius_owned_plan`. Owned here because it indexes this
  /// engine's plan — outliving the plan would leave its cached operator pointers dangling with
  /// nothing to gain.
  duckdb::shared_ptr<planner::query> query_;
  /// This query's completion signal, created in execute() and shared with every task through
  /// its pipeline's global state. shared_ptr because the transparent path destroys this engine
  /// (in sirius_interface::cleanup_internal) before the query's cleanup drains the task queues,
  /// so a task still unwinding must be able to report without touching freed memory.
  std::shared_ptr<pipeline::completion_handler> completion_handler_;
  std::shared_ptr<const telemetry::telemetry_context> telemetry_context_;
  quent::DynamicFsmHandle<quent::Query> query_handle_;
};

}  // namespace sirius
