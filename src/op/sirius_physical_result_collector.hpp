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

#include <map>

// sirius
#include <data/batch_positions.hpp>
#include <op/sirius_physical_operator.hpp>
#include <sirius_context.hpp>

// duckdb
#include <duckdb/common/enums/statement_type.hpp>
#include <duckdb/common/types/column/column_data_collection.hpp>
#include <duckdb/main/client_context.hpp>

namespace sirius {
class sirius_prepared_statement_data;

namespace pipeline {
class sirius_pipeline;
class sirius_meta_pipeline;
}  // namespace pipeline

namespace op {

class sirius_physical_result_collector : public sirius_physical_operator {
 public:
  static constexpr const SiriusPhysicalOperatorType TYPE =
    SiriusPhysicalOperatorType::RESULT_COLLECTOR;

 public:
  /// Takes shared ownership of @p data: the engine and the query lifecycle registry retain the
  /// collector, and through it the operator tree it executes. A query whose GPU completion is
  /// unconfirmed keeps the tree's operator-owned resources while the runtime remains alive.
  explicit sirius_physical_result_collector(
    duckdb::shared_ptr<::sirius::sirius_prepared_statement_data> data);

  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;

  //! Owns the plan below; declared first so it outlives the reference.
  duckdb::shared_ptr<::sirius::sirius_prepared_statement_data> statement;
  duckdb::StatementType statement_type;
  duckdb::StatementProperties properties;
  sirius_physical_operator& plan;
  duckdb::vector<duckdb::Identifier> names;
  //! Full DuckDB result types incl. nested children. The base `types` member
  //! flattens STRUCT/LIST/MAP, so nested result vectors are built from these.
  duckdb::vector<duckdb::LogicalType> result_column_types;

 public:
  //! The final method used to fetch the query result from this operator
  virtual duckdb::unique_ptr<duckdb::QueryResult> get_result() = 0;

  bool is_sink() const override { return true; }

 public:
  duckdb::vector<duckdb::const_reference<sirius_physical_operator>> get_children() const override;
  void build_pipelines(pipeline::sirius_pipeline& current,
                       pipeline::sirius_meta_pipeline& meta_pipeline) override;

  bool is_source() const override { return true; }
};

class sirius_physical_materialized_collector : public sirius_physical_result_collector {
 public:
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::INSERTION_ORDER;
  }

  sirius_physical_materialized_collector(
    duckdb::shared_ptr<::sirius::sirius_prepared_statement_data> data,
    duckdb::ClientContext& client_ctx);
  duckdb::unique_ptr<duckdb::ColumnDataCollection> result_collection;

 public:
  /**
   * @brief Fetch the final query result from the result collection
   *
   * @return The query result
   */
  duckdb::unique_ptr<duckdb::QueryResult> get_result() override;

  /**
   * @brief Sink a data batch into the result collection
   *
   * @param[in] input_batch The input data batch
   * @throws InvalidInputException if input_batches is empty, if any data_batch has no data, or if
   * any data_batch currently resides in the DISK tier
   * @throws InternalException if the memory manager is not initialized, if the reservation fails,
   * or if the memory space for the reservation is invalid
   * @note For now, we assume that the input batch, if in the HOST tier, is always in the
   * host_data_representation. If it is in the GPU tier, we convert it to the
   * host_data_representation. In the future, we should register converters for other
   * specialized data representations and invoke one such here.
   */
  void sink(const operator_data& input_data, ::cuda::stream_ref stream) override;

 private:
  duckdb::ClientContext& _client_ctx;
  batch_positions _positions;
  std::map<std::size_t, duckdb::unique_ptr<duckdb::ColumnDataCollection>> _positioned_collections;
};

}  // namespace op
}  // namespace sirius
