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

#include "telemetry-bridge/gen/quent.hpp"

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace cucascade {
class idata_representation;
class read_only_data_batch;
}  // namespace cucascade

namespace simpatico {
class compressed_table;
}  // namespace simpatico

namespace sirius {
struct compressed_device_blob;
}  // namespace sirius

namespace sirius::op {
class operator_data;
}  // namespace sirius::op

namespace sirius::telemetry {
struct batch_telemetry_info;
}  // namespace sirius::telemetry

namespace sirius::meld {

/**
 * @brief A Meld plan that stands in for a run of Sirius operators: one root reading one table,
 * run on the GPU over each batch of it, and joining it to a build batch if the run starts with a
 * join.
 *
 * The plan names the batch's columns, and a batch is bound to them in the order @p column_names
 * gives at check(). Meld compiles a plan once and keeps the code for every run of it after.
 */
/// The table a join pairs its build batch's rows by, which meld_unit::build() builds once for
/// every probe batch run against that batch. Holds the device memory it was built in.
struct meld_join_table;

class meld_unit {
 public:
  /**
   * @brief Compiles @p plan for the GPU and runs it over no rows, which is where Meld refuses a
   * plan it cannot run, and where the answer's types are learned.
   *
   * @p column_names names the columns of the batches the unit will be run over, in order, and has
   * to name every column the plan reads. Returns nullptr and says why in @p why when Meld refuses.
   */
  static std::unique_ptr<meld_unit> check(std::string plan,
                                          std::vector<std::string> column_names,
                                          std::string& why);

  /// The same, for a plan that joins the batches to a build batch whose columns
  /// @p build_column_names names.
  static std::unique_ptr<meld_unit> check(std::string plan,
                                          std::vector<std::string> column_names,
                                          std::vector<std::string> build_column_names,
                                          std::string& why);

  /// The types of the answer's columns: per batch, a row per group, or one for an ungrouped
  /// aggregate.
  [[nodiscard]] std::vector<cudf::data_type> const& answer_types() const { return _answer_types; }

  [[nodiscard]] std::string const& plan() const { return _plan; }

  /// How long check() took to compile the plan and run it over no rows.
  [[nodiscard]] std::chrono::nanoseconds check_time() const { return _check_time; }

  /// The plan and check_time(), for the Quent declaration of the pipeline the unit runs in.
  [[nodiscard]] quent::DynamicAttributes telemetry_attributes() const;

  /**
   * @brief Runs the plan over @p batch, which Meld reads where it is, on the current device.
   *
   * Synchronizes @p stream first, since Meld runs on a stream of its own. The device memory Meld
   * takes for the run comes from @p mr, and is given back by the time the call returns. Meld
   * leaves a grouped answer on the GPU, its groups packed there, and copies over the one row an
   * ungrouped aggregate folds to on the host; either is copied into a table allocated from @p mr.
   * Throws the rmm::out_of_memory @p mr threw when Meld runs out of memory, and
   * sirius::internal_exception otherwise.
   */
  [[nodiscard]] std::unique_ptr<cudf::table> run(cudf::table_view const& batch,
                                                 ::cuda::stream_ref stream,
                                                 ::cuda::mr::device_resource_ref const& mr) const;

  /// Runs a plan that joins over @p batch and the build batch @p build, as run() does.
  [[nodiscard]] std::unique_ptr<cudf::table> run(cudf::table_view const& batch,
                                                 cudf::table_view const& build,
                                                 ::cuda::stream_ref stream,
                                                 ::cuda::mr::device_resource_ref const& mr) const;

  /**
   * @brief Builds the table a plan that joins pairs @p build's rows by, for each batch run against
   * @p build to read rather than build afresh.
   *
   * Built on the GPU from the build keys there, in memory from @p mr, which has to outlast it.
   * Throws the rmm::out_of_memory @p mr threw when Meld runs out of memory, and
   * sirius::internal_exception otherwise.
   */
  [[nodiscard]] std::shared_ptr<meld_join_table const> build(
    cudf::table_view const& build,
    ::cuda::stream_ref stream,
    ::cuda::mr::device_resource_ref const& mr) const;

  /// Runs a plan that joins over @p batch and @p build, as run() does, reading @p table, which
  /// build() built over @p build.
  [[nodiscard]] std::unique_ptr<cudf::table> run(cudf::table_view const& batch,
                                                 cudf::table_view const& build,
                                                 meld_join_table const& table,
                                                 ::cuda::stream_ref stream,
                                                 ::cuda::mr::device_resource_ref const& mr) const;

  /**
   * @brief Runs the plan over a compressed batch on the GPU, whose column `i` is column
   * `columns[i]` of @p batch.
   *
   * Meld reads a column as Simpatico stored it where Meld decodes its plan, decoding each value
   * where the plan reads it. Simpatico decodes the other columns first, and a column stored
   * narrower than the plan reads it is widened. @p batch has to outlive the call.
   */
  [[nodiscard]] std::unique_ptr<cudf::table> run(simpatico::compressed_table const& batch,
                                                 std::span<std::size_t const> columns,
                                                 ::cuda::stream_ref stream,
                                                 ::cuda::mr::device_resource_ref const& mr) const;

  /// Runs the plan over a batch's data: a table on the GPU, or a compressed one there, whose
  /// encodings are kept with its chunk for the next batch of it.
  [[nodiscard]] std::unique_ptr<cudf::table> run(cucascade::idata_representation const& batch,
                                                 ::cuda::stream_ref stream,
                                                 ::cuda::mr::device_resource_ref const& mr) const;

  /**
   * @brief Runs the plan over each of @p input's batches, for the Meld operator standing in for
   * what it computes, answering a batch for each in the memory space it came from.
   */
  [[nodiscard]] std::unique_ptr<op::operator_data> execute(
    op::operator_data const& input,
    ::cuda::stream_ref stream,
    telemetry::batch_telemetry_info const& telemetry) const;

  /// build() over a build batch on the GPU, in memory from its memory space.
  [[nodiscard]] std::shared_ptr<meld_join_table const> build(
    cucascade::read_only_data_batch const& build, ::cuda::stream_ref stream) const;

  /// Answers @p probe joined to @p build through @p table, which build() built over @p build, as
  /// a batch in @p probe's memory space.
  [[nodiscard]] std::unique_ptr<op::operator_data> probe(
    cucascade::read_only_data_batch const& probe,
    cucascade::read_only_data_batch const& build,
    meld_join_table const& table,
    ::cuda::stream_ref stream,
    telemetry::batch_telemetry_info const& telemetry) const;

  /// How many batches every unit in this process has run over.
  static std::uint64_t batches_run();

  /// How many batches' answers Meld left on the GPU, rather than working them out on the host
  /// and copying them there, for every unit in this process.
  static std::uint64_t answers_left_on_device();

  /// How many rows every unit in this process has answered with, over every batch.
  static std::uint64_t rows_answered();

  /// How many columns every unit in this process has read as they were compressed.
  static std::uint64_t columns_read_encoded();

  /// How many join tables build() has built for every unit in this process.
  static std::uint64_t tables_built();

  /// How many times a unit in this process has parsed its plan: once at check(), and again only
  /// for a run that starts while every copy parsed before is in use.
  static std::uint64_t plans_parsed();

  ~meld_unit();

 private:
  meld_unit(std::string plan,
            std::vector<std::string> column_names,
            std::vector<std::string> build_column_names,
            std::vector<cudf::data_type> answer_types,
            std::chrono::nanoseconds check_time);

  struct parsed_copy;
  class plan_lease;

  /// The compressed run, over @p batch kept in @p blob where it is not null.
  [[nodiscard]] std::unique_ptr<cudf::table> run(simpatico::compressed_table const& batch,
                                                 compressed_device_blob const* blob,
                                                 std::span<std::size_t const> columns,
                                                 ::cuda::stream_ref stream,
                                                 ::cuda::mr::device_resource_ref const& mr) const;

  std::string _plan;
  std::vector<std::string> _column_names;
  std::vector<std::string> _build_column_names;
  std::vector<cudf::data_type> _answer_types;
  std::chrono::nanoseconds _check_time;

  /// The plan as check() and earlier runs parsed it, each copy in a context of its own, for a run
  /// to take one rather than parse the plan anew. A copy is one run's at a time.
  mutable std::mutex _parsed_mutex;
  mutable std::vector<std::unique_ptr<parsed_copy>> _parsed;
  /// The copies there are, kept or taken. `_parsed` holds room for all of them, so that a run
  /// hands its copy back without allocating.
  mutable std::size_t _copies = 0;
};

}  // namespace sirius::meld
