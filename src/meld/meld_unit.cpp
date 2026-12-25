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

#include "meld/meld_unit.hpp"

#include "compression/compressed_representation.hpp"
#include "compression/device_compressed_blob.hpp"
#include "data/data_batch_utils.hpp"
#include "helper/numeric_narrowing.hpp"
#include "log/logging.hpp"
#include "op/sirius_physical_operator.hpp"
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <cuda/memory_resource>

#include <api/simpatico_codegen.hpp>
#include <arrow/api.h>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <llvm/ADT/DenseSet.h>
#include <llvm/ADT/StringExtras.h>
#include <meld-builtin/Builtin.h>
#include <meld/Dialect/Codec/IR/CodecOps.h>
#include <meld/Dialect/Meld/IR/MeldOps.h>
#include <meld/Execution/BoundTable.h>
#include <meld/Execution/DeviceMemory.h>
#include <meld/Execution/Dictionary.h>
#include <meld/Execution/EncodedColumn.h>
#include <meld/Execution/GroupTable.h>
#include <meld/Execution/JitEngine.h>
#include <meld/Execution/PtxCompiler.h>
#include <meld/Execution/RunPlan.h>
#include <meld/Execution/Target.h>
#include <meldgrouprange/RangeGroupTable.h>
#include <mlir/IR/BuiltinOps.h>
#include <mlir/IR/Diagnostics.h>
#include <mlir/IR/MLIRContext.h>
#include <mlir/Parser/Parser.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <numeric>
#include <optional>
#include <string_view>

namespace sirius::meld {

namespace {

std::atomic<std::uint64_t> batches_run_so_far{0};
std::atomic<std::uint64_t> answers_left_on_device_so_far{0};
std::atomic<std::uint64_t> rows_answered_so_far{0};
std::atomic<std::uint64_t> columns_read_encoded_so_far{0};
std::atomic<std::uint64_t> plans_parsed_so_far{0};
std::atomic<std::uint64_t> tables_built_so_far{0};

void register_once()
{
  static std::once_flag registered;
  std::call_once(registered, [] {
    mlir::meld::registerBuiltinLowering();
    mlir::meld::registerBuiltinExecution();
    mlir::meld::registerRangeGroupTable();
  });
}

/// A context of one call at a time: a context is not shared between threads, and Sirius runs a
/// pipeline on as many as it has. Meld's caches of compiled code outlive it.
class session {
 public:
  session() : _context(make_registry(), mlir::MLIRContext::Threading::DISABLED)
  {
    _handler.emplace(&_context, [this](mlir::Diagnostic& diagnostic) {
      if (!_diagnostics.empty()) { _diagnostics += "\n"; }
      _diagnostics += diagnostic.str();
      for (mlir::Diagnostic const& note : diagnostic.getNotes()) {
        _diagnostics += "\n  note: " + note.str();
      }
      return mlir::success();
    });
  }

  [[nodiscard]] std::string why(std::string const& what) const
  {
    return _diagnostics.empty() ? what : what + ": " + _diagnostics;
  }

  /// Forgets what earlier calls in this session said, for the next one to say its own.
  void clear() { _diagnostics.clear(); }

  mlir::MLIRContext& context() { return _context; }

 private:
  static mlir::DialectRegistry make_registry()
  {
    mlir::DialectRegistry registry;
    mlir::meld::registerJitDialects(registry);
    mlir::meld::registerPtxDialects(registry);
    return registry;
  }

  mlir::MLIRContext _context;
  std::string _diagnostics;
  std::optional<mlir::ScopedDiagnosticHandler> _handler;
};

struct parsed_plan {
  /// The text the module was parsed from, which Meld keeps the code compiled for it by.
  std::string_view text;
  mlir::OwningOpRef<mlir::ModuleOp> module;
  mlir::meld::PlanInputs inputs;
  mlir::meld::TableInput table;
  /// The table a join's build batch is bound to, which only a plan that joins reads.
  std::optional<mlir::meld::TableInput> build;
};

std::optional<parsed_plan> parse(session& session, std::string const& plan)
{
  nvtx_scoped_range nvtx_range{"meld_unit::parse"};
  plans_parsed_so_far.fetch_add(1, std::memory_order_relaxed);
  parsed_plan parsed;
  parsed.text   = plan;
  parsed.module = mlir::parseSourceString<mlir::ModuleOp>(plan, &session.context());
  if (!parsed.module) { return std::nullopt; }
  auto inputs = mlir::meld::planInputs(*parsed.module);
  if (mlir::failed(inputs)) { return std::nullopt; }
  auto tables = mlir::meld::tablesToBind(*inputs, parsed.module->getLoc());
  if (mlir::failed(tables)) { return std::nullopt; }
  if (inputs->size() != 1 || tables->empty() || tables->size() > 2) {
    parsed.module->emitError()
      << "a unit has one root reading a batch, and a build batch if it joins; this plan has "
      << inputs->size() << " roots reading " << tables->size() << " tables";
    return std::nullopt;
  }
  parsed.inputs = std::move(*inputs);
  parsed.table  = std::move(tables->front());
  if (tables->size() == 2) { parsed.build = std::move(tables->back()); }
  return parsed;
}

/// Meld's device memory from a resource of Sirius's, so that what a run takes is counted and
/// pooled with the rest of what Sirius takes.
class resource_allocator final : public mlir::meld::DeviceAllocator {
 public:
  explicit resource_allocator(::cuda::mr::device_resource_ref const& mr) : _mr(mr) {}

  arrow::Result<void*> allocate(std::int64_t bytes, void* stream) override
  {
    try {
      return _mr.allocate(
        stream_of(stream), static_cast<std::size_t>(bytes), rmm::CUDA_ALLOCATION_ALIGNMENT);
    } catch (rmm::out_of_memory const& error) {
      if (!_out_of_memory) { _out_of_memory = std::current_exception(); }
      return arrow::Status::OutOfMemory(error.what());
    } catch (std::exception const& error) {
      return arrow::Status::ExecutionError(error.what());
    }
  }

  void deallocate(void* pointer, std::int64_t bytes, void* stream) override
  {
    _mr.deallocate(
      stream_of(stream), pointer, static_cast<std::size_t>(bytes), rmm::CUDA_ALLOCATION_ALIGNMENT);
  }

  void rethrow_out_of_memory() const
  {
    if (_out_of_memory) { std::rethrow_exception(_out_of_memory); }
  }

 private:
  static ::cuda::stream_ref stream_of(void* stream)
  {
    return ::cuda::stream_ref{static_cast<cudaStream_t>(stream)};
  }

  ::cuda::mr::device_resource_ref _mr;
  std::exception_ptr _out_of_memory;
};

mlir::meld::RunOptions gpu_options(int device, mlir::meld::DeviceAllocator& memory)
{
  mlir::meld::RunOptions options;
  options.target          = mlir::meld::Target::Gpu;
  options.device          = device;
  options.deviceAllocator = &memory;
  // A column the cache kept would keep a batch's memory past the batch, outside what Sirius
  // accounts for.
  options.hostFragmentCacheBytes   = 0;
  options.deviceFragmentCacheBytes = 0;
  return options;
}

cudf::table_view gpu_view_of(cucascade::read_only_data_batch const& batch)
{
  return batch.get_data()->cast<cucascade::gpu_table_representation>().get_table_view();
}

std::optional<cudf::data_type> cudf_type_of(arrow::DataType const& type)
{
  switch (type.id()) {
    case arrow::Type::INT8: return cudf::data_type{cudf::type_id::INT8};
    case arrow::Type::INT16: return cudf::data_type{cudf::type_id::INT16};
    case arrow::Type::INT32: return cudf::data_type{cudf::type_id::INT32};
    case arrow::Type::INT64: return cudf::data_type{cudf::type_id::INT64};
    case arrow::Type::FLOAT: return cudf::data_type{cudf::type_id::FLOAT32};
    case arrow::Type::DOUBLE: return cudf::data_type{cudf::type_id::FLOAT64};
    case arrow::Type::DATE32: return cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};
    case arrow::Type::STRING: return cudf::data_type{cudf::type_id::STRING};
    // cuDF's scale is the power of ten the unscaled value is multiplied by, Arrow's the count of
    // digits after the point.
    case arrow::Type::DECIMAL32:
    case arrow::Type::DECIMAL64:
    case arrow::Type::DECIMAL128: {
      auto const scale = -static_cast<arrow::DecimalType const&>(type).scale();
      auto const id    = type.id() == arrow::Type::DECIMAL32   ? cudf::type_id::DECIMAL32
                         : type.id() == arrow::Type::DECIMAL64 ? cudf::type_id::DECIMAL64
                                                               : cudf::type_id::DECIMAL128;
      return cudf::data_type{id, scale};
    }
    default: return std::nullopt;
  }
}

/// Where the batch's column @p field names sits among @p column_names.
std::size_t column_of(arrow::Field const& field, std::vector<std::string> const& column_names)
{
  auto named = std::find(column_names.begin(), column_names.end(), field.name());
  if (named == column_names.end()) {
    throw internal_exception("Meld reads a column '{}' the batch does not have", field.name());
  }
  return static_cast<std::size_t>(std::distance(column_names.begin(), named));
}

cudf::data_type read_type(arrow::Field const& field)
{
  auto type = cudf_type_of(*field.type());
  if (!type) {
    throw internal_exception("Meld reads '{}' as {}, which Sirius has no column of",
                             field.name(),
                             field.type()->ToString());
  }
  return *type;
}

/// @p column as Meld reads it, where cuDF holds it, uncopied. A strings column is its offsets,
/// 32-bit or 64-bit, read as the values, and its chars, read as the one channel the offsets reach
/// into.
mlir::meld::BoundColumn plain_column(std::shared_ptr<arrow::Field> const& field,
                                     cudf::column_view const& column,
                                     ::cuda::stream_ref stream)
{
  if (read_type(*field) != column.type()) {
    throw internal_exception(
      "Meld reads '{}' as {}, and the batch does not", field->name(), field->type()->ToString());
  }
  mlir::meld::ColumnChunk chunk;
  chunk.rows   = column.size();
  chunk.offset = column.offset();
  if (column.type().id() == cudf::type_id::STRING && column.is_empty()) {
    // cuDF's empty strings column may have no offsets at all, and no row reads them.
    chunk.channels.push_back({});
  } else if (column.type().id() == cudf::type_id::STRING) {
    cudf::strings_column_view strings(column);
    auto const offsets = strings.offsets();
    chunk.offsetBytes  = cudf::size_of(offsets.type());
    chunk.values       = mlir::meld::DataBuffer::device(
      offsets.head(), (column.offset() + column.size() + 1) * chunk.offsetBytes, nullptr);
    chunk.channels.push_back({mlir::meld::DataBuffer::device(
                                strings.chars_begin(stream), strings.chars_size(stream), nullptr),
                              0,
                              0});
  } else {
    chunk.values = mlir::meld::DataBuffer::device(
      column.head(), (column.offset() + column.size()) * cudf::size_of(column.type()), nullptr);
  }
  chunk.nullCount = column.null_count();
  if (chunk.nullCount > 0) {
    chunk.validity = mlir::meld::DataBuffer::device(
      column.null_mask(),
      cudf::bitmask_allocation_size_bytes(column.offset() + column.size()),
      nullptr);
  }
  mlir::meld::BoundColumn bound_column;
  bound_column.field = field;
  bound_column.chunks.push_back(std::move(chunk));
  return bound_column;
}

/// The batch's columns as Meld reads them: each one as plain_column() reads it.
mlir::meld::BoundTable bind_batch(cudf::table_view const& batch,
                                  mlir::meld::TableInput const& table,
                                  std::vector<std::string> const& column_names,
                                  ::cuda::stream_ref stream)
{
  mlir::meld::BoundTable bound;
  bound.rows = batch.num_rows();
  for (auto const& field : table.schema->fields()) {
    bound.columns.push_back(
      plain_column(field, batch.column(column_of(*field, column_names)), stream));
  }
  return bound;
}

/// A column of @p batch as Simpatico stored it, encoded as Meld reads it, or null where Meld does
/// not decode its plan. Kept with @p blob, which holds @p batch, where there is one.
std::shared_ptr<simpatico::fused_column_encoding const> fused_encoding(
  simpatico::compressed_table const& batch,
  compressed_device_blob const* blob,
  std::size_t column,
  ::cuda::stream_ref stream)
{
  if (blob != nullptr) { return blob->fused_encoding(column, stream); }
  auto const& plan = batch.columns[column].plan_tree;
  if (!plan) { return nullptr; }
  auto encoding = simpatico::fused_encoding_of(*plan, stream);
  if (!encoding) { return nullptr; }
  return std::make_shared<simpatico::fused_column_encoding const>(std::move(*encoding));
}

/// A column Simpatico stored as @p encoding, read by Meld through its scheme, or nothing where
/// Meld cannot read it as @p field.
std::optional<mlir::meld::BoundColumn> encoded_column(
  session& session,
  std::shared_ptr<arrow::Field> const& field,
  std::shared_ptr<simpatico::fused_column_encoding const> const& encoding)
{
  if (!encoding) { return std::nullopt; }
  mlir::Block parsed;
  if (mlir::failed(mlir::parseSourceString(
        encoding->scheme, &parsed, mlir::ParserConfig(&session.context())))) {
    throw internal_exception(session.why("Meld cannot read the scheme Simpatico writes"));
  }
  auto scheme = mlir::dyn_cast<mlir::meld::codec::SchemeOp>(parsed.front());
  if (!scheme) { throw internal_exception("Simpatico writes a scheme that is not a codec.scheme"); }

  std::vector<mlir::meld::DataBuffer> channels;
  channels.reserve(encoding->channels.size());
  for (auto const& channel : encoding->channels) {
    channels.push_back(mlir::meld::DataBuffer::device(
      channel.data, static_cast<std::int64_t>(channel.bytes), nullptr));
  }
  mlir::meld::DataBuffer validity;
  if (encoding->validity.data != nullptr) {
    validity = mlir::meld::DataBuffer::device(
      encoding->validity.data, static_cast<std::int64_t>(encoding->validity.bytes), nullptr);
  }
  auto bound = mlir::meld::makeEncodedColumn(
    scheme, field, encoding->num_rows, std::move(channels), validity, encoding->null_count);
  if (!bound.ok()) {
    SIRIUS_LOG_DEBUG("[meld] Simpatico decodes '{}': {}", field->name(), bound.status().ToString());
    return std::nullopt;
  }
  return std::move(*bound);
}

/// A compressed batch's columns as Meld reads them: compressed where Meld decodes them, and
/// decoded by Simpatico into @p decoded otherwise, which has to outlive the run.
mlir::meld::BoundTable bind_compressed_batch(session& session,
                                             simpatico::compressed_table const& batch,
                                             compressed_device_blob const* blob,
                                             std::span<std::size_t const> columns,
                                             mlir::meld::TableInput const& table,
                                             std::vector<std::string> const& column_names,
                                             std::vector<std::unique_ptr<cudf::column>>& decoded,
                                             ::cuda::stream_ref stream,
                                             ::cuda::mr::device_resource_ref const& mr)
{
  mlir::meld::BoundTable bound;
  bound.rows = batch.num_rows();
  for (auto const& field : table.schema->fields()) {
    auto const index = column_of(*field, column_names);
    if (index >= columns.size() || columns[index] >= batch.columns.size()) {
      throw internal_exception("the compressed batch has no column '{}'", field->name());
    }
    if (auto encoded =
          encoded_column(session, field, fused_encoding(batch, blob, columns[index], stream))) {
      bound.columns.push_back(std::move(*encoded));
      columns_read_encoded_so_far.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    std::string error;
    auto plain = simpatico::decompress_column_full(batch, columns[index], stream, mr, &error);
    if (!plain) {
      throw internal_exception("Simpatico cannot decode '{}': {}", field->name(), error);
    }
    auto const type = read_type(*field);
    if (plain->type() != type) {
      if (!can_restore_to(plain->type(), type)) {
        throw internal_exception("Meld reads '{}' as {}, which its {} cannot be widened to",
                                 field->name(),
                                 field->type()->ToString(),
                                 cudf::type_to_name(plain->type()));
      }
      plain = cast_through_rep(plain->view(), type, stream, mr);
    }
    bound.columns.push_back(plain_column(field, plain->view(), stream));
    decoded.push_back(std::move(plain));
  }
  return bound;
}

/// Meld's answer, which it left on the GPU, copied there into columns allocated from @p mr.
std::unique_ptr<cudf::table> to_cudf(mlir::meld::BoundTable const& answer,
                                     ::cuda::stream_ref stream,
                                     ::cuda::mr::device_resource_ref const& mr)
{
  nvtx_scoped_range nvtx_range{"meld_unit::to_cudf"};
  std::vector<std::unique_ptr<cudf::column>> columns;
  for (auto const& column : answer.columns) {
    auto type = cudf_type_of(*column.field->type());
    if (!type || column.chunks.size() != 1) {
      throw internal_exception("Meld answers '{}' as {}, not one column Sirius takes",
                               column.field->name(),
                               column.field->type()->ToString());
    }
    auto const& chunk = column.chunks.front();
    auto const rows   = static_cast<cudf::size_type>(chunk.rows);
    auto const offset = static_cast<cudf::size_type>(chunk.offset);
    // cuDF reads a null mask in whole padded words, past the bytes Meld allocates for it.
    rmm::device_buffer padded;
    cudf::bitmask_type const* mask = nullptr;
    cudf::size_type nulls          = 0;
    if (chunk.validity.present()) {
      auto const bits = static_cast<std::size_t>(offset) + static_cast<std::size_t>(rows);
      auto const held = (bits + 7) / 8;
      if (static_cast<std::size_t>(chunk.validity.bytes) < held) {
        throw internal_exception("Meld answers '{}' with too few validity bits",
                                 column.field->name());
      }
      padded = rmm::device_buffer(cudf::bitmask_allocation_size_bytes(bits), stream, mr);
      CUDF_CUDA_TRY(
        cudaMemcpyAsync(padded.data(), chunk.validity.data, held, cudaMemcpyDefault, stream.get()));
      mask  = static_cast<cudf::bitmask_type const*>(padded.data());
      nulls = chunk.nullCount >= 0 ? static_cast<cudf::size_type>(chunk.nullCount)
                                   : cudf::null_count(mask, offset, offset + rows, stream);
    }
    if (type->id() == cudf::type_id::STRING) {
      cudf::column_view offsets(
        cudf::data_type{cudf::type_id::INT32}, offset + rows + 1, chunk.values.data, nullptr, 0);
      cudf::column_view view(
        *type, rows, chunk.channels.front().buffer.data, mask, nulls, offset, {offsets});
      columns.push_back(std::make_unique<cudf::column>(view, stream, mr));
      continue;
    }
    cudf::column_view view(*type, rows, chunk.values.data, mask, nulls, offset);
    columns.push_back(std::make_unique<cudf::column>(view, stream, mr));
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

}  // namespace

struct meld_unit::parsed_copy {
  /// The session the plan was parsed in, whose context its module is of.
  session context;
  parsed_plan parsed;
};

/// A copy of the unit's plan that a run has to itself, handed back to the unit when the run is
/// over. The run consumes the module it is given, so it is given a clone of the copy's.
class meld_unit::plan_lease {
 public:
  explicit plan_lease(meld_unit const& unit) : _unit(unit)
  {
    {
      std::scoped_lock held(unit._parsed_mutex);
      if (!unit._parsed.empty()) {
        _copy = std::move(unit._parsed.back());
        unit._parsed.pop_back();
      } else {
        unit._parsed.reserve(unit._copies + 1);
        ++unit._copies;
      }
    }
    if (!_copy) {
      _copy       = std::make_unique<parsed_copy>();
      auto parsed = parse(_copy->context, unit._plan);
      if (!parsed) {
        throw internal_exception(_copy->context.why("Meld cannot read a plan it checked"));
      }
      _copy->parsed = std::move(*parsed);
    }
    _copy->context.clear();
    auto& kept = _copy->parsed;
    _run       = {kept.text, kept.module->clone(), kept.inputs, kept.table, kept.build};
  }

  plan_lease(plan_lease const&)            = delete;
  plan_lease& operator=(plan_lease const&) = delete;
  plan_lease(plan_lease&&)                 = delete;
  plan_lease& operator=(plan_lease&&)      = delete;

  ~plan_lease()
  {
    // The clone is of the copy's context, which the next run of the copy may be using.
    _run.module = nullptr;
    std::scoped_lock held(_unit._parsed_mutex);
    // Room was already reserved, so this will not throw.
    _unit._parsed.push_back(std::move(_copy));
  }

  [[nodiscard]] session& run_session() { return _copy->context; }
  [[nodiscard]] parsed_plan& plan() { return _run; }

 private:
  meld_unit const& _unit;
  std::unique_ptr<parsed_copy> _copy;
  parsed_plan _run;
};

meld_unit::meld_unit(std::string plan,
                     std::vector<std::string> column_names,
                     std::vector<std::string> build_column_names,
                     std::vector<cudf::data_type> answer_types,
                     std::chrono::nanoseconds check_time)
  : _plan(std::move(plan)),
    _column_names(std::move(column_names)),
    _build_column_names(std::move(build_column_names)),
    _answer_types(std::move(answer_types)),
    _check_time(check_time)
{
}

meld_unit::~meld_unit() = default;

std::unique_ptr<meld_unit> meld_unit::check(std::string plan,
                                            std::vector<std::string> column_names,
                                            std::string& why)
{
  return check(std::move(plan), std::move(column_names), {}, why);
}

std::unique_ptr<meld_unit> meld_unit::check(std::string plan,
                                            std::vector<std::string> column_names,
                                            std::vector<std::string> build_column_names,
                                            std::string& why)
{
  nvtx_scoped_range nvtx_range{"meld_unit::check"};
  auto const started = std::chrono::steady_clock::now();
  register_once();
  // Kept for the unit's first run, which would otherwise parse the plan again.
  auto copy        = std::make_unique<parsed_copy>();
  session& session = copy->context;
  auto parsed      = parse(session, plan);
  if (!parsed) {
    why = session.why("Meld cannot read the plan");
    return nullptr;
  }
  if (parsed->build.has_value() == build_column_names.empty()) {
    why = parsed->build ? "the plan joins, and there is no build batch to join"
                        : "there is a build batch, and the plan does not join";
    return nullptr;
  }

  llvm::StringMap<std::shared_ptr<arrow::Table>> tables;
  auto read_empty = [&](mlir::meld::TableInput const& table,
                        std::vector<std::string> const& names) {
    for (auto const& field : table.schema->fields()) {
      if (std::find(names.begin(), names.end(), field->name()) == names.end()) {
        why = "the plan reads a column '" + field->name() + "' the batches do not have";
        return false;
      }
    }
    auto empty = arrow::Table::MakeEmpty(table.schema);
    if (!empty.ok()) {
      why = "Meld cannot make an empty table: " + empty.status().ToString();
      return false;
    }
    tables[table.tableName] = *empty;
    return true;
  };
  if (!read_empty(parsed->table, column_names) ||
      (parsed->build && !read_empty(*parsed->build, build_column_names))) {
    return nullptr;
  }

  resource_allocator memory(cudf::get_current_device_resource_ref());
  auto options    = gpu_options(rmm::get_current_cuda_device().value(), memory);
  options.planKey = parsed->text;
  // The run consumes the module it is given, and the parsed one is kept.
  mlir::OwningOpRef<mlir::ModuleOp> checked = parsed->module->clone();
  auto answers =
    mlir::meld::runPlan(*checked, parsed->inputs, tables, mlir::meld::DictionaryMap(), options);
  if (mlir::failed(answers)) {
    why = session.why("Meld cannot run the plan");
    return nullptr;
  }

  std::vector<cudf::data_type> answer_types;
  for (auto const& field : answers->front()->schema()->fields()) {
    auto type = cudf_type_of(*field->type());
    if (!type) {
      why = "Meld answers with a " + field->type()->ToString() + " Sirius does not take";
      return nullptr;
    }
    answer_types.push_back(*type);
  }
  auto unit         = std::unique_ptr<meld_unit>(new meld_unit(std::move(plan),
                                                       std::move(column_names),
                                                       std::move(build_column_names),
                                                       std::move(answer_types),
                                                       std::chrono::steady_clock::now() - started));
  copy->parsed      = std::move(*parsed);
  copy->parsed.text = unit->_plan;
  // Only insertions after a reserve() are guaranteed not to reallocate within the capacity.
  unit->_parsed.reserve(1);
  unit->_parsed.push_back(std::move(copy));
  unit->_copies = 1;
  return unit;
}

quent::DynamicAttributes meld_unit::telemetry_attributes() const
{
  quent::DynamicAttributes attributes;
  attributes.add("meld_check_ns", static_cast<std::uint64_t>(_check_time.count()));
  attributes.add("meld_plan", _plan);
  return attributes;
}

struct meld_join_table {
  /// What the tables' device memory came from, which outlasts them.
  std::unique_ptr<mlir::meld::DeviceAllocator> memory;
  std::shared_ptr<mlir::meld::BuiltJoinTables const> tables;
};

namespace {

/// The lowest and highest of @p column's values, where it is a plain integer column on the GPU
/// holding no NULL and some rows.
std::optional<std::pair<std::int64_t, std::int64_t>> range_of(mlir::meld::BoundColumn const& column,
                                                              ::cuda::stream_ref stream)
{
  if (column.encoded()) { return std::nullopt; }
  auto const type = cudf_type_of(*column.field->type());
  if (!type || (type->id() != cudf::type_id::INT32 && type->id() != cudf::type_id::INT64)) {
    return std::nullopt;
  }
  auto value_of = [&](cudf::scalar const& scalar) -> std::int64_t {
    if (type->id() == cudf::type_id::INT32) {
      return static_cast<cudf::numeric_scalar<std::int32_t> const&>(scalar).value(stream);
    }
    return static_cast<cudf::numeric_scalar<std::int64_t> const&>(scalar).value(stream);
  };
  std::optional<std::pair<std::int64_t, std::int64_t>> range;
  for (auto const& chunk : column.chunks) {
    if (chunk.nullCount != 0 || !chunk.channels.empty()) { return std::nullopt; }
    if (chunk.rows == 0) { continue; }
    cudf::column_view const view(*type,
                                 static_cast<cudf::size_type>(chunk.rows),
                                 chunk.values.data,
                                 nullptr,
                                 0,
                                 static_cast<cudf::size_type>(chunk.offset));
    auto const [low, high] = cudf::minmax(view, stream);
    auto const chunk_range = std::pair{value_of(*low), value_of(*high)};
    range                  = range ? std::pair{std::min(range->first, chunk_range.first),
                              std::max(range->second, chunk_range.second)}
                                   : chunk_range;
  }
  return range;
}

/// Gives each grouping by one integer column whose keys @p tables hold in a narrow enough range the
/// range table, telling the column the range it holds, and answers the chooser that says so.
///
/// A range table finds a group's slot by subtracting rather than by hashing and probing, and its
/// slots run from the lowest key to the highest: every one of them is cleared, and walked when the
/// groups are squeezed together, so it is only taken where there are not many more slots than rows.
mlir::meld::GroupTableChooser choose_group_tables(mlir::ModuleOp module,
                                                  llvm::StringMap<mlir::meld::BoundTable>& tables,
                                                  ::cuda::stream_ref stream)
{
  constexpr std::int64_t slots_per_row = 2;
  // Below this many slots a range table is worth it whatever the rows.
  constexpr std::int64_t few_slots = std::int64_t{1} << 16;

  llvm::DenseSet<mlir::Operation*> ranged;
  module.walk([&](mlir::meld::AggregateOp aggregate) {
    auto const keys = mlir::meld::groupKeyColumnsOf(aggregate);
    if (keys.size() != 1 || !keys.front()) { return; }
    auto table =
      tables.find(llvm::join(keys.front().table.getAsValueRange<mlir::StringAttr>(), "."));
    if (table == tables.end()) { return; }
    for (auto& column : table->second.columns) {
      if (column.field->name() != keys.front().column.strref()) { continue; }
      auto const& metadata = column.field->metadata();
      if (metadata && metadata->Contains(mlir::meld::rangeLowMetadata)) {
        ranged.insert(aggregate);
        return;
      }
      auto const range = range_of(column, stream);
      // A key below zero would be widened to a word the range does not start from.
      if (!range || range->first < 0) { return; }
      if (range->second - range->first >= std::max(few_slots, slots_per_row * table->second.rows)) {
        return;
      }
      auto const slots = range->second - range->first + 1;
      column.field     = column.field->WithMetadata(
        arrow::key_value_metadata({mlir::meld::rangeLowMetadata, mlir::meld::rangeSlotsMetadata},
                                      {std::to_string(range->first), std::to_string(slots)}));
      ranged.insert(aggregate);
      return;
    }
  });
  return [ranged = std::move(ranged)](mlir::meld::AggregateOp aggregate) -> llvm::StringRef {
    return ranged.contains(aggregate) ? llvm::StringRef(mlir::meld::rangeGroupTableKind)
                                      : llvm::StringRef(mlir::meld::openAddressingGroupTableKind);
  };
}

std::unique_ptr<cudf::table> run_bound(session& session,
                                       parsed_plan& parsed,
                                       mlir::meld::BoundTable bound,
                                       std::optional<mlir::meld::BoundTable> build,
                                       ::cuda::stream_ref stream,
                                       ::cuda::mr::device_resource_ref const& mr,
                                       meld_join_table const* join_table = nullptr)
{
  resource_allocator memory(mr);
  llvm::StringMap<mlir::meld::BoundTable> tables;
  tables[parsed.table.tableName] = std::move(bound);
  if (parsed.build.has_value() != build.has_value()) {
    throw internal_exception("a unit that joins runs over a build batch, and only such a unit");
  }
  if (build) { tables[parsed.build->tableName] = std::move(*build); }
  auto options = gpu_options(rmm::get_current_cuda_device().value(), memory);
  if (join_table) { options.joinTables = join_table->tables; }
  options.planKey          = parsed.text;
  options.chooseGroupTable = choose_group_tables(*parsed.module, tables, stream);
  stream.sync();
  auto answers = [&] {
    nvtx_scoped_range run_plan_range{"meld_unit::run_plan"};
    return mlir::meld::runPlanForDeviceResult(
      *parsed.module, parsed.inputs, tables, mlir::meld::DictionaryMap(), options);
  }();
  if (mlir::failed(answers)) {
    memory.rethrow_out_of_memory();
    throw internal_exception(session.why("Meld could not run the plan"));
  }
  auto const& answer = answers->front();
  // Meld gives its memory back on a stream of its own, which the copies have to be done with
  // first, including those queued before one failed.
  auto table = [&] {
    try {
      return to_cudf(answer.table, stream, mr);
    } catch (...) {
      stream.sync();
      throw;
    }
  }();
  stream.sync();
  batches_run_so_far.fetch_add(1, std::memory_order_relaxed);
  rows_answered_so_far.fetch_add(static_cast<std::uint64_t>(answer.table.rows),
                                 std::memory_order_relaxed);
  if (!answer.copiedOver) { answers_left_on_device_so_far.fetch_add(1, std::memory_order_relaxed); }
  return table;
}

}  // namespace

std::unique_ptr<cudf::table> meld_unit::run(cudf::table_view const& batch,
                                            ::cuda::stream_ref stream,
                                            ::cuda::mr::device_resource_ref const& mr) const
{
  nvtx_scoped_range nvtx_range{"meld_unit::run"};
  plan_lease lease(*this);
  auto& parsed = lease.plan();
  return run_bound(lease.run_session(),
                   parsed,
                   bind_batch(batch, parsed.table, _column_names, stream),
                   std::nullopt,
                   stream,
                   mr);
}

std::unique_ptr<cudf::table> meld_unit::run(cudf::table_view const& batch,
                                            cudf::table_view const& build,
                                            ::cuda::stream_ref stream,
                                            ::cuda::mr::device_resource_ref const& mr) const
{
  nvtx_scoped_range nvtx_range{"meld_unit::run"};
  plan_lease lease(*this);
  auto& parsed = lease.plan();
  if (!parsed.build) { throw internal_exception("a unit that does not join is run over a build"); }
  return run_bound(lease.run_session(),
                   parsed,
                   bind_batch(batch, parsed.table, _column_names, stream),
                   bind_batch(build, *parsed.build, _build_column_names, stream),
                   stream,
                   mr);
}

std::shared_ptr<meld_join_table const> meld_unit::build(
  cudf::table_view const& build,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref const& mr) const
{
  nvtx_scoped_range nvtx_range{"meld_unit::build"};
  plan_lease lease(*this);
  auto& parsed = lease.plan();
  if (!parsed.build) { throw internal_exception("a unit that does not join is built a table"); }

  auto table      = std::make_shared<meld_join_table>();
  auto memory     = std::make_unique<resource_allocator>(mr);
  auto& allocator = *memory;
  table->memory   = std::move(memory);
  llvm::StringMap<mlir::meld::BoundTable> tables;
  tables[parsed.build->tableName] = bind_batch(build, *parsed.build, _build_column_names, stream);
  auto options                    = gpu_options(rmm::get_current_cuda_device().value(), allocator);
  options.planKey                 = parsed.text;
  stream.sync();
  auto built = mlir::meld::buildJoinTables(
    *parsed.module, parsed.inputs, tables, mlir::meld::DictionaryMap(), options);
  if (mlir::failed(built)) {
    allocator.rethrow_out_of_memory();
    throw internal_exception(lease.run_session().why("Meld could not build a join's table"));
  }
  table->tables = std::move(*built);
  tables_built_so_far.fetch_add(1, std::memory_order_relaxed);
  return table;
}

std::unique_ptr<cudf::table> meld_unit::run(cudf::table_view const& batch,
                                            cudf::table_view const& build,
                                            meld_join_table const& table,
                                            ::cuda::stream_ref stream,
                                            ::cuda::mr::device_resource_ref const& mr) const
{
  nvtx_scoped_range nvtx_range{"meld_unit::run"};
  plan_lease lease(*this);
  auto& parsed = lease.plan();
  if (!parsed.build) { throw internal_exception("a unit that does not join is run over a build"); }
  return run_bound(lease.run_session(),
                   parsed,
                   bind_batch(batch, parsed.table, _column_names, stream),
                   bind_batch(build, *parsed.build, _build_column_names, stream),
                   stream,
                   mr,
                   &table);
}

std::unique_ptr<cudf::table> meld_unit::run(simpatico::compressed_table const& batch,
                                            std::span<std::size_t const> columns,
                                            ::cuda::stream_ref stream,
                                            ::cuda::mr::device_resource_ref const& mr) const
{
  return run(batch, nullptr, columns, stream, mr);
}

std::unique_ptr<cudf::table> meld_unit::run(simpatico::compressed_table const& batch,
                                            compressed_device_blob const* blob,
                                            std::span<std::size_t const> columns,
                                            ::cuda::stream_ref stream,
                                            ::cuda::mr::device_resource_ref const& mr) const
{
  nvtx_scoped_range nvtx_range{"meld_unit::run"};
  plan_lease lease(*this);
  auto& session = lease.run_session();
  auto& parsed  = lease.plan();
  std::vector<std::unique_ptr<cudf::column>> decoded;
  auto bound = bind_compressed_batch(
    session, batch, blob, columns, parsed.table, _column_names, decoded, stream, mr);
  return run_bound(session, parsed, std::move(bound), std::nullopt, stream, mr);
}

std::unique_ptr<cudf::table> meld_unit::run(cucascade::idata_representation const& batch,
                                            ::cuda::stream_ref stream,
                                            ::cuda::mr::device_resource_ref const& mr) const
{
  if (auto const* compressed = dynamic_cast<compressed_device_representation const*>(&batch)) {
    auto const& selected = compressed->selected_indices();
    std::vector<std::size_t> all;
    if (!selected) {
      all.resize(compressed->column_names().size());
      std::iota(all.begin(), all.end(), std::size_t{0});
    }
    return run(compressed->table(), compressed->blob(), selected ? *selected : all, stream, mr);
  }
  return run(batch.cast<cucascade::gpu_table_representation>().get_table_view(), stream, mr);
}

std::unique_ptr<op::operator_data> meld_unit::execute(
  op::operator_data const& input,
  ::cuda::stream_ref stream,
  telemetry::batch_telemetry_info const& telemetry) const
{
  auto const& batches = dynamic_cast<op::pipelineable_operator_data const&>(input);
  std::vector<std::shared_ptr<cucascade::data_batch>> answers;
  if (!_build_column_names.empty()) {
    auto const& pair = batches.get_read_only_batches();
    if (pair.size() != 2) {
      throw internal_exception("a unit that joins runs over a probe and a build batch, not {}",
                               pair.size());
    }
    auto* space = pair[0].get_memory_space();
    // A batch with no data has no space, and an inner join of it answers no rows.
    if (!space || !pair[1].get_memory_space()) {
      return std::make_unique<op::pipelineable_operator_data>(answers);
    }
    answers.push_back(make_data_batch(
      run(gpu_view_of(pair[0]), gpu_view_of(pair[1]), stream, space->get_default_allocator()),
      *space,
      stream,
      telemetry));
    return std::make_unique<op::pipelineable_operator_data>(answers);
  }
  for (auto const& batch : batches.get_read_only_batches()) {
    auto* space = batch.get_memory_space();
    if (!space) { continue; }
    answers.push_back(make_data_batch(
      run(*batch.get_data(), stream, space->get_default_allocator()), *space, stream, telemetry));
  }
  return std::make_unique<op::pipelineable_operator_data>(answers);
}

std::shared_ptr<meld_join_table const> meld_unit::build(
  cucascade::read_only_data_batch const& build, ::cuda::stream_ref stream) const
{
  return this->build(gpu_view_of(build), stream, build.get_memory_space()->get_default_allocator());
}

std::unique_ptr<op::operator_data> meld_unit::probe(
  cucascade::read_only_data_batch const& probe,
  cucascade::read_only_data_batch const& build,
  meld_join_table const& table,
  ::cuda::stream_ref stream,
  telemetry::batch_telemetry_info const& telemetry) const
{
  auto* space = probe.get_memory_space();
  std::vector<std::shared_ptr<cucascade::data_batch>> answers;
  // A probe batch with no data has no space, and an inner join of it answers no rows.
  if (!space) { return std::make_unique<op::pipelineable_operator_data>(answers); }
  answers.push_back(make_data_batch(
    run(gpu_view_of(probe), gpu_view_of(build), table, stream, space->get_default_allocator()),
    *space,
    stream,
    telemetry));
  return std::make_unique<op::pipelineable_operator_data>(answers);
}

std::uint64_t meld_unit::batches_run()
{
  return batches_run_so_far.load(std::memory_order_relaxed);
}

std::uint64_t meld_unit::answers_left_on_device()
{
  return answers_left_on_device_so_far.load(std::memory_order_relaxed);
}

std::uint64_t meld_unit::rows_answered()
{
  return rows_answered_so_far.load(std::memory_order_relaxed);
}

std::uint64_t meld_unit::columns_read_encoded()
{
  return columns_read_encoded_so_far.load(std::memory_order_relaxed);
}

std::uint64_t meld_unit::plans_parsed()
{
  return plans_parsed_so_far.load(std::memory_order_relaxed);
}

std::uint64_t meld_unit::tables_built()
{
  return tables_built_so_far.load(std::memory_order_relaxed);
}

}  // namespace sirius::meld
