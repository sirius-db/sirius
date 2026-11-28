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

#include <cudf/strings/strings_column_view.hpp>

#include <rmm/aligned.hpp>

#include <expression_evaluator/nvrtc/constant_list.hpp>
#include <expression_evaluator/nvrtc/kernel_abi.hpp>
#include <expression_evaluator/nvrtc/kernel_scalar.hpp>
#include <sirius/exception.hpp>

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <cstring>
#include <format>
#include <string_view>
#include <variant>

namespace sirius::nvrtc {

namespace {

[[nodiscard]] void const* input_data_pointer(cudf::column_view const& col)
{
  switch (col.type().id()) {
    case cudf::type_id::INT8: return col.data<std::int8_t>();
    case cudf::type_id::INT16: return col.data<std::int16_t>();
    case cudf::type_id::INT32: return col.data<std::int32_t>();
    case cudf::type_id::INT64: return col.data<std::int64_t>();
    case cudf::type_id::UINT8: return col.data<std::uint8_t>();
    case cudf::type_id::UINT16: return col.data<std::uint16_t>();
    case cudf::type_id::UINT32: return col.data<std::uint32_t>();
    case cudf::type_id::UINT64: return col.data<std::uint64_t>();
    case cudf::type_id::FLOAT32: return col.data<float>();
    case cudf::type_id::FLOAT64: return col.data<double>();
    case cudf::type_id::BOOL8: return col.data<bool>();
    case cudf::type_id::TIMESTAMP_DAYS: return col.data<std::int32_t>();
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS: return col.data<std::int64_t>();
    case cudf::type_id::DECIMAL32: return col.data<std::int32_t>();
    case cudf::type_id::DECIMAL64: return col.data<std::int64_t>();
    case cudf::type_id::DECIMAL128: return col.data<__int128_t>();
    default:
      throw not_implemented_exception("[nvrtc] Unsupported column type: {}",
                                      cudf::type_to_name(col.type()));
  }
}

/** @brief Stores the kernel argument of the non-NULL, non-string constant @p binding at @p bytes.
 */
void store_constant_payload(scalar_constant_binding const& binding, std::uint8_t* bytes)
{
  std::visit(
    [&]<typename T>(T const& value) {
      if constexpr (std::same_as<T, std::string_view>) {
        throw internal_exception("[nvrtc] a string constant has no by-value kernel argument");
      } else {
        std::memcpy(bytes, &value, sizeof(value));
      }
    },
    to_kernel_scalar(binding.device_type, binding.payload));
}

// A Constant List block of 128-bit values is placed in the pool at a multiple of their alignment,
// so the device copy of the pool has to start at one as well.
static_assert(rmm::CUDA_ALLOCATION_ALIGNMENT % alignof(__int128_t) == 0,
              "RMM aligns a constant_pool_cache copy for every Constant List element type");

}  // namespace

std::string input_param_name(std::size_t binding_id, std::string_view field)
{
  return std::format("in_{}_{}", binding_id, field);
}

std::string constant_param_name(std::size_t binding_id, std::string_view field)
{
  return std::format("c_{}_{}", binding_id, field);
}

std::string like_pattern_param_name(std::size_t binding_id)
{
  return std::format("lp_{}", binding_id);
}

std::string constant_list_param_name(std::size_t binding_id, std::string_view field)
{
  return std::format("l_{}_{}", binding_id, field);
}

//===----------------------------------------------------------------------===//
// kernel_abi
//===----------------------------------------------------------------------===//
kernel_abi::kernel_abi(translation_context const& ctx)
{
  for (auto const& in_col : ctx.input_columns()) {
    auto const id = in_col.binding_id;
    if (in_col.physical_type.id() == cudf::type_id::STRING) {
      _string_input_bindings.push_back(id);
      add(source::INPUT_OFFSETS,
          id,
          cuda_type_name(in_col.offset_type) + " const* __restrict__",
          input_param_name(id, "offsets"));
      add(source::INPUT_CHARS, id, "char const* __restrict__", input_param_name(id, "chars"));
    } else {
      add(source::INPUT_DATA,
          id,
          cuda_type_name(in_col.physical_type) + " const* __restrict__",
          input_param_name(id, "data"));
    }
    add(source::INPUT_MASK, id, "uint32_t const* __restrict__", input_param_name(id, "mask"));
    add(source::INPUT_BIT_OFFSET, id, "int32_t", input_param_name(id, "bit_offset"));
    if (in_col.poison != nullptr) {
      add(source::INPUT_POISON, id, "uint32_t const* __restrict__", input_param_name(id, "poison"));
    }
  }
  for (auto const& pat : ctx.like_patterns()) {
    add(source::LIKE_PATTERN,
        pat.binding_id,
        "like_pattern_desc",
        like_pattern_param_name(pat.binding_id));
  }
  for (auto const& cst : ctx.constants()) {
    if (!cst.is_valid) { continue; }
    auto const id = cst.binding_id;
    if (cst.device_type.id() == cudf::type_id::STRING) {
      add(source::CONSTANT_STRING_PTR,
          id,
          "char const* __restrict__",
          constant_param_name(id, "ptr"));
      add(source::CONSTANT_STRING_LEN, id, "int32_t", constant_param_name(id, "len"));
    } else {
      add(source::CONSTANT_VALUE,
          id,
          cuda_type_name(cst.device_type),
          constant_param_name(id, "val"));
    }
  }
  for (auto const& list : ctx.constant_lists()) {
    auto const id = list.binding_id;
    add(source::CONSTANT_LIST_PTR,
        id,
        (list.element_type.id() == cudf::type_id::STRING ? std::string{"str_list_entry"}
                                                         : cuda_type_name(list.element_type)) +
          " const* __restrict__",
        constant_list_param_name(id, "ptr"));
    add(source::CONSTANT_LIST_LEN, id, "int32_t", constant_list_param_name(id, "len"));
  }
}

void kernel_abi::add(source from, std::size_t index, std::string cuda_type, std::string identifier)
{
  _parameters.push_back(kernel_parameter{std::move(cuda_type), std::move(identifier)});
  _slots.push_back(slot{from, index});
}

void kernel_abi::add_sink_parameter(std::string cuda_type, std::string identifier)
{
  add(source::SINK, 0, std::move(cuda_type), std::move(identifier));
  ++_sink_parameter_count;
}

void kernel_abi::emit_parameter_list(std::string& out) const
{
  out += "(\n";
  for (std::size_t i = 0; i < _parameters.size(); ++i) {
    out += std::format("    {} {}{}\n",
                       _parameters[i].cuda_type,
                       _parameters[i].identifier,
                       i + 1 < _parameters.size() ? "," : "");
  }
  out += ")\n";
}

void kernel_abi::emit_kernel_prelude(std::string& out) const
{
  for (auto const id : _string_input_bindings) {
    out +=
      std::format("  char const* const {0} = ({1} != nullptr) ? {2} + {1}[num_rows] : nullptr;\n",
                  input_param_name(id, "chars_end"),
                  input_param_name(id, "offsets"),
                  input_param_name(id, "chars"));
  }
}

//===----------------------------------------------------------------------===//
// kernel_arguments
//===----------------------------------------------------------------------===//
kernel_arguments::kernel_arguments(kernel_abi const& abi,
                                   translation_context const& ctx,
                                   cudf::table_view const& input,
                                   constant_pool_cache const* constant_pools,
                                   ::cuda::stream_ref stream)
  : _abi(abi),
    _inputs(ctx.input_columns().size()),
    _constants(ctx.constants().size()),
    _string_constants(ctx.constants().size()),
    _constant_lists(ctx.constant_lists().size())
{
  for (std::size_t i = 0; i < ctx.input_columns().size(); ++i) {
    auto const& binding = ctx.input_columns()[i];
    auto const col_view = input.column(binding.column_index);
    if (binding.physical_type.id() == cudf::type_id::STRING) {
      if (col_view.size() > 0 && col_view.num_children() > 0) {
        cudf::strings_column_view const scv(col_view);
        auto const offsets_col = scv.offsets();
        if (offsets_col.size() > col_view.offset() + col_view.size()) {
          if (offsets_col.type().id() == cudf::type_id::INT64) {
            _inputs[i].offsets_ptr = offsets_col.data<std::int64_t>() + col_view.offset();
          } else {
            _inputs[i].offsets_ptr = offsets_col.data<std::int32_t>() + col_view.offset();
          }
          _inputs[i].chars_ptr = scv.chars_begin(stream);
        }
      }
    } else {
      _inputs[i].data_ptr = input_data_pointer(col_view);
    }
    _inputs[i].mask_ptr   = binding.is_nullable ? col_view.null_mask() : nullptr;
    _inputs[i].bit_offset = static_cast<std::int32_t>(col_view.offset());
    _inputs[i].poison_ptr = binding.poison;
  }

  std::string pool;
  std::vector<std::size_t> string_offsets(ctx.constants().size(), 0);
  for (std::size_t i = 0; i < ctx.constants().size(); ++i) {
    auto const& cst = ctx.constants()[i];
    if (cst.device_type.id() == cudf::type_id::STRING && cst.is_valid) {
      string_offsets[i] = pool.size();
      pool.append(std::get<std::string>(cst.payload));
    }
  }
  std::vector<std::size_t> list_offsets(ctx.constant_lists().size(), 0);
  std::size_t pool_alignment = 1;
  for (std::size_t i = 0; i < ctx.constant_lists().size(); ++i) {
    auto const& list   = ctx.constant_lists()[i];
    auto const encoded = encode_constant_list(list.element_type, list.values);
    pool.resize(rmm::align_up(pool.size(), encoded.alignment), '\0');
    list_offsets[i] = pool.size();
    pool.append(encoded.bytes);
    _constant_lists[i].len = encoded.count;
    pool_alignment         = std::max(pool_alignment, encoded.alignment);
  }
  char const* pool_data = nullptr;
  if (!pool.empty()) {
    if (constant_pools == nullptr) {
      throw internal_exception(
        "[nvrtc] string constants and Constant Lists need a constant_pool_cache");
    }
    pool_data = _pool.emplace(constant_pools->acquire(pool, stream)).data();
    if (reinterpret_cast<std::uintptr_t>(pool_data) % pool_alignment != 0) {
      throw internal_exception("[nvrtc] the constant pool's device copy is not aligned to {} bytes",
                               pool_alignment);
    }
  }
  for (std::size_t i = 0; i < list_offsets.size(); ++i) {
    _constant_lists[i].ptr = pool_data + list_offsets[i];
  }
  for (std::size_t i = 0; i < ctx.constants().size(); ++i) {
    auto const& cst = ctx.constants()[i];
    if (!cst.is_valid) { continue; }
    if (cst.device_type.id() == cudf::type_id::STRING) {
      _string_constants[i].ptr = pool_data + string_offsets[i];
      _string_constants[i].len =
        static_cast<std::int32_t>(std::get<std::string>(cst.payload).size());
    } else {
      store_constant_payload(cst, _constants[i].val_bytes.data());
    }
  }

  static_assert(sizeof(sirius::detail::like_multiliteral_literal_desc) == 88 &&
                  sizeof(sirius::detail::like_multiliteral_pattern_desc) == 360,
                "like_pattern_desc in the device runtime mirrors this layout");
  _pointers.reserve(abi._slots.size());
  for (auto const& s : abi._slots) {
    switch (s.from) {
      case kernel_abi::source::INPUT_DATA: _pointers.push_back(&_inputs[s.index].data_ptr); break;
      case kernel_abi::source::INPUT_OFFSETS:
        _pointers.push_back(&_inputs[s.index].offsets_ptr);
        break;
      case kernel_abi::source::INPUT_CHARS: _pointers.push_back(&_inputs[s.index].chars_ptr); break;
      case kernel_abi::source::INPUT_MASK: _pointers.push_back(&_inputs[s.index].mask_ptr); break;
      case kernel_abi::source::INPUT_BIT_OFFSET:
        _pointers.push_back(&_inputs[s.index].bit_offset);
        break;
      case kernel_abi::source::INPUT_POISON:
        _pointers.push_back(&_inputs[s.index].poison_ptr);
        break;
      case kernel_abi::source::LIKE_PATTERN:
        // cuLaunchKernel takes `void**` to argument values it only reads; the descriptor lives in
        // the (const) translation context, which must outlive the launch.
        _pointers.push_back(
          const_cast<void*>(static_cast<void const*>(&ctx.like_patterns()[s.index].descriptor)));
        break;
      case kernel_abi::source::CONSTANT_VALUE:
        _pointers.push_back(&_constants[s.index].val_bytes[0]);
        break;
      case kernel_abi::source::CONSTANT_STRING_PTR:
        _pointers.push_back(&_string_constants[s.index].ptr);
        break;
      case kernel_abi::source::CONSTANT_STRING_LEN:
        _pointers.push_back(&_string_constants[s.index].len);
        break;
      case kernel_abi::source::CONSTANT_LIST_PTR:
        _pointers.push_back(&_constant_lists[s.index].ptr);
        break;
      case kernel_abi::source::CONSTANT_LIST_LEN:
        _pointers.push_back(&_constant_lists[s.index].len);
        break;
      case kernel_abi::source::SINK: break;  // supplied by add_sink_argument
    }
  }
}

void kernel_arguments::add_sink_argument(void* host_value)
{
  if (_sink_arguments_added >= _abi.sink_parameter_count()) {
    throw internal_exception("[nvrtc] more sink arguments than sink parameters");
  }
  _pointers.push_back(host_value);
  ++_sink_arguments_added;
}

void** kernel_arguments::data()
{
  if (_sink_arguments_added != _abi.sink_parameter_count()) {
    throw internal_exception("[nvrtc] {} of {} sink arguments supplied",
                             _sink_arguments_added,
                             _abi.sink_parameter_count());
  }
  return _pointers.data();
}

}  // namespace sirius::nvrtc
