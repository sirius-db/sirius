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

#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>

#include <expression_evaluator/nvrtc/poison_mask.hpp>
#include <sirius/exception.hpp>

#include <algorithm>
#include <utility>

namespace sirius::nvrtc {

namespace {

void append_new_sites(std::vector<overflow_site>& sites, std::span<overflow_site const> more)
{
  for (auto const& site : more) {
    if (std::ranges::find(sites, site) == sites.end()) { sites.push_back(site); }
  }
}

}  // namespace

poison_mask::poison_mask(bitmask_buffer bits,
                         cudf::size_type num_rows,
                         std::vector<overflow_site> sites)
  : _bits(std::make_unique<bitmask_buffer>(std::move(bits))),
    _num_rows(num_rows),
    _sites(std::move(sites))
{
}

void poison_mask::merge(poison_mask other,
                        ::cuda::stream_ref stream,
                        rmm::device_async_resource_ref mr)
{
  if (other.empty()) { return; }
  if (empty()) {
    *this = std::move(other);
    return;
  }
  if (other._num_rows != _num_rows) {
    throw internal_exception(
      "[nvrtc] cannot merge Poison Masks over {} and {} rows", _num_rows, other._num_rows);
  }
  auto const mine =
    cudf::mask_to_bools(bits(), 0, _num_rows, stream, cudf::memory_resources{mr, mr});
  auto const theirs =
    cudf::mask_to_bools(other.bits(), 0, _num_rows, stream, cudf::memory_resources{mr, mr});
  auto const either = cudf::binary_operation(mine->view(),
                                             theirs->view(),
                                             cudf::binary_operator::LOGICAL_OR,
                                             cudf::data_type{cudf::type_id::BOOL8},
                                             stream,
                                             cudf::memory_resources{mr, mr});
  _bits =
    std::move(cudf::bools_to_mask(either->view(), stream, cudf::memory_resources{mr, mr}).first);
  append_new_sites(_sites, other._sites);
}

poison_mask poison_mask::select(cudf::column_view const& selector,
                                row_test test,
                                poison_mask passing,
                                poison_mask failing,
                                ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr)
{
  if (passing.empty() && failing.empty()) { return {}; }
  auto const num_rows = selector.size();
  for (auto const* mask : {&passing, &failing}) {
    if (!mask->empty() && mask->_num_rows != num_rows) {
      throw internal_exception("[nvrtc] a Poison Mask over {} rows cannot be selected by {} rows",
                               mask->_num_rows,
                               num_rows);
    }
  }

  auto const as_bools = [&](poison_mask const& mask) {
    return mask.empty() ? nullptr
                        : cudf::mask_to_bools(
                            mask.bits(), 0, num_rows, stream, cudf::memory_resources{mr, mr});
  };
  auto const passing_rows = as_bools(passing);
  auto const failing_rows = as_bools(failing);
  // `copy_if_else` takes its first operand where the selector is valid and true, which is
  // `row_test::is_true` as it stands.
  auto const null_rows     = test == row_test::is_null
                               ? cudf::is_null(selector, stream, cudf::memory_resources{mr, mr})
                               : nullptr;
  auto const takes_passing = null_rows ? null_rows->view() : selector;
  cudf::numeric_scalar<bool> const unpoisoned{false, true, stream, cudf::memory_resources{mr, mr}};
  auto const selected =
    !failing_rows
      ? cudf::copy_if_else(
          passing_rows->view(), unpoisoned, takes_passing, stream, cudf::memory_resources{mr, mr})
    : !passing_rows
      ? cudf::copy_if_else(
          unpoisoned, failing_rows->view(), takes_passing, stream, cudf::memory_resources{mr, mr})
      : cudf::copy_if_else(passing_rows->view(),
                           failing_rows->view(),
                           takes_passing,
                           stream,
                           cudf::memory_resources{mr, mr});

  auto [bits, unpoisoned_rows] =
    cudf::bools_to_mask(selected->view(), stream, cudf::memory_resources{mr, mr});
  if (unpoisoned_rows == num_rows) { return {}; }
  poison_mask result;
  result._bits     = std::move(bits);
  result._num_rows = num_rows;
  result._sites    = std::move(passing._sites);
  append_new_sites(result._sites, failing._sites);
  return result;
}

std::unique_ptr<cudf::column> poison_mask::true_where_poisoned(
  cudf::column_view const& condition,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr) const
{
  if (empty()) {
    return std::make_unique<cudf::column>(condition, stream, cudf::memory_resources{mr, mr});
  }
  if (_num_rows != condition.size()) {
    throw internal_exception("[nvrtc] a Poison Mask over {} rows cannot be applied to {} rows",
                             _num_rows,
                             condition.size());
  }
  auto const poisoned =
    cudf::mask_to_bools(bits(), 0, _num_rows, stream, cudf::memory_resources{mr, mr});
  cudf::numeric_scalar<bool> const is_true{true, true, stream, cudf::memory_resources{mr, mr}};
  return cudf::copy_if_else(
    is_true, condition, poisoned->view(), stream, cudf::memory_resources{mr, mr});
}

}  // namespace sirius::nvrtc
