/* Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/deletion_mask_plan.hpp"
#include "sirius/exception.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/cudf_utils.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <stdexcept>

namespace sirius::op::scan::paimon_parquet {
namespace {
__global__ void mark_visible(
  bool* keep, int64_t rows, dv::mask_run const* runs, std::size_t count, uint8_t const* bits)
{
  auto const index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows) return;
  std::size_t lo = 0;
  while (lo + 1 < count) {
    auto mid = (lo + count) / 2;
    if (runs[mid].begin <= index)
      lo = mid;
    else
      count = mid;
  }
  auto const run = runs[lo];
  auto const bit = run.bit + (index - run.begin);
  keep[index]    = run.bit < 0 || (bits[bit / 8] & (1u << (bit % 8))) == 0;
}

struct pending_reads {
  owning_table_view input;
  std::vector<file_deletions> files;
  dv::mask_plan plan;
  std::unique_ptr<rmm::device_buffer> device;
  std::unique_ptr<cudf::column> keep;
  std::unique_ptr<cudf::table> output;
};
}  // namespace

owning_table_view apply_deletion_vectors(owning_table_view input,
                                         row_lineage const& positions,
                                         std::vector<file_deletions> files,
                                         deletion_mask_bytes budget,
                                         ::cuda::stream_ref stream,
                                         rmm::device_async_resource_ref mr,
                                         std::stop_token stop)
{
  auto rows = input.num_rows();
  auto plan = dv::plan_masks(positions, rows, files, stop);
  auto size = plan.charge;
  if (size.host > budget.host || size.device > budget.device)
    throw std::length_error("Paimon deletion mask budget exceeded");
  auto check_stop = [&] {
    if (stop.stop_requested()) throw query_interrupted{};
  };
  check_stop();
  if (!size.device) return input;

  auto work     = std::make_unique<pending_reads>();
  work->input   = std::move(input);
  work->files   = std::move(files);
  work->plan    = std::move(plan);
  auto unjoined = detail::prepare_unjoined_failure();
  try {
    work->device     = std::make_unique<rmm::device_buffer>(size.device - rows, stream, mr);
    auto runs        = static_cast<dv::mask_run*>(work->device->data());
    auto const count = work->plan.runs.size();
    RMM_CUDA_TRY(cudaMemcpyAsync(
      runs, work->plan.runs.data(), count * sizeof(*runs), cudaMemcpyHostToDevice, stream.get()));
    auto bits   = reinterpret_cast<uint8_t*>(runs + count);
    auto target = bits;
    for (auto window : work->plan.windows) {
      check_stop();
      RMM_CUDA_TRY(cudaMemcpyAsync(
        target, window.data(), window.size(), cudaMemcpyHostToDevice, stream.get()));
      target += window.size();
    }
    detail::check_read_checkpoint(detail::read_checkpoint::COPY);

    work->keep = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::BOOL8}, rows, cudf::mask_state::UNALLOCATED, stream, mr);
    auto keep = work->keep->mutable_view().data<bool>();
    check_stop();
    mark_visible<<<detail::lineage_grid_size(rows), 256, 0, stream.get()>>>(
      keep, rows, runs, count, bits);
    RMM_CUDA_TRY(cudaPeekAtLastError());
    check_stop();
    work->output = sirius::apply_retention_mask(work->input.view(), work->keep->view(), stream, mr);
    work->input.record_reader_event(stream);
    detail::check_read_checkpoint(detail::read_checkpoint::PAYLOAD_GATHER);
  } catch (...) {
    detail::retire_reads(work, stream, unjoined);
    throw;
  }
  detail::no_retirement_faults faults;
  detail::retire_reads(work, stream, unjoined, faults, false);
  check_stop();
  return owning_table_view{std::move(work->output)};
}
}  // namespace sirius::op::scan::paimon_parquet
