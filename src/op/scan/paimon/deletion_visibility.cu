/* Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/deletion_visibility.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/cudf_utils.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <stdexcept>
#include <system_error>

namespace sirius::op::scan::paimon_parquet {
namespace {
__global__ void mark_visible(bool* keep, uint8_t const* bits, int64_t first, int64_t count)
{
  auto const index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= count) return;
  auto const position = first + index;
  keep[index]         = !bits || (bits[position / 8] & (1u << (position % 8))) == 0;
}

struct pending_reads {
  owning_table_view input;
  std::vector<file_deletions> files;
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
  auto size = measure_deletion_masks(positions, rows, files, stop);
  if (size.host > budget.host || size.device > budget.device)
    throw std::length_error("Paimon deletion mask budget exceeded");
  auto check_stop = [&] {
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  };
  check_stop();
  if (!size.device) return input;

  auto work   = std::make_unique<pending_reads>();
  work->input = std::move(input);
  work->files = std::move(files);
  std::vector<uint8_t const*> masks(work->files.size());
  auto unjoined = detail::prepare_unjoined_failure();
  try {
    work->device = std::make_unique<rmm::device_buffer>(size.host, stream, mr);
    auto target  = static_cast<uint8_t*>(work->device->data());
    for (std::size_t i = 0; i < work->files.size(); ++i) {
      check_stop();
      auto bits = std::get_if<std::vector<uint8_t>>(&work->files[i].mask);
      if (!bits) continue;
      masks[i] = target;
      RMM_CUDA_TRY(
        cudaMemcpyAsync(target, bits->data(), bits->size(), cudaMemcpyHostToDevice, stream.get()));
      target += bits->size();
    }
    detail::check_read_checkpoint(detail::read_checkpoint::COPY);

    work->keep = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::BOOL8}, rows, cudf::mask_state::UNALLOCATED, stream, mr);
    auto keep = work->keep->mutable_view().data<bool>();
    for (auto const& run : positions.domain()->file_runs) {
      check_stop();
      mark_visible<<<(run.count + 255) / 256, 256, 0, stream.get()>>>(
        keep, masks[run.file], run.first, run.count);
      RMM_CUDA_TRY(cudaPeekAtLastError());
      keep += run.count;
    }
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
