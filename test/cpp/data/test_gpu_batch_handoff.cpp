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

#include "cudf/column_data_buffer.hpp"
#include "data/gpu_batch_handoff.hpp"
#include "sirius/exception.hpp"
#include "utils/allocation_sweep.hpp"
#include "utils/handoff_batch.hpp"

#include <cudf/null_mask.hpp>

#include <rmm/error.hpp>

#include <catch.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace sirius::gpu_handoff;

using sirius::test::handoff_space;

using sirius::test::producer_copy;

std::unique_ptr<cudf::column> offsets(handoff_space& gpu, std::int32_t step)
{
  auto const mr = gpu.space.get_default_allocator();
  auto buf      = sirius::make_column_data_buffer(3 * sizeof(step), gpu.stream, mr);
  std::int32_t const values[]{0, step, 2 * step};
  REQUIRE(cudaMemcpyAsync(
            buf.data(), values, sizeof(values), cudaMemcpyHostToDevice, gpu.stream.value()) ==
          cudaSuccess);
  gpu.stream.synchronize();
  return std::make_unique<cudf::column>(
    cudf::data_type{cudf::type_id::INT32},
    3,
    std::move(buf),
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, gpu.stream, mr),
    0);
}

std::unique_ptr<cudf::column> strings(handoff_space& gpu, std::int32_t width)
{
  auto const mr = gpu.space.get_default_allocator();
  auto chars    = sirius::make_column_data_buffer(2 * width, gpu.stream, mr);
  REQUIRE(cudaMemsetAsync(chars.data(), 'x', 2 * width, gpu.stream.value()) == cudaSuccess);
  return cudf::make_strings_column(
    2,
    offsets(gpu, width),
    sirius::strings_data_buffer(std::move(chars)),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, gpu.stream, mr));
}

TEST_CASE("Handoff bounds include padding in each allocation, not just the visible rows",
          "[gpu_batch_handoff]")
{
  handoff_space source;
  handoff_space target;
  auto const mr = source.space.get_default_allocator();
  int rows      = 32;
  bool mask     = false;
  SECTION("two 264-byte buffers backing 256 visible bytes each") {}
  SECTION("oversized data and validity buffers") { mask = true; }
  SECTION("tails on two partially filled buffers") { rows = 30; }
  std::vector<std::unique_ptr<cudf::column>> cols;
  for (int i = 0; i < (mask ? 1 : 2); ++i) {
    auto data = sirius::make_column_data_buffer(264, source.stream, mr);
    REQUIRE(cudaMemsetAsync(data.data(), 0, 264, source.stream.value()) == cudaSuccess);
    cols.push_back(std::make_unique<cudf::column>(
      cudf::data_type{cudf::type_id::INT64},
      rows,
      std::move(data),
      cudf::create_null_mask(mask ? 2560 : 0,
                             mask ? cudf::mask_state::ALL_VALID : cudf::mask_state::UNALLOCATED,
                             source.stream,
                             mr),
      0));
  }
  auto batch = sirius::make_data_batch(
    std::make_unique<cudf::table>(std::move(cols)), source.space, source.stream, {});
  REQUIRE(source.bytes() == 1024);
  auto owned = prepare_local_handoff(batch);
  CHECK(owned.view().resident_gpu_bytes >= source.bytes());
  if (!mask && rows == 32) {
    CHECK(owned.view().logical_bytes == 528);
    CHECK(owned.view().resident_gpu_bytes == 1024);
  }
  auto copy = producer_copy(batch, target.space, target.stream);
  CHECK(copy.view().resident_gpu_bytes >= target.bytes());
}

TEST_CASE("STRING allocation bounds include nested children and repeated skewed projections",
          "[gpu_batch_handoff]")
{
  handoff_space source;
  handoff_space target;
  std::vector<std::unique_ptr<cudf::column>> cols;
  auto no_mask = [&] {
    return cudf::create_null_mask(
      0, cudf::mask_state::UNALLOCATED, source.stream, source.space.get_default_allocator());
  };
  bool skewed = false;
  bool repeat = true;
  SECTION("four independent offsets and chars allocations")
  {
    for (int i = 0; i < 4; ++i) {
      cols.push_back(strings(source, 2));
    }
  }
  SECTION("a large column projected from a skewed pair")
  {
    skewed = true;
    SECTION("single") { repeat = false; }
    SECTION("duplicate") {}
    cols.push_back(strings(source, 1));
    cols.push_back(strings(source, 2048));
  }
  SECTION("LIST of STRUCT containing STRING")
  {
    std::vector<std::unique_ptr<cudf::column>> children;
    children.push_back(strings(source, 2048));
    auto nested = cudf::make_structs_column(
      2, std::move(children), 0, no_mask(), source.stream, source.space.get_default_allocator());
    cols.push_back(cudf::make_lists_column(2, offsets(source, 1), std::move(nested), 0, no_mask()));
  }
  auto batch = sirius::make_data_batch(
    std::make_unique<cudf::table>(std::move(cols)), source.space, source.stream, {});
  auto const upper = estimate_resident_gpu_bytes(*batch);
  REQUIRE(upper >= source.bytes());
  auto lock       = std::make_shared<cucascade::read_only_data_batch>(batch->to_read_only());
  auto const view = sirius::get_cudf_table_view(*lock);
  if (view.num_columns() == 4) { REQUIRE(upper >= 8 * 256); }
  std::vector<cudf::column_view> selected(repeat ? 2 : 1, view.column(view.num_columns() - 1));
  auto projected = sirius::make_data_batch_from_view(cudf::table_view{selected},
                                                     std::move(lock),
                                                     skewed ? 2061 : 1,
                                                     source.space,
                                                     source.stream,
                                                     {});
  CHECK_THROWS_AS(prepare_local_handoff(projected), sirius::invalid_input_exception);
  auto copy = producer_copy(std::move(projected), target.space, target.stream);
  CHECK(copy.view().resident_gpu_bytes >= target.bytes());
  if (skewed) { CHECK(copy.view().logical_bytes == (repeat ? 8216 : 4108)); }
}

TEST_CASE("GPU handoff keeps owned storage and checks independently supplied charges",
          "[gpu_batch_handoff]")
{
  sirius::test::handoff_space source;
  auto batch    = source.batch();
  auto prepared = prepare_local_handoff(batch);
  CHECK(prepared.view().batch == batch);
  CHECK_THROWS_AS(prepare_local_handoff(nullptr), sirius::invalid_input_exception);
  auto untrusted = validated_local_batch::validate({batch}).take();
  CHECK(untrusted.logical_bytes >= sizeof(std::int32_t));
  CHECK(untrusted.resident_gpu_bytes >= source.bytes());
}

TEST_CASE("A GPU allocation with no writer event cannot be prepared or passed off as ready",
          "[gpu_batch_handoff]")
{
  handoff_space source;
  auto batch = source.without_writer_event();
  {
    auto reader = batch->to_read_only();
    REQUIRE(reader.get_data()->cast<cucascade::gpu_table_representation>().get_writer_event() ==
            nullptr);
  }
  CHECK_THROWS_AS(prepare_local_handoff(batch), sirius::invalid_input_exception);
  prepared_local_batch forged{batch, 16, 256};
  CHECK_THROWS_AS((void)validated_local_batch::validate(std::move(forged)),
                  sirius::invalid_input_exception);
}

TEST_CASE("Handoff orders deallocation after a pending writer on another stream",
          "[gpu_batch_handoff]")
{
  handoff_space gpu;
  SECTION("accepted zero-copy owned batch")
  {
    sirius::test::with_pending_writer(
      gpu, [](auto batch, auto& writer, auto& gate, auto check_release) {
        auto const* original = batch.get();
        auto prepared        = prepare_local_handoff(std::move(batch));
        REQUIRE(prepared.view().batch.get() == original);
        REQUIRE(cudaStreamQuery(writer.value()) == cudaErrorNotReady);
        CHECK_FALSE(prepared.view().batch->try_to_mutable());
        check_release();
        std::move(prepared).take().batch.reset();
      });
  }
  SECTION("rejected owned batch unwind")
  {
    CHECK_THROWS_AS(sirius::test::check_pending_writer_release(
                      gpu,
                      [](auto batch) {
                        source_handoff_guard guard{batch};
                        throw sirius::invalid_input_exception("rejected before publication");
                      }),
                    sirius::invalid_input_exception);
  }
  SECTION("rejected non-owning view on handoff, invalid stream, forged batch, and GPU OOM")
  {
    cucascade::memory::memory_space tiny_space{cucascade::memory::gpu_memory_space_config{
      .device_id = 0, .memory_capacity = 1024, .per_stream_reservation = false}};
    rmm::cuda_stream copy_stream{rmm::cuda_stream::flags::non_blocking};
    int mode = 0;
    SECTION("owned input required") { mode = 1; }
    SECTION("invalid copy context") { mode = 2; }
    SECTION("forged prepared_local_batch") { mode = 3; }
    SECTION("target materialization GPU OOM") { mode = 4; }
    auto reject = [&] {
      sirius::test::check_pending_writer_release(gpu, [&](auto view, std::size_t source_bytes) {
        switch (mode) {
          case 1: (void)prepare_local_handoff(std::move(view)); break;
          case 2:
            (void)producer_copy(
              std::move(view), gpu.space, ::cuda::stream_ref{cudaStream_t{nullptr}});
            break;
          case 3: {
            prepared_local_batch forged{std::move(view), 16, source_bytes};
            (void)validated_local_batch::validate(std::move(forged));
            break;
          }
          case 4: (void)producer_copy(std::move(view), tiny_space, copy_stream); break;
        }
      });
    };
    if (mode == 4) {
      CHECK_THROWS_AS(reject(), rmm::out_of_memory);
    } else {
      CHECK_THROWS_AS(reject(), sirius::invalid_input_exception);
    }
  }
}

TEST_CASE("Owned handoff protects the last column through every host allocation failure",
          "[.][host_allocation_fault][exchange_allocation_fault][handoff_oom]")
{
  using sirius::test::writer_layout;
  handoff_space gpu;
  for (auto layout : {writer_layout::multiple, writer_layout::nested}) {
    CAPTURE(layout);
    sirius::test::sweep_allocations([&](auto inject, std::size_t ordinal) {
      std::exception_ptr error;
      sirius::test::check_pending_writer_release(
        gpu,
        [&](auto batch) { error = inject([&] { (void)prepare_local_handoff(std::move(batch)); }); },
        layout);
      REQUIRE(static_cast<bool>(error) == (ordinal != 0));
      if (error) { CHECK_THROWS_AS(std::rethrow_exception(error), std::bad_alloc); }
    });
  }
}

TEST_CASE("Materializing a duplicate projection charges both outputs and releases its source",
          "[gpu_batch_handoff]")
{
  sirius::test::handoff_space source;
  sirius::test::handoff_space target;
  auto backing     = source.batch(73);
  auto const upper = estimate_resident_gpu_bytes(*backing);
  auto view        = [&] {
    auto lock = std::make_shared<cucascade::read_only_data_batch>(backing->to_read_only());
    CHECK(estimate_resident_gpu_bytes(*lock) == upper);
    auto const column = sirius::get_cudf_table_view(*lock).column(0);
    return sirius::make_data_batch_from_view(cudf::table_view{{column, column}},
                                             std::move(lock),
                                             sizeof(std::int32_t),
                                             source.space,
                                             source.stream,
                                                    {});
  }();
  CHECK_THROWS_AS(prepare_local_handoff(view), sirius::invalid_input_exception);
  CHECK_THROWS_AS(estimate_resident_gpu_bytes(*view), sirius::invalid_input_exception);
  CHECK_THROWS_AS(producer_copy(view, target.space, ::cuda::stream_ref{cudaStream_t{nullptr}}),
                  sirius::invalid_input_exception);
  CHECK(target.bytes() == 0);
  auto copy = producer_copy(std::move(view), target.space, target.stream);
  CHECK(copy.view().logical_bytes == 2 * sizeof(std::int32_t));
  CHECK(backing->get_state() == cucascade::batch_state::idle);
  REQUIRE(target.bytes() > 0);
  CHECK(copy.view().resident_gpu_bytes >= target.bytes());
  backing.reset();
  CHECK(source.bytes() == 0);
  auto reader      = copy.view().batch->to_read_only();
  auto const& repr = reader.get_data()->cast<cucascade::gpu_table_representation>();
  repr.wait_for_writer(source.stream);
  auto const result = repr.get_table_view();
  REQUIRE(result.num_columns() == 2);
  for (auto const& col : result) {
    std::int32_t value{};
    REQUIRE(
      cudaMemcpyAsync(
        &value, col.head<void>(), sizeof(value), cudaMemcpyDeviceToHost, source.stream.value()) ==
      cudaSuccess);
    source.stream.synchronize();
    CHECK(value == 73);
  }
  reader.record_reader_event(source.stream);
}

}  // namespace
