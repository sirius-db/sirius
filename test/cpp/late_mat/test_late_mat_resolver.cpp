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

// [late_mat][resolver] — reading a real pinned entry, end to end. GPU required.
//
// Everything else in this suite hand-builds its layouts and column views, which
// tests the materializer but not the one thing that has to agree with the scan
// manager: that a pinned entry's chunks, read through the resolver, describe
// the same rows the entry actually holds. So this case starts from a
// pinned_entry and a column_origin and goes all the way to values — origin,
// resolve, prepare, materialize.
//
// The pin holds row i at value i, so a materialized value IS its own global
// row id. A resolver that mis-orders the chunks, or reports a batch's rows
// wrongly, produces a column that names the rows it actually read.

#include "operator/operator_test_utils.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda/stream>
#include <cuda_runtime.h>

#include <api/simpatico_codegen.hpp>
#include <catch.hpp>
#include <compression/compressed_representation.hpp>
#include <compression/device_compressed_blob.hpp>
#include <late_mat/materialize.hpp>
#include <scan_manager/late_mat_resolver.hpp>
#include <scan_manager/sirius_scan_manager.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using sirius::late_mat::column_origin;
using sirius::late_mat::materialize;
using sirius::late_mat::pin_entry_handle;
using sirius::late_mat::prepared_selection;
using sirius::late_mat::row_id_list;
using sirius::scan_manager::pinned_entry;
using sirius::scan_manager::resolve_pinned_column;
using sirius::scan_manager::resolve_pinned_layout;

namespace {

/// A plain GPU pin of one column, chunked as asked, whose row i holds i.
struct fake_entry {
  pinned_entry entry;
  std::shared_ptr<pinned_entry const> entry_owner;
  std::shared_ptr<pin_entry_handle> handle;

  fake_entry(std::vector<std::int64_t> const& batch_rows,
             std::string const& name,
             ::cuda::stream_ref stream)
  {
    entry.tier = cucascade::memory::Tier::GPU;
    entry.cache_info.names.push_back(name);

    std::vector<std::shared_ptr<cudf::column>> chunks;
    std::int64_t next = 0;
    for (auto const rows : batch_rows) {
      std::vector<std::int32_t> host(static_cast<std::size_t>(rows));
      std::iota(host.begin(), host.end(), static_cast<std::int32_t>(next));
      next += rows;

      auto col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                           static_cast<cudf::size_type>(rows),
                                           cudf::mask_state::UNALLOCATED,
                                           stream);
      cudaMemcpyAsync(col->mutable_view().data<std::int32_t>(),
                      host.data(),
                      host.size() * sizeof(std::int32_t),
                      cudaMemcpyHostToDevice,
                      stream.get());
      chunks.push_back(std::shared_ptr<cudf::column>(std::move(col)));
      entry.num_rows += static_cast<std::size_t>(rows);
    }
    cudaStreamSynchronize(stream.get());
    entry.data_batches_by_column.emplace(name, std::move(chunks));

    entry_owner = std::shared_ptr<pinned_entry const>(&entry, [](pinned_entry const*) {});
    handle      = std::make_shared<pin_entry_handle>(name, 5);
    handle->set_entry(entry_owner);
  }

  [[nodiscard]] column_origin origin(std::uint32_t pos = 0) const
  {
    column_origin o;
    o.handle     = handle;
    o.column_pos = pos;
    o.generation = handle->generation();
    return o;
  }
};

std::vector<std::int32_t> read_back(cudf::column_view const& col)
{
  std::vector<std::int32_t> host(static_cast<std::size_t>(col.size()));
  if (!host.empty()) {
    cudaMemcpy(host.data(),
               col.data<std::int32_t>(),
               host.size() * sizeof(std::int32_t),
               cudaMemcpyDeviceToHost);
  }
  return host;
}

rmm::device_buffer upload_ids(std::vector<std::uint64_t> const& host, ::cuda::stream_ref stream)
{
  rmm::device_buffer buf(
    host.size() * sizeof(std::uint64_t), stream, rmm::mr::get_current_device_resource_ref());
  cudaMemcpyAsync(buf.data(),
                  host.data(),
                  host.size() * sizeof(std::uint64_t),
                  cudaMemcpyHostToDevice,
                  stream.get());
  cudaStreamSynchronize(stream.get());
  return buf;
}

}  // namespace

TEST_CASE("a pinned entry resolves to the layout it actually holds", "[late_mat][resolver]")
{
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  fake_entry pin({1000, 250, 700}, "l_extendedprice", stream);

  auto const layout = resolve_pinned_layout(pin.origin());
  REQUIRE(layout.has_value());
  REQUIRE(layout->batch_rows == std::vector<std::int64_t>{1000, 250, 700});
  REQUIRE(layout->batch_row_start == std::vector<std::int64_t>{0, 1000, 1250, 1950});
  REQUIRE(layout->total_rows() == static_cast<std::int64_t>(pin.entry.num_rows));
  REQUIRE(layout->pin_generation == 5);
}

TEST_CASE("a column resolves to one source per batch, in pin order", "[late_mat][resolver]")
{
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  fake_entry pin({64, 32}, "l_quantity", stream);

  auto const column = resolve_pinned_column(pin.origin());
  REQUIRE(column.has_value());
  REQUIRE(column->batches.size() == 2);
  REQUIRE(column->batches[0].num_rows == 64);
  REQUIRE(column->batches[1].num_rows == 32);
  REQUIRE_FALSE(column->batches[0].is_compressed());
  REQUIRE(column->dtype.id() == cudf::type_id::INT32);
}

TEST_CASE("a stale origin resolves to nothing at all", "[late_mat][resolver]")
{
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  fake_entry pin({16}, "c_name", stream);
  auto const origin = pin.origin();
  REQUIRE(resolve_pinned_layout(origin).has_value());

  // Unpinned since the origin was captured: both halves must refuse, or the
  // materializer would read an entry that no longer exists.
  pin.handle->invalidate();
  REQUIRE_FALSE(resolve_pinned_layout(origin).has_value());
  REQUIRE_FALSE(resolve_pinned_column(origin).has_value());
}

TEST_CASE("a column position the entry does not have resolves to nothing", "[late_mat][resolver]")
{
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  fake_entry pin({16}, "c_name", stream);
  REQUIRE_FALSE(resolve_pinned_column(pin.origin(7)).has_value());
}

TEST_CASE("a host-tier entry is not served", "[late_mat][resolver]")
{
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  fake_entry pin({16}, "c_name", stream);
  pin.entry.tier = cucascade::memory::Tier::HOST;
  // Not an error — a reason not to defer. A host chunk would have to be staged
  // before any of this applies.
  REQUIRE_FALSE(resolve_pinned_layout(pin.origin()).has_value());
  REQUIRE_FALSE(resolve_pinned_column(pin.origin()).has_value());
}

TEST_CASE("a resolved source records the memory space its chunk lives in", "[late_mat][resolver]")
{
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  auto mgr          = sirius::test::operator_utils::initialize_memory_manager();
  auto* gpu_space   = mgr->get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(gpu_space != nullptr);

  // A consumer on another GPU reaches a chunk through this record, so the
  // materializer can gather it where it lives.
  fake_entry pin({16, 16}, "l_shipdate", stream);
  pin.entry.chunk_memory_spaces = {gpu_space, gpu_space};

  auto column = resolve_pinned_column(pin.origin());
  REQUIRE(column.has_value());
  REQUIRE(column->batches.size() == 2);
  for (auto const& batch : column->batches) {
    REQUIRE(batch.memory_space == gpu_space);
  }
}

TEST_CASE("a compressed chunk with no readable table is not deferred", "[late_mat][resolver]")
{
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  auto mgr          = sirius::test::operator_utils::initialize_memory_manager();
  auto* gpu_space   = mgr->get_memory_space(cucascade::memory::Tier::GPU, 0);

  // A compressed chunk may carry no blob: serving paths that need only its row
  // count or a column projection never read one. Materializing does read it,
  // and this is the first code that does, so nothing before it would have
  // noticed the assumption.
  fake_entry pin({16}, "l_shipdate", stream);
  pin.entry.data_batches_by_column.clear();
  sirius::device_pin_chunk chunk;
  chunk.memory_space = gpu_space;
  chunk.compressed   = std::make_shared<sirius::compressed_device_representation>(
    *gpu_space,
    /*blob=*/nullptr,
    std::vector<std::string>{"l_shipdate"},
    /*compressed_bytes=*/64,
    /*uncompressed_bytes=*/256,
    /*num_rows=*/16);
  pin.entry.device_chunks.push_back(std::move(chunk));

  // The layout half still resolves — a row count needs no blob — which is why
  // the column half has to make the check itself.
  REQUIRE(resolve_pinned_layout(pin.origin()).has_value());
  REQUIRE_FALSE(resolve_pinned_column(pin.origin()).has_value());
}

TEST_CASE("a column whose chunks disagree on their carrier is not deferred", "[late_mat][resolver]")
{
  // narrow_pin_chunk() picks a carrier from each chunk's OWN exact range, so a
  // logical BIGINT can be stored INT32 in one chunk and INT16 in the next. The
  // resolved view carries a single dtype and the gather reads every batch at
  // that width, so a pin whose chunks disagree has no answer to give — refusing
  // is the only alternative to reading the later chunks at the wrong width.
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  fake_entry pin({64, 32}, "l_quantity", stream);
  REQUIRE(resolve_pinned_column(pin.origin()).has_value());

  auto& chunks  = pin.entry.data_batches_by_column.at("l_quantity");
  auto narrower = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT16}, 32, cudf::mask_state::UNALLOCATED, stream);
  cudaStreamSynchronize(stream.get());
  chunks[1] = std::shared_ptr<cudf::column>(std::move(narrower));

  REQUIRE_FALSE(resolve_pinned_column(pin.origin()).has_value());
}

TEST_CASE("an origin materializes the rows a join asked for, end to end", "[late_mat][resolver]")
{
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  auto const mr     = rmm::mr::get_current_device_resource_ref();
  fake_entry pin({3000, 1500, 2000}, "l_extendedprice", stream);

  auto const layout = resolve_pinned_layout(pin.origin());
  auto const column = resolve_pinned_column(pin.origin());
  REQUIRE(layout.has_value());
  REQUIRE(column.has_value());

  // Unordered and repeated, spanning all three chunks — a join's output.
  std::vector<std::uint64_t> const ids{4200, 7, 4200, 3000, 6499, 7, 0, 2999, 4500};
  auto d_ids = upload_ids(ids, stream);

  prepared_selection const prepared(*layout,
                                    row_id_list{static_cast<std::uint64_t const*>(d_ids.data()),
                                                static_cast<std::int64_t>(ids.size()),
                                                false});
  auto const out = materialize(*column, prepared, stream, mr);
  cudaStreamSynchronize(stream.get());

  std::vector<std::int32_t> expect;
  for (auto const id : ids) {
    expect.push_back(static_cast<std::int32_t>(id));
  }
  REQUIRE(read_back(out->view()) == expect);
}

TEST_CASE("a single batch materializes through the raw gather path", "[late_mat][resolver]")
{
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  auto const mr     = rmm::mr::get_current_device_resource_ref();
  fake_entry pin({64}, "l_quantity", stream);

  auto const layout = resolve_pinned_layout(pin.origin());
  auto const column = resolve_pinned_column(pin.origin());
  REQUIRE(layout.has_value());
  REQUIRE(column.has_value());
  REQUIRE(column->batches.size() == 1);

  std::vector<std::uint64_t> const ids{0, 17, 63, 1, 40};
  auto d_ids = upload_ids(ids, stream);
  prepared_selection const prepared(*layout,
                                    row_id_list{static_cast<std::uint64_t const*>(d_ids.data()),
                                                static_cast<std::int64_t>(ids.size()),
                                                false});
  auto const out = materialize(*column, prepared, stream, mr);
  cudaStreamSynchronize(stream.get());
  std::vector<std::int32_t> expect;
  for (auto const id : ids) {
    expect.push_back(static_cast<std::int32_t>(id));
  }
  REQUIRE(read_back(out->view()) == expect);
}

namespace {

/// Like fake_entry, but `null_rows` (global row ids) are set null. A batch index in
/// `unmasked_batches` gets no null mask allocated at all (UNALLOCATED, not ALL_VALID) --
/// the "this batch has no nulls" shape a multi-batch gather must also treat as valid.
struct fake_nullable_entry {
  pinned_entry entry;
  std::shared_ptr<pinned_entry const> entry_owner;
  std::shared_ptr<pin_entry_handle> handle;

  fake_nullable_entry(std::vector<std::int64_t> const& batch_rows,
                      std::vector<std::int64_t> const& null_rows,
                      std::string const& name,
                      ::cuda::stream_ref stream,
                      rmm::device_async_resource_ref mr,
                      std::vector<std::size_t> const& unmasked_batches = {})
  {
    entry.tier = cucascade::memory::Tier::GPU;
    entry.cache_info.names.push_back(name);

    std::vector<std::shared_ptr<cudf::column>> chunks;
    std::int64_t next = 0;
    for (std::size_t batch_idx = 0; batch_idx < batch_rows.size(); ++batch_idx) {
      auto const rows   = batch_rows[batch_idx];
      bool const masked = std::find(unmasked_batches.begin(), unmasked_batches.end(), batch_idx) ==
                          unmasked_batches.end();
      std::vector<std::int32_t> host(static_cast<std::size_t>(rows));
      std::iota(host.begin(), host.end(), static_cast<std::int32_t>(next));

      auto col = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::INT32},
        static_cast<cudf::size_type>(rows),
        masked ? cudf::mask_state::ALL_VALID : cudf::mask_state::UNALLOCATED,
        stream,
        mr);
      cudaMemcpyAsync(col->mutable_view().data<std::int32_t>(),
                      host.data(),
                      host.size() * sizeof(std::int32_t),
                      cudaMemcpyHostToDevice,
                      stream.get());
      if (masked) {
        cudf::size_type null_count = 0;
        for (auto const global_row : null_rows) {
          if (global_row < next || global_row >= next + rows) { continue; }
          auto const local = static_cast<cudf::size_type>(global_row - next);
          cudf::set_null_mask(col->mutable_view().null_mask(), local, local + 1, false, stream);
          ++null_count;
        }
        col->set_null_count(null_count);
      }
      next += rows;

      chunks.push_back(std::shared_ptr<cudf::column>(std::move(col)));
      entry.num_rows += static_cast<std::size_t>(rows);
    }
    cudaStreamSynchronize(stream.get());
    entry.data_batches_by_column.emplace(name, std::move(chunks));

    entry_owner = std::shared_ptr<pinned_entry const>(&entry, [](pinned_entry const*) {});
    handle      = std::make_shared<pin_entry_handle>(name, 5);
    handle->set_entry(entry_owner);
  }

  [[nodiscard]] column_origin origin(std::uint32_t pos = 0) const
  {
    column_origin o;
    o.handle     = handle;
    o.column_pos = pos;
    o.generation = handle->generation();
    return o;
  }
};

/// The output null mask, copied to host so bits can be inspected without dereferencing
/// device memory from host code.
std::vector<cudf::bitmask_type> read_back_mask(cudf::column_view const& col)
{
  std::vector<cudf::bitmask_type> host(static_cast<std::size_t>(
    cudf::bitmask_allocation_size_bytes(col.size()) / sizeof(cudf::bitmask_type)));
  cudaMemcpy(
    host.data(), col.null_mask(), host.size() * sizeof(cudf::bitmask_type), cudaMemcpyDeviceToHost);
  return host;
}

}  // namespace

TEST_CASE("a single uncompressed batch may carry nulls, and the mask survives materialize",
          "[late_mat][resolver]")
{
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  auto const mr     = rmm::mr::get_current_device_resource_ref();
  fake_nullable_entry pin({64}, /*null_rows=*/{0, 17, 63}, "c_mktsegment", stream, mr);

  auto const column = resolve_pinned_column(pin.origin());
  REQUIRE(column.has_value());
  REQUIRE(column->batches.size() == 1);

  auto const layout = resolve_pinned_layout(pin.origin());
  REQUIRE(layout.has_value());

  std::vector<std::uint64_t> const ids{0, 17, 63, 1, 40};
  auto d_ids = upload_ids(ids, stream);
  prepared_selection const prepared(*layout,
                                    row_id_list{static_cast<std::uint64_t const*>(d_ids.data()),
                                                static_cast<std::int64_t>(ids.size()),
                                                false});
  auto const out = materialize(*column, prepared, stream, mr);
  cudaStreamSynchronize(stream.get());

  REQUIRE(out->view().size() == static_cast<cudf::size_type>(ids.size()));
  REQUIRE(out->view().nullable());
  auto const host_mask = read_back_mask(out->view());
  auto const* mask     = host_mask.data();
  // ids 0, 17, 63 were nulled; 1, 40 were not.
  REQUIRE_FALSE(cudf::bit_is_set(mask, 0));
  REQUIRE_FALSE(cudf::bit_is_set(mask, 1));
  REQUIRE_FALSE(cudf::bit_is_set(mask, 2));
  REQUIRE(cudf::bit_is_set(mask, 3));
  REQUIRE(cudf::bit_is_set(mask, 4));
  auto const values = read_back(out->view());
  REQUIRE(values[3] == 1);
  REQUIRE(values[4] == 40);
}

TEST_CASE("a multi-batch column carries nulls through the multi-source gather kernel",
          "[late_mat][resolver]")
{
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  auto const mr     = rmm::mr::get_current_device_resource_ref();
  // Batch 1 (rows 32-47) is left unmasked entirely -- no null mask allocated at all -- to
  // exercise the "this batch has no nulls" convention alongside batches that do have one.
  fake_nullable_entry pin({32, 16, 24},
                          /*null_rows=*/{5, 60},
                          "c_mktsegment",
                          stream,
                          mr,
                          /*unmasked_batches=*/{1});

  auto const column = resolve_pinned_column(pin.origin());
  REQUIRE(column.has_value());
  REQUIRE(column->batches.size() == 3);
  auto const layout = resolve_pinned_layout(pin.origin());
  REQUIRE(layout.has_value());

  // Spans all three batches, with a repeat, and touches both null rows.
  std::vector<std::uint64_t> const ids{5, 40, 60, 5, 20};
  auto d_ids = upload_ids(ids, stream);
  prepared_selection const prepared(*layout,
                                    row_id_list{static_cast<std::uint64_t const*>(d_ids.data()),
                                                static_cast<std::int64_t>(ids.size()),
                                                false});
  auto const out = materialize(*column, prepared, stream, mr);
  cudaStreamSynchronize(stream.get());

  REQUIRE(out->view().nullable());
  auto const host_mask = read_back_mask(out->view());
  auto const* mask     = host_mask.data();
  // ids 5 and 60 were nulled; 40, 5 (again) and 20 were not.
  REQUIRE_FALSE(cudf::bit_is_set(mask, 0));
  REQUIRE(cudf::bit_is_set(mask, 1));
  REQUIRE_FALSE(cudf::bit_is_set(mask, 2));
  REQUIRE_FALSE(cudf::bit_is_set(mask, 3));
  REQUIRE(cudf::bit_is_set(mask, 4));

  auto const values = read_back(out->view());
  REQUIRE(values[1] == 40);
  REQUIRE(values[4] == 20);
}

namespace {

/// A GPU pin whose chunks are Simpatico-compressed and carry nulls, addressed
/// the way the scan manager stores a compressed pin: through device_chunks
/// rather than data_batches_by_column.
struct fake_compressed_entry {
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> manager;
  pinned_entry entry;
  std::shared_ptr<pinned_entry const> entry_owner;
  std::shared_ptr<pin_entry_handle> handle;

  fake_compressed_entry(std::vector<std::int64_t> const& batch_rows,
                        std::vector<std::int64_t> const& null_rows,
                        std::string const& name,
                        ::cuda::stream_ref stream)
  {
    auto const mr   = rmm::mr::get_current_device_resource_ref();
    manager         = sirius::test::operator_utils::initialize_memory_manager();
    auto* gpu_space = manager->get_memory_space(cucascade::memory::Tier::GPU, 0);

    entry.tier = cucascade::memory::Tier::GPU;
    entry.cache_info.names.push_back(name);

    std::int64_t next = 0;
    for (auto const rows : batch_rows) {
      std::vector<std::int32_t> host(static_cast<std::size_t>(rows));
      std::iota(host.begin(), host.end(), static_cast<std::int32_t>(next));

      auto col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                           static_cast<cudf::size_type>(rows),
                                           cudf::mask_state::ALL_VALID,
                                           stream,
                                           mr);
      cudaMemcpyAsync(col->mutable_view().data<std::int32_t>(),
                      host.data(),
                      host.size() * sizeof(std::int32_t),
                      cudaMemcpyHostToDevice,
                      stream.get());
      cudf::size_type null_count = 0;
      for (auto const global_row : null_rows) {
        if (global_row < next || global_row >= next + rows) { continue; }
        auto const local = static_cast<cudf::size_type>(global_row - next);
        cudf::set_null_mask(col->mutable_view().null_mask(), local, local + 1, false, stream);
        ++null_count;
      }
      col->set_null_count(null_count);
      cudaStreamSynchronize(stream.get());
      next += rows;

      auto blob   = std::make_shared<sirius::compressed_device_blob>();
      blob->table = simpatico::compress_with_plan(
        cudf::table_view{{col->view()}}, "input -> bitpack -> packed\n", stream, mr);
      cudaStreamSynchronize(stream.get());

      sirius::device_pin_chunk chunk;
      chunk.memory_space = gpu_space;
      chunk.compressed   = std::make_shared<sirius::compressed_device_representation>(
        *gpu_space,
        blob,
        std::vector<std::string>{name},
        /*compressed_bytes=*/64,
        /*uncompressed_bytes=*/static_cast<std::size_t>(rows) * sizeof(std::int32_t),
        rows);
      entry.device_chunks.push_back(std::move(chunk));
      entry.num_rows += static_cast<std::size_t>(rows);
    }

    handle      = std::make_shared<pin_entry_handle>(name, 5);
    entry_owner = std::shared_ptr<pinned_entry const>(&entry, [](pinned_entry const*) {});
    handle->set_entry(entry_owner);
  }

  [[nodiscard]] column_origin origin(std::uint32_t pos = 0) const
  {
    column_origin o;
    o.handle     = handle;
    o.column_pos = pos;
    o.generation = handle->generation();
    return o;
  }
};

}  // namespace

TEST_CASE("a nullable compressed pin resolves and materializes with its nulls",
          "[late_mat][resolver]")
{
  auto const stream = ::cuda::stream_ref{cudaStream_t{}};
  auto const mr     = rmm::mr::get_current_device_resource_ref();
  // Rows 5 and 60 are null, and 60 falls in the third chunk, so the selection
  // below crosses chunk boundaries with nulls on either side of one.
  fake_compressed_entry pin({32, 16, 24}, /*null_rows=*/{5, 60}, "c_mktsegment", stream);

  auto const column = resolve_pinned_column(pin.origin());
  REQUIRE(column.has_value());
  REQUIRE(column->batches.size() == 3);
  REQUIRE(column->batches[0].is_compressed());

  auto const layout = resolve_pinned_layout(pin.origin());
  REQUIRE(layout.has_value());

  // Out of order and with a repeat, touching both null rows.
  std::vector<std::uint64_t> const ids{5, 40, 60, 5, 20};
  auto d_ids = upload_ids(ids, stream);
  prepared_selection const prepared(*layout,
                                    row_id_list{static_cast<std::uint64_t const*>(d_ids.data()),
                                                static_cast<std::int64_t>(ids.size()),
                                                false});
  auto const out = materialize(*column, prepared, stream, mr);
  cudaStreamSynchronize(stream.get());

  REQUIRE(out->view().nullable());
  auto const host_mask = read_back_mask(out->view());
  auto const* mask     = host_mask.data();
  REQUIRE_FALSE(cudf::bit_is_set(mask, 0));
  REQUIRE(cudf::bit_is_set(mask, 1));
  REQUIRE_FALSE(cudf::bit_is_set(mask, 2));
  REQUIRE_FALSE(cudf::bit_is_set(mask, 3));
  REQUIRE(cudf::bit_is_set(mask, 4));

  // The values are the row ids themselves, so a decode that read other rows
  // shows up here rather than only in the mask.
  auto const values = read_back(out->view());
  REQUIRE(values == std::vector<std::int32_t>{5, 40, 60, 5, 20});
}
