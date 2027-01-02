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

#include "compression/compressed_representation.hpp"
#include "compression/simpatico_compressed_representation.hpp"
#include "dynamic_filter_accumulation_test_utils.hpp"
#include "op/dynamic_filter/build_input_certification.hpp"
#include "op/dynamic_filter/complete_build_inventory.hpp"
#include "op/dynamic_filter/dynamic_filter_stats.hpp"
#include "utils/host_allocation_fault.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <barrier>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using geometry  = sirius::op::detail::accumulated_bloom_geometry;
using inventory = sirius::op::complete_build_inventory;
using ledger    = sirius::op::build_arrival_ledger;
using reason    = sirius::op::build_input_decline_reason;
namespace acc   = sirius::test::accumulation;
using sirius::test::scoped_host_allocation_fault;

cudf::column_view empty_column(cudf::data_type type) { return {type, 0, nullptr, nullptr, 0}; }

/// One key array's bytes rounded up to the allocation alignment.
std::size_t aligned(std::size_t raw_bytes)
{
  return rmm::align_up(raw_bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
}

static_assert(!std::is_copy_constructible_v<inventory>);
static_assert(!std::is_copy_assignable_v<inventory>);
static_assert(std::is_nothrow_move_constructible_v<inventory>);
static_assert(std::is_nothrow_move_assignable_v<inventory>);

/// Minimal GPU-tier compressed representation for testing compressed arrival recognition on GPU.
class stub_compressed_gpu_representation final
  : public sirius::simpatico_compressed_representation {
 public:
  stub_compressed_gpu_representation(cucascade::memory::memory_space& space, std::int64_t rows)
    : sirius::simpatico_compressed_representation(space), _rows(rows)
  {
  }

  [[nodiscard]] std::size_t get_size_in_bytes() const override { return 0; }
  [[nodiscard]] std::size_t get_uncompressed_data_size_in_bytes() const override { return 0; }
  [[nodiscard]] std::unique_ptr<cucascade::idata_representation> clone(
    ::cuda::stream_ref) const override
  {
    return std::make_unique<stub_compressed_gpu_representation>(get_memory_space(), _rows);
  }
  [[nodiscard]] std::int64_t num_rows() const noexcept override { return _rows; }

 private:
  std::int64_t _rows{0};
};

/// Builds a GPU batch with explicit nullable/all-null/unknown-null columns without forcing a
/// kernel-based null count recomputation.
acc::batch_ptr make_null_fact_batch(acc::fixture const& fixture,
                                    cudf::size_type rows,
                                    std::optional<cudf::size_type> known_nulls,
                                    bool unknown_null_column)
{
  auto& space = fixture.gpu(0);
  rmm::cuda_set_device_raii guard{rmm::cuda_device_id{0}};
  auto const stream = space.acquire_stream();
  auto const mr     = space.get_default_allocator();

  std::vector<std::unique_ptr<cudf::column>> columns;
  // Column 0: non-nullable INT32 (0 nulls)
  columns.push_back(cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, rows, cudf::mask_state::UNALLOCATED, stream, mr));

  // Column 1: nullable INT64 with exact known null count (0, partial, or all-null)
  auto const mask_bits = cudf::bitmask_allocation_size_bytes(rows);
  if (known_nulls.has_value()) {
    auto state = *known_nulls == rows ? cudf::mask_state::ALL_NULL : cudf::mask_state::ALL_VALID;
    auto mask  = cudf::create_null_mask(rows, state, stream, mr);
    if (*known_nulls > 0 && *known_nulls < rows) {
      std::vector<cudf::bitmask_type> host_mask(mask_bits / sizeof(cudf::bitmask_type),
                                                ~cudf::bitmask_type{0});
      for (cudf::size_type row = 0; row < *known_nulls; ++row) {
        host_mask[static_cast<std::size_t>(row) / 32] &=
          ~(cudf::bitmask_type{1} << (static_cast<std::size_t>(row) % 32));
      }
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        mask.data(), host_mask.data(), mask_bits, cudaMemcpyHostToDevice, stream.get()));
    }
    rmm::device_buffer data(static_cast<std::size_t>(rows) * sizeof(std::int64_t), stream, mr);
    columns.push_back(std::make_unique<cudf::column>(
      cudf::data_type{cudf::type_id::INT64}, rows, std::move(data), std::move(mask), *known_nulls));
  } else {
    columns.push_back(cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT64}, rows, cudf::mask_state::UNALLOCATED, stream, mr));
  }

  // Column 2: INT32 with either unknown null count or known 0 nulls
  if (unknown_null_column) {
    rmm::device_buffer data(static_cast<std::size_t>(rows) * sizeof(std::int32_t), stream, mr);
    auto mask = cudf::create_null_mask(rows, cudf::mask_state::ALL_VALID, stream, mr);
    columns.push_back(std::make_unique<cudf::column>(cudf::data_type{cudf::type_id::INT32},
                                                     rows,
                                                     std::move(data),
                                                     std::move(mask),
                                                     cudf::size_type{-1}));
  } else {
    columns.push_back(cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32}, rows, cudf::mask_state::ALL_VALID, stream, mr));
  }

  auto table = std::make_unique<cudf::table>(std::move(columns));
  stream.sync();
  return sirius::make_data_batch(
    std::move(table), space, stream, sirius::telemetry::batch_telemetry_info{});
}

}  // namespace

TEST_CASE("arrival ledger certifies all permutations of (7, 0, 13) rows identically",
          "[dynamic_filter][multi_partition][inventory]")
{
  acc::fixture fixture;
  auto const first  = fixture.make_batch(0, 0, 7);
  auto const second = fixture.make_batch(0, 100, 0);
  auto const third  = fixture.make_batch(0, 200, 13);

  std::array<acc::batch_ptr, 3> order{first, second, third};
  std::ranges::sort(order, {}, [](acc::batch_ptr const& b) { return b->get_batch_id(); });
  auto const expected_ids = std::array<std::uint64_t, 3>{
    order[0]->get_batch_id(), order[1]->get_batch_id(), order[2]->get_batch_id()};

  std::array<std::size_t, 3> perm{0, 1, 2};
  int permutations_checked = 0;
  do {
    ++permutations_checked;
    ledger arrivals;
    for (auto const idx : perm) {
      arrivals.record(*order[idx]);
    }
    auto certified = arrivals.certify({.repository_batches = 3});
    REQUIRE(certified.is_certified());
    auto const& inv = certified.inventory();
    REQUIRE(inv.total_rows() == 20);
    REQUIRE(inv.batches().size() == 3);
    for (std::size_t i = 0; i < 3; ++i) {
      REQUIRE(inv.batches()[i].batch_id == expected_ids[i]);
      REQUIRE(inv.index_of(expected_ids[i]) == i);
      REQUIRE(inv.find(expected_ids[i]) == &inv.batches()[i]);
    }
    REQUIRE(inv.find(first->get_batch_id())->rows == 7);
    REQUIRE(inv.find(second->get_batch_id())->rows == 0);
    REQUIRE(inv.find(third->get_batch_id())->rows == 13);
    REQUIRE_FALSE(inv.index_of(expected_ids[2] + 1000).has_value());
    REQUIRE(inv.find(expected_ids[2] + 1000) == nullptr);
    REQUIRE(inv.consistent_type_at(0) == cudf::data_type{cudf::type_id::INT32});
    REQUIRE(inv.consistent_type_at(1) == cudf::data_type{cudf::type_id::INT64});
    REQUIRE_FALSE(inv.consistent_type_at(2).has_value());
    REQUIRE(inv.total_null_count_at(0) == 0);
    REQUIRE(inv.total_null_count_at(1) == 0);
    REQUIRE_FALSE(inv.total_null_count_at(2).has_value());
  } while (std::next_permutation(perm.begin(), perm.end()));
  REQUIRE(permutations_checked == 6);
}

TEST_CASE("empty repository and single zero-row batch are distinct certification outcomes",
          "[dynamic_filter][multi_partition][inventory]")
{
  acc::fixture fixture;
  SECTION("empty repository declines with incomplete_inventory")
  {
    ledger arrivals;
    auto const result = arrivals.certify({.repository_batches = 0});
    REQUIRE(result.is_declined());
    REQUIRE(result.decline_reason() == reason::INCOMPLETE_INVENTORY);
  }
  SECTION("single readable zero-row GPU batch certifies with zero total rows")
  {
    auto const empty_batch = fixture.make_batch(0, 0, 0);
    ledger arrivals;
    arrivals.record(*empty_batch);
    auto const result = arrivals.certify({.repository_batches = 1});
    REQUIRE(result.is_certified());
    REQUIRE(result.inventory().batches().size() == 1);
    REQUIRE(result.inventory().total_rows() == 0);
    REQUIRE(result.inventory().consistent_type_at(0) == cudf::data_type{cudf::type_id::INT32});
    REQUIRE(result.inventory().total_null_count_at(0) == 0);
  }
  SECTION("count mismatch in either direction declines with incomplete_inventory")
  {
    auto const first  = fixture.make_batch(0, 0, 4);
    auto const second = fixture.make_batch(0, 10, 6);
    {
      ledger fewer;
      fewer.record(*first);
      auto const result = fewer.certify({.repository_batches = 2});
      REQUIRE(result.is_declined());
      REQUIRE(result.decline_reason() == reason::INCOMPLETE_INVENTORY);
      // A declined ledger ignores later arrivals rather than failing the pushing task.
      REQUIRE_NOTHROW(fewer.record(*second));
      auto const second_try = fewer.certify({.repository_batches = 2});
      REQUIRE(second_try.is_declined());
      REQUIRE(second_try.decline_reason() == reason::INCOMPLETE_INVENTORY);
    }
    {
      ledger more;
      more.record(*first);
      more.record(*second);
      auto const result = more.certify({.repository_batches = 1});
      REQUIRE(result.is_declined());
      REQUIRE(result.decline_reason() == reason::INCOMPLETE_INVENTORY);
    }
  }
}

TEST_CASE("complete_build_inventory::try_create validates fabricated invariants",
          "[dynamic_filter][multi_partition][inventory]")
{
  auto const i32 = cudf::data_type{cudf::type_id::INT32};
  auto const i64 = cudf::data_type{cudf::type_id::INT64};

  SECTION("rejects empty vector") { REQUIRE_FALSE(inventory::try_create({}).has_value()); }
  SECTION("rejects duplicate original batch IDs")
  {
    std::vector<inventory::batch_entry> dupes{
      {.batch_id = 42, .rows = 3, .columns = {{i32, 0}}},
      {.batch_id = 42, .rows = 5, .columns = {{i32, 0}}},
    };
    REQUIRE_FALSE(inventory::try_create(std::move(dupes)).has_value());
  }
  SECTION("rejects row total overflow")
  {
    constexpr auto max_rows = std::numeric_limits<std::size_t>::max();
    std::vector<inventory::batch_entry> overflow{
      {.batch_id = 1, .rows = max_rows, .columns = {{i32, 0}}},
      {.batch_id = 2, .rows = 1, .columns = {{i32, 0}}},
    };
    REQUIRE_FALSE(inventory::try_create(std::move(overflow)).has_value());

    std::vector<inventory::batch_entry> overflow_partial{
      {.batch_id = 1, .rows = max_rows - 5, .columns = {{i32, 0}}},
      {.batch_id = 2, .rows = 10, .columns = {{i32, 0}}},
    };
    REQUIRE_FALSE(inventory::try_create(std::move(overflow_partial)).has_value());
  }
  SECTION("rejects known null counts exceeding batch rows")
  {
    std::vector<inventory::batch_entry> bad_nulls{
      {.batch_id = 1, .rows = 5, .columns = {{i32, 6}}},
    };
    REQUIRE_FALSE(inventory::try_create(std::move(bad_nulls)).has_value());
  }
  SECTION("preserves known, zero, all-null, unknown, and missing column facts independently")
  {
    std::vector<inventory::batch_entry> entries{
      {.batch_id = 20, .rows = 10, .columns = {{i32, 0}, {i64, 10}, {i32, std::nullopt}, {i32, 2}}},
      {.batch_id = 10, .rows = 5, .columns = {{i32, 0}, {i64, 2}, {i32, 0}}},
    };
    auto inv = inventory::try_create(std::move(entries));
    REQUIRE(inv.has_value());
    REQUIRE(inv->total_rows() == 15);
    REQUIRE(inv->index_of(10) == 0);
    REQUIRE(inv->index_of(20) == 1);
    REQUIRE(inv->consistent_type_at(0) == i32);
    REQUIRE(inv->consistent_type_at(1) == i64);
    REQUIRE(inv->consistent_type_at(2) == i32);
    REQUIRE_FALSE(inv->consistent_type_at(3).has_value());

    REQUIRE(inv->total_null_count_at(0) == 0);
    REQUIRE(inv->total_null_count_at(1) == 12);
    // One batch has unknown null count on ordinal 2 -> total is unknown.
    REQUIRE_FALSE(inv->total_null_count_at(2).has_value());
    // Ordinal 3 is missing in batch 10 -> total is unknown.
    REQUIRE_FALSE(inv->total_null_count_at(3).has_value());
  }
}

TEST_CASE("inventory retains trustworthy GPU null facts independently of batch lifetime",
          "[dynamic_filter][multi_partition][inventory]")
{
  acc::fixture fixture;
  auto first  = make_null_fact_batch(fixture, 8, /*known_nulls=*/3, /*unknown_null_column=*/false);
  auto second = make_null_fact_batch(fixture, 5, /*known_nulls=*/5, /*unknown_null_column=*/true);
  auto third  = make_null_fact_batch(fixture, 0, /*known_nulls=*/0, /*unknown_null_column=*/false);

  auto const id1 = first->get_batch_id();
  auto const id2 = second->get_batch_id();
  auto const id3 = third->get_batch_id();

  ledger arrivals;
  arrivals.record(*first);
  // Temporary read lock must end before record() returns.
  REQUIRE(first->try_to_mutable().has_value());

  arrivals.record(*second);
  arrivals.record(*third);

  // Downgrade first to HOST and release second/third BEFORE certify() -- inventory metadata must
  // already be owned independently of the batches.
  auto* host = fixture.manager->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).front();
  auto const stream = fixture.gpu(0).acquire_stream();
  {
    auto writable = first->to_mutable();
    writable.convert_to<cucascade::host_data_representation>(
      sirius::converter_registry::get(), host, stream);
  }
  stream.sync();
  second.reset();
  third.reset();

  auto result = arrivals.certify({.repository_batches = 3});
  REQUIRE(result.is_certified());
  first.reset();

  auto const& inv = result.inventory();
  REQUIRE(inv.total_rows() == 13);
  REQUIRE(inv.total_null_count_at(0) == 0);
  REQUIRE(inv.total_null_count_at(1) == 8);
  REQUIRE_FALSE(inv.total_null_count_at(2).has_value());

  auto const* e1 = inv.find(id1);
  auto const* e2 = inv.find(id2);
  auto const* e3 = inv.find(id3);
  REQUIRE(e1 != nullptr);
  REQUIRE(e2 != nullptr);
  REQUIRE(e3 != nullptr);
  REQUIRE(e1->column_at(0)->null_count == 0);
  REQUIRE(e1->column_at(1)->null_count == 3);
  REQUIRE(e1->column_at(2)->null_count == 0);
  REQUIRE(e2->column_at(1)->null_count == 5);
  REQUIRE_FALSE(e2->column_at(2)->null_count.has_value());
  REQUIRE(e3->column_at(1)->null_count == 0);
  REQUIRE(e3->column_at(3) == nullptr);
}

TEST_CASE("inventory certifies cuDF EMPTY columns with rows as all-null",
          "[dynamic_filter][multi_partition][inventory]")
{
  acc::fixture fixture;
  auto& space       = fixture.gpu(0);
  auto const stream = space.acquire_stream();
  cudf::column_view const empty_col{
    cudf::data_type{cudf::type_id::EMPTY}, 4, nullptr, nullptr, /*null_count=*/4};
  auto const key_col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                                 4,
                                                 cudf::mask_state::UNALLOCATED,
                                                 stream,
                                                 space.get_default_allocator());
  stream.sync();
  auto const batch =
    sirius::make_data_batch_from_view(cudf::table_view{{key_col->view(), empty_col}},
                                      std::make_shared<int>(0),
                                      0,
                                      space,
                                      stream,
                                      sirius::telemetry::batch_telemetry_info{});
  ledger arrivals;
  arrivals.record(*batch);
  auto result = arrivals.certify({.repository_batches = 1});
  REQUIRE(result.is_certified());
  auto const& inv = result.inventory();
  REQUIRE(inv.total_rows() == 4);
  REQUIRE(inv.consistent_type_at(0) == cudf::data_type{cudf::type_id::INT32});
  REQUIRE(inv.consistent_type_at(1) == cudf::data_type{cudf::type_id::EMPTY});
  REQUIRE(inv.total_null_count_at(0) == 0);
  REQUIRE(inv.total_null_count_at(1) == 4);
}

TEST_CASE("arrival ledger declines invalid, contended, host, disk, and compressed arrivals",
          "[dynamic_filter][multi_partition][inventory]")
{
  acc::fixture fixture;
  auto const valid = fixture.make_batch(0, 0, 4);
  ledger arrivals;
  arrivals.record(*valid);

  reason expected_reason = reason::UNREADABLE_ARRIVAL;

  SECTION("a batch already on ordinary HOST storage")
  {
    auto const spilled = fixture.make_batch(0, 10, 4);
    auto* host = fixture.manager->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).front();
    auto const stream = fixture.gpu(0).acquire_stream();
    {
      auto writable = spilled->to_mutable();
      writable.convert_to<cucascade::host_data_representation>(
        sirius::converter_registry::get(), host, stream);
    }
    stream.sync();
    arrivals.record(*spilled);
    expected_reason = reason::UNREADABLE_ARRIVAL;
  }

  SECTION("a batch already on ordinary DISK storage")
  {
    auto const disk_dir = std::filesystem::temp_directory_path() /
                          ("sirius_inv_disk_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(disk_dir);
    absl::Cleanup remove_dir = [&] {
      std::error_code ignored;
      std::filesystem::remove_all(disk_dir, ignored);
    };
    auto disk_manager = sirius::test::operator_utils::initialize_memory_manager(
      1, {.disk_directory = disk_dir.string()});
    auto* gpu  = disk_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
    auto* host = disk_manager->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).front();
    auto* disk = disk_manager->get_memory_spaces_for_tier(cucascade::memory::Tier::DISK).front();
    REQUIRE(gpu != nullptr);
    REQUIRE(host != nullptr);
    REQUIRE(disk != nullptr);
    auto const stream = gpu->acquire_stream();
    auto col          = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                         4,
                                         cudf::mask_state::UNALLOCATED,
                                         stream,
                                         gpu->get_default_allocator());
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.push_back(std::move(col));
    auto spilled = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(cols)),
                                           *gpu,
                                           stream,
                                           sirius::telemetry::batch_telemetry_info{});
    {
      auto writable = spilled->to_mutable();
      writable.convert_to<cucascade::host_data_representation>(
        sirius::converter_registry::get(), host, stream);
      writable.convert_to<cucascade::disk_data_representation>(
        sirius::converter_registry::get(), disk, stream);
    }
    stream.sync();
    REQUIRE(spilled->to_read_only().get_current_tier() == cucascade::memory::Tier::DISK);
    arrivals.record(*spilled);
    expected_reason = reason::UNREADABLE_ARRIVAL;
  }

  SECTION("a batch that is mutably locked at push declines immediately without blocking")
  {
    auto const locked = fixture.make_batch(0, 10, 4);
    acc::require_nonblocking_arrival(*locked, [&] { arrivals.record(*locked); });
    expected_reason = reason::UNREADABLE_ARRIVAL;
  }

  SECTION("a compressed HOST arrival is recognized distinctly")
  {
    // Use enough rows for spill compression to beat the uncompressed footprint.
    auto const compressed = fixture.make_batch(0, 10, 4096);
    auto* host = fixture.manager->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).front();
    auto const stream = fixture.gpu(0).acquire_stream();
    {
      auto writable = compressed->to_mutable();
      writable.convert_to<sirius::compressed_host_representation>(
        sirius::converter_registry::get(), host, stream);
    }
    stream.sync();
    arrivals.record(*compressed);
    expected_reason = reason::COMPRESSED_ARRIVAL;
  }

  SECTION("a compressed GPU-tier arrival is recognized distinctly")
  {
    auto compressed = cucascade::data_batch::make(
      999'001, std::make_unique<stub_compressed_gpu_representation>(fixture.gpu(0), 16));
    arrivals.record(*compressed);
    expected_reason = reason::COMPRESSED_ARRIVAL;
  }

  SECTION("a batch carrying a null count greater than its row count declines as unreadable")
  {
    auto& space       = fixture.gpu(0);
    auto const stream = space.acquire_stream();
    auto const mr     = space.get_default_allocator();
    auto data         = std::make_shared<rmm::device_buffer>(4 * sizeof(std::int32_t), stream, mr);
    auto mask =
      std::make_shared<rmm::device_buffer>(cudf::bitmask_allocation_size_bytes(4), stream, mr);
    stream.sync();
    cudf::column_view const bogus{cudf::data_type{cudf::type_id::INT32},
                                  4,
                                  data->data(),
                                  static_cast<cudf::bitmask_type const*>(mask->data()),
                                  /*null_count=*/5};
    auto owner = std::make_shared<
      std::pair<std::shared_ptr<rmm::device_buffer>, std::shared_ptr<rmm::device_buffer>>>(data,
                                                                                           mask);
    auto const bad_batch =
      sirius::make_data_batch_from_view(cudf::table_view{{bogus}},
                                        std::move(owner),
                                        data->size() + mask->size(),
                                        space,
                                        stream,
                                        sirius::telemetry::batch_telemetry_info{});
    arrivals.record(*bad_batch);
    expected_reason = reason::UNREADABLE_ARRIVAL;
  }

  SECTION("a batch carrying a bogus negative null count declines as unreadable")
  {
    auto& space       = fixture.gpu(0);
    auto const stream = space.acquire_stream();
    auto const mr     = space.get_default_allocator();
    auto data         = std::make_shared<rmm::device_buffer>(4 * sizeof(std::int32_t), stream, mr);
    auto mask =
      std::make_shared<rmm::device_buffer>(cudf::bitmask_allocation_size_bytes(4), stream, mr);
    stream.sync();
    cudf::column_view const bogus{cudf::data_type{cudf::type_id::INT32},
                                  4,
                                  data->data(),
                                  static_cast<cudf::bitmask_type const*>(mask->data()),
                                  /*null_count=*/-2};
    auto owner = std::make_shared<
      std::pair<std::shared_ptr<rmm::device_buffer>, std::shared_ptr<rmm::device_buffer>>>(data,
                                                                                           mask);
    auto const bad_batch =
      sirius::make_data_batch_from_view(cudf::table_view{{bogus}},
                                        std::move(owner),
                                        data->size() + mask->size(),
                                        space,
                                        stream,
                                        sirius::telemetry::batch_telemetry_info{});
    arrivals.record(*bad_batch);
    expected_reason = reason::UNREADABLE_ARRIVAL;
  }

  // A subsequent readable arrival cannot repair the poisoned ledger, and abandon() preserves the
  // original decline reason.
  auto const trailing = fixture.make_batch(0, 200, 4);
  REQUIRE_NOTHROW(arrivals.record(*trailing));
  arrivals.abandon();
  arrivals.abandon();

  auto const result = arrivals.certify({.repository_batches = 3});
  REQUIRE(result.is_declined());
  REQUIRE(result.decline_reason() == expected_reason);
}

TEST_CASE("arrival ledger preserves first failure across mixed failures",
          "[dynamic_filter][multi_partition][inventory]")
{
  acc::fixture fixture;
  ledger arrivals;
  auto compressed = cucascade::data_batch::make(
    999'002, std::make_unique<stub_compressed_gpu_representation>(fixture.gpu(0), 8));
  auto const locked = fixture.make_batch(0, 10, 4);
  auto writer       = locked->to_mutable();

  arrivals.record(*compressed);
  arrivals.record(*locked);
  auto const result = arrivals.certify({.repository_batches = 2});
  REQUIRE(result.is_declined());
  REQUIRE(result.decline_reason() == reason::COMPRESSED_ARRIVAL);
}

TEST_CASE("arrival ledger resolves once under concurrent certify and enforces late-push rules",
          "[dynamic_filter][multi_partition][inventory]")
{
  acc::fixture fixture;
  auto const first  = fixture.make_batch(0, 0, 7);
  auto const second = fixture.make_batch(0, 100, 13);
  ledger arrivals;
  arrivals.record(*first);
  arrivals.record(*second);

  constexpr int num_threads = 8;
  std::barrier start_gate(num_threads);
  std::array<std::future<sirius::op::build_input_certification>, num_threads> workers;
  for (auto& worker : workers) {
    worker = std::async(std::launch::async, [&] {
      start_gate.arrive_and_wait();
      return arrivals.certify({.repository_batches = 2});
    });
  }
  for (auto& worker : workers) {
    worker.wait();
  }
  int certified_count = 0;
  for (auto& worker : workers) {
    auto const result = worker.get();
    if (result.is_certified()) {
      REQUIRE(result.inventory().total_rows() == 20);
      ++certified_count;
    } else {
      REQUIRE(result.is_already_certified());
    }
  }
  REQUIRE(certified_count == 1);

  SECTION("late zero-row GPU batch is ignored, while subsequent nonempty batch throws")
  {
    auto const empty = fixture.make_batch(0, 300, 0);
    REQUIRE_NOTHROW(arrivals.record(*empty));
    auto const late = fixture.make_batch(0, 400, 5);
    REQUIRE_THROWS_AS(arrivals.record(*late), std::logic_error);
  }
  SECTION("late zero-row contended, host, or compressed batch still throws")
  {
    {
      auto const empty_locked = fixture.make_batch(0, 300, 0);
      auto writer             = empty_locked->to_mutable();
      REQUIRE_THROWS_AS(arrivals.record(*empty_locked), std::logic_error);
    }
    {
      auto const empty_host = fixture.make_batch(0, 310, 0);
      auto* host =
        fixture.manager->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).front();
      auto const stream = fixture.gpu(0).acquire_stream();
      {
        auto writable = empty_host->to_mutable();
        writable.convert_to<cucascade::host_data_representation>(
          sirius::converter_registry::get(), host, stream);
      }
      stream.sync();
      REQUIRE_THROWS_AS(arrivals.record(*empty_host), std::logic_error);
    }
    {
      auto compressed_zero = cucascade::data_batch::make(
        999'003, std::make_unique<stub_compressed_gpu_representation>(fixture.gpu(0), 0));
      REQUIRE_THROWS_AS(arrivals.record(*compressed_zero), std::logic_error);
    }
  }
  SECTION("abandoning a certified ledger is repeatable, harmless, and ignores later pushes")
  {
    auto const late = fixture.make_batch(0, 500, 5);
    arrivals.abandon();
    arrivals.abandon();
    REQUIRE_NOTHROW(arrivals.record(*late));
    auto const again = arrivals.certify({.repository_batches = 2});
    REQUIRE(again.is_declined());
    REQUIRE(again.decline_reason() == reason::INCOMPLETE_INVENTORY);
  }
}

TEST_CASE("arrival ledger closes cleanly on host allocation failure and frees without allocating",
          "[.][host_allocation_fault]")
{
  REQUIRE(scoped_host_allocation_fault::available());
  acc::fixture fixture;
  auto const batch = fixture.make_batch(0, 0, 16);

  // First count how many host allocations a single record() performs.
  std::size_t record_allocations = 0;
  {
    ledger probe;
    scoped_host_allocation_fault counting{scoped_host_allocation_fault::every_allocation_scope, 0};
    probe.record(*batch);
    record_allocations = counting.stop();
  }
  REQUIRE(record_allocations > 0);

  // Failing any allocation during record() closes the ledger with unreadable_arrival and no throw.
  for (std::size_t ordinal = 1; ordinal <= record_allocations; ++ordinal) {
    CAPTURE(ordinal);
    ledger arrivals;
    {
      scoped_host_allocation_fault fault{scoped_host_allocation_fault::every_allocation_scope,
                                         ordinal};
      REQUIRE_NOTHROW(arrivals.record(*batch));
      (void)fault.stop();
      REQUIRE(fault.fired());
    }
    // Closing/abandoning and certifying a closed ledger must not allocate.
    {
      scoped_host_allocation_fault no_alloc{scoped_host_allocation_fault::every_allocation_scope,
                                            1};
      arrivals.abandon();
      auto const result = arrivals.certify({.repository_batches = 1});
      auto const count  = no_alloc.stop();
      REQUIRE_FALSE(no_alloc.fired());
      REQUIRE(count == 0);
      REQUIRE(result.is_declined());
      REQUIRE(result.decline_reason() == reason::UNREADABLE_ARRIVAL);
    }
  }

  // Abandoning an open ledger with recorded entries releases its storage without allocating.
  {
    ledger open_ledger;
    open_ledger.record(*batch);
    scoped_host_allocation_fault no_alloc{scoped_host_allocation_fault::every_allocation_scope, 1};
    open_ledger.abandon();
    auto const count = no_alloc.stop();
    REQUIRE_FALSE(no_alloc.fired());
    REQUIRE(count == 0);
  }
}

TEST_CASE("certified inventories need no downstream partition count and transfer on move",
          "[dynamic_filter][multi_partition][inventory]")
{
  acc::fixture fixture;
  auto const batch = fixture.make_batch(0, 0, 9);
  {
    ledger single;
    single.record(*batch);
    REQUIRE(single.certify({.repository_batches = 1}).is_certified());
  }
  ledger arrivals;
  arrivals.record(*batch);
  auto source = arrivals.certify({.repository_batches = 1});
  REQUIRE(source.is_certified());
  inventory moved{std::move(source).take_inventory()};
  REQUIRE(moved.total_rows() == 9);
  REQUIRE(moved.batches().size() == 1);

  inventory moved_again{std::move(moved)};
  REQUIRE(moved_again.total_rows() == 9);
  REQUIRE(moved_again.batches().size() == 1);
  // Moved-from inventory remains safely inspectable without UB.
  REQUIRE(moved.batches().empty());
  REQUIRE_FALSE(moved.consistent_type_at(0).has_value());
  REQUIRE_FALSE(moved.total_null_count_at(0).has_value());
  REQUIRE_FALSE(moved.index_of(batch->get_batch_id()).has_value());
  REQUIRE(moved.find(batch->get_batch_id()) == nullptr);
}

TEST_CASE("inventory records top-level key types without constraining payload children",
          "[dynamic_filter][multi_partition][inventory]")
{
  acc::fixture fixture;
  auto const integer = empty_column(cudf::data_type{cudf::type_id::INT64});
  auto const decimal = empty_column(cudf::data_type{cudf::type_id::DECIMAL64, -2});
  cudf::column_view const nested{
    cudf::data_type{cudf::type_id::STRUCT}, 0, nullptr, nullptr, 0, 0, {integer, decimal}};
  cudf::column_view const changed{
    cudf::data_type{cudf::type_id::STRUCT}, 0, nullptr, nullptr, 0, 0, {decimal}};
  auto const make = [&](std::vector<cudf::column_view> columns) {
    return sirius::make_data_batch_from_view(cudf::table_view{columns},
                                             std::make_shared<int>(0),
                                             0,
                                             fixture.gpu(0),
                                             fixture.task_stream(0),
                                             sirius::telemetry::batch_telemetry_info{});
  };
  auto const first  = make({integer, nested});
  auto const second = make({integer, changed, decimal});
  ledger arrivals;
  arrivals.record(*first);
  arrivals.record(*second);
  auto certified = arrivals.certify({.repository_batches = 2});
  REQUIRE(certified.is_certified());
  REQUIRE(certified.inventory().consistent_type_at(0) == integer.type());
  REQUIRE(certified.inventory().consistent_type_at(1) == nested.type());
  REQUIRE_FALSE(certified.inventory().consistent_type_at(2).has_value());
}

TEST_CASE("a missing or changed key type stays unavailable while siblings remain usable",
          "[dynamic_filter][multi_partition][inventory]")
{
  acc::fixture fixture;
  auto const integer     = empty_column(cudf::data_type{cudf::type_id::INT32});
  auto const big_integer = empty_column(cudf::data_type{cudf::type_id::INT64});
  auto const make        = [&](std::vector<cudf::column_view> columns) {
    return sirius::make_data_batch_from_view(cudf::table_view{columns},
                                             std::make_shared<int>(0),
                                             0,
                                             fixture.gpu(0),
                                             fixture.task_stream(0),
                                             sirius::telemetry::batch_telemetry_info{});
  };
  auto const first  = make({integer, big_integer});
  auto const second = GENERATE(true, false) ? make({integer}) : make({integer, integer});
  auto const third  = make({integer, big_integer});
  ledger arrivals;
  for (auto const& batch : {first, second, third}) {
    arrivals.record(*batch);
  }
  auto certified = arrivals.certify({.repository_batches = 3});
  REQUIRE(certified.is_certified());
  REQUIRE(certified.inventory().consistent_type_at(0) == integer.type());
  REQUIRE_FALSE(certified.inventory().consistent_type_at(1).has_value());
}

TEST_CASE("accumulated Bloom geometry uses global rows and sums aligned key arrays",
          "[dynamic_filter][multi_partition][bloom_budget]")
{
  auto small = geometry::try_create(16, 2, 512);
  REQUIRE(small);
  REQUIRE(small->blocks == 1);
  REQUIRE(small->raw_bytes == 32);
  REQUIRE(aligned(small->raw_bytes) == 256);
  REQUIRE(small->arrays_bytes == 512);
  REQUIRE(small->chunk_bytes == 256);
  REQUIRE(small->chunks_per_key() == 1);
  REQUIRE_FALSE(geometry::try_create(16, 2, 511));

  auto next_block = geometry::try_create(129, 2, 1024);
  REQUIRE(next_block);
  REQUIRE(next_block->blocks == 9);
  REQUIRE(next_block->raw_bytes == 288);
  REQUIRE(aligned(next_block->raw_bytes) == 512);
  REQUIRE(next_block->arrays_bytes == 1024);

  auto const maximum = std::numeric_limits<std::size_t>::max();
  REQUIRE_FALSE(geometry::try_create(16, 0, maximum));
  REQUIRE_FALSE(geometry::try_create(16, 1, 0));
  REQUIRE_FALSE(geometry::try_create(maximum, 1, maximum));
  REQUIRE_FALSE(geometry::try_create(16, maximum, maximum));
  REQUIRE_FALSE(geometry::try_create(16, maximum / 256 + 1, maximum));
}

TEST_CASE("accumulated Bloom transfer chunks are aligned and cover non-aligned arrays",
          "[dynamic_filter][multi_partition][bloom_budget]")
{
  constexpr std::size_t mib = std::size_t{1} << 20;
  SECTION("one chunk when the array is below the minimum chunk")
  {
    auto const shape = geometry::try_create(1'000'001, 1, 256 * mib);
    REQUIRE(shape);
    REQUIRE(shape->raw_bytes == 2'000'032);
    REQUIRE(aligned(shape->raw_bytes) == 2'000'128);
    REQUIRE(shape->chunk_bytes == 2'000'128);
    REQUIRE(shape->chunks_per_key() == 1);
  }
  SECTION("an eighth of the array, rounded up to the alignment, with a partial last chunk")
  {
    auto const shape = geometry::try_create(20'971'536, 1, 256 * mib);
    REQUIRE(shape);
    REQUIRE(shape->raw_bytes == 41'943'072);
    REQUIRE(shape->chunk_bytes == 5'243'136);
    REQUIRE(shape->chunk_bytes % 256 == 0);
    REQUIRE(shape->chunks_per_key() == 8);
    auto const last = shape->raw_bytes - 7 * shape->chunk_bytes;
    REQUIRE(last == 5'241'120);
    REQUIRE(last % 32 == 0);
  }
  SECTION("the chunk is clamped to the maximum")
  {
    auto const shape = geometry::try_create(std::size_t{64} << 20, 1, std::size_t{1} << 40);
    REQUIRE(shape);
    REQUIRE(shape->chunk_bytes == geometry::k_max_transfer_chunk_bytes);
  }
}
