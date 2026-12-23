/* Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/deletion_visibility.hpp"
#include "sirius/exception.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>

#include <catch.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>

namespace {
using namespace sirius::op::scan;
using namespace sirius::op::scan::paimon_parquet;
using bitmap = std::vector<uint8_t>;

row_lineage original(std::vector<file_deletions> const& files,
                     std::vector<lineage_domain::file_run> runs)
{
  auto domain = std::make_shared<lineage_domain>();
  for (auto const& file : files)
    domain->files.push_back(file.source);
  domain->file_runs = std::move(runs);
  return {row_position_state::identity, std::move(domain)};
}

TEST_CASE("Paimon deletion vectors require a decision for each original file",
          "[scan][paimon_dv][paimon_dv_host]")
{
  // Even equal-sized files with the same bucket and basename are distinct.
  std::vector<file_deletions> files{{{"p=10/bucket-0/data.parquet", 9}, bitmap{0, 1}},
                                    {{"p=20/bucket-0/data.parquet", 9}, no_deletions{}}};
  auto positions = original(files, {{0, 6, 3}, {1, 0, 2}});
  auto measure   = [&] { return measure_deletion_masks(positions, 5, files); };
  auto charge    = measure();
  CHECK(charge.host == 2);
  CHECK(charge.device == 5 + 2 + 2 * 16);
  files[1].mask = bitmap{1, 0};
  charge        = measure();
  CHECK(charge.host == 4);
  CHECK(charge.device == 5 + 3 + 2 * 16);

  SECTION("file identity and row count")
  {
    std::swap(files[0], files[1]);
    CHECK_THROWS_AS(measure(), std::invalid_argument);
    std::swap(files[0], files[1]);
    files[1].source.rows = 10;
    CHECK_THROWS_AS(measure(), std::invalid_argument);
    // An explicit no-deletions decision is still bound to its own file.
    files[1] = {{"other", 9}, no_deletions{}};
    CHECK_THROWS_AS(measure(), std::invalid_argument);
  }
  SECTION("extra or missing decision with unchanged input")
  {
    files.push_back({{"c", 9}, no_deletions{}});
    CHECK_THROWS_AS(measure(), std::invalid_argument);
    files.resize(1);
    CHECK_THROWS_AS(measure(), std::invalid_argument);
  }
  SECTION("missing, short, long and out-of-range masks")
  {
    for (auto const& bits : {bitmap{}, bitmap{1}, bitmap{0, 1, 0}, bitmap{0, 2}}) {
      files[1].mask = bits;
      CHECK_THROWS_AS(measure(), std::invalid_argument);
    }
  }
  SECTION("invalid physical runs")
  {
    for (int64_t start : {5, 6, 8}) {
      positions = original(files, {{0, 6, 2}, {0, start, 2}, {1, 0, 1}});
      CHECK_THROWS_AS(measure(), std::invalid_argument);
    }
    positions = original(files, {{0, 6, 3}, {1, 0, 0}, {1, 0, 2}});
    CHECK(measure().device == charge.device);
    positions = original(files, {{0, 6, 3}, {1, std::numeric_limits<int64_t>::max(), 2}});
    CHECK_THROWS_AS(measure(), std::invalid_argument);
    positions = original(files, {{0, 0, 2}, {1, 2, 2}});
    CHECK_THROWS_AS(measure(), std::invalid_argument);
    positions = row_lineage{row_position_state::runs, positions.domain(), {{0, 2}}};
    CHECK_THROWS_AS(measure_deletion_masks(positions, 2, files), std::invalid_argument);
  }
  SECTION("an empty batch still needs a nonempty file domain")
  {
    CHECK_THROWS_AS(measure_deletion_masks(original({}, {}), 0, {}), std::invalid_argument);
    files = {{{"empty", 0}, no_deletions{}}};
    CHECK_THROWS_AS(measure_deletion_masks(original(files, {}), 0, files), std::invalid_argument);
  }
  SECTION("all row groups pruned")
  {
    positions  = original(files, {});
    auto empty = measure_deletion_masks(positions, 0, files);
    CHECK(empty.host == 4);
    CHECK(empty.device == 0);
    files.back().mask = bitmap{0, 2};
    CHECK_THROWS_AS(measure_deletion_masks(positions, 0, files), std::invalid_argument);
  }
  SECTION("cancellation and reuse")
  {
    std::stop_source stop;
    stop.request_stop();
    CHECK_THROWS_AS(measure_deletion_masks(positions, 5, files, stop.get_token()),
                    sirius::query_interrupted);
    files[0].mask = bitmap{0, 0};
    files[1].mask = no_deletions{};
    CHECK(measure().device == 0);
    CHECK(measure().host == 2);
    files[0].mask = no_deletions{};
    CHECK(measure().host == 0);
    CHECK(measure().device == 0);
  }
}

TEST_CASE("Paimon charges only selected deletion bytes across disjoint batches",
          "[scan][paimon_dv][paimon_dv_host]")
{
  std::vector<file_deletions> files{{{"large", 100000000}, bitmap(12500000, 0x55)}};
  std::size_t total = 0;
  for (int64_t first = 0; first < 100000000; first += 1000000) {
    auto positions = original(files, {{0, first, 1000000}});
    auto charge    = measure_deletion_masks(positions, 1000000, files);
    total += charge.device;
  }
  CHECK(total == 100 * (1000000 + 125000 + 16));

  auto& sparse = std::get<bitmap>(files.front().mask);
  std::fill(sparse.begin(), sparse.end(), 0);
  auto ends      = original(files, {{0, 0, 1000}, {0, 99999000, 1000}});
  sparse.front() = 1;
  auto one       = measure_deletion_masks(ends, 2000, files);
  CHECK(one.host == sparse.size());
  CHECK(one.device == 2000 + 32 + 125);
  sparse.back() = 0x80;
  CHECK(measure_deletion_masks(ends, 2000, files).device == 2000 + 32 + 250);

  // Pruned bits in the first and last byte must not force an upload.
  files          = {{{"a", 32}, bitmap{0x07, 0xc0, 0xff, 0x80}}};
  auto positions = original(files, {{0, 3, 11}, {0, 25, 6}});
  auto charge    = measure_deletion_masks(positions, 17, files);
  CHECK(charge.host == 4);
  CHECK(charge.device == 0);
  // Both boundary bytes have bits outside [3, 21). Only row 10 is deleted.
  files     = {{{"a", 24}, bitmap{0x07, 0x04, 0xe0}}};
  positions = original(files, {{0, 3, 18}});
  charge    = measure_deletion_masks(positions, 18, files);
  CHECK(charge.host == 3);
  CHECK(charge.device == 3 + 16 + 18);
  std::get<bitmap>(files[0].mask)[1] = 0;
  CHECK(measure_deletion_masks(positions, 18, files).device == 0);
  // Overlap is invalid even if the decoder presents a later range first.
  positions = original(files, {{0, 13, 3}, {0, 16, 0}, {0, 3, 11}});
  CHECK_THROWS_AS(measure_deletion_masks(positions, 14, files), std::invalid_argument);
}

using values = std::vector<int64_t>;
struct device_group {
  rmm::cuda_stream stream;
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref();

  std::unique_ptr<cudf::column> upload_column(values const& ids)
  {
    auto column = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT64}, ids.size(), cudf::mask_state::UNALLOCATED, stream, mr);
    if (!ids.empty())
      RMM_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().data<int64_t>(),
                                   ids.data(),
                                   ids.size() * sizeof(int64_t),
                                   cudaMemcpyHostToDevice,
                                   stream.value()));
    stream.synchronize();
    return column;
  }

  owning_table_view upload(values const& ids)
  {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(upload_column(ids));
    return owning_table_view{std::make_unique<cudf::table>(std::move(columns))};
  }

  values download(owning_table_view const& result, int index = 0)
  {
    values ids(result.num_rows());
    if (!ids.empty())
      RMM_CUDA_TRY(cudaMemcpy(ids.data(),
                              result.column(index).data<int64_t>(),
                              ids.size() * sizeof(int64_t),
                              cudaMemcpyDeviceToHost));
    return ids;
  }
};

TEST_CASE("Paimon keeps decoder order across batches and shared deletion bytes",
          "[scan][paimon_dv][paimon_dv_device]")
{
  device_group gpu;
  // Only positions 1, 6, 21 and 24 are deleted.
  std::vector<file_deletions> files{{{"a", 40}, bitmap{0x42, 0, 0x20, 1, 0}}};
  auto run = [&](row_lineage const& positions, values const& ids, std::size_t device) {
    auto charge = measure_deletion_masks(positions, ids.size(), files);
    CHECK(charge.host == 5);
    CHECK(charge.device == device);
    return gpu.download(
      apply_deletion_vectors(gpu.upload(ids), positions, files, charge, gpu.stream, gpu.mr));
  };
  auto first = original(files, {{0, 0, 9}});
  CHECK(run(first, {0, 1, 2, 3, 4, 5, 6, 7, 8}, 9 + 2 + 16) == values{0, 2, 3, 4, 5, 7, 8});
  auto second = original(files, {{0, 19, 8}});
  CHECK(run(second, {19, 20, 21, 22, 23, 24, 25, 26}, 8 + 2 + 16) ==
        values{19, 20, 22, 23, 25, 26});
  auto split = original(files, {{0, 5, 3}, {0, 9, 0}, {0, 24, 2}, {0, 0, 3}});
  CHECK(run(split, {5, 6, 7, 24, 25, 0, 1, 2}, 8 + 2 + 3 * 16) == values{5, 7, 25, 0, 2});
  // Clear row 24 so that only the interior byte hits in [15, 25).
  std::get<bitmap>(files[0].mask)[3] = 0;
  auto middle                        = original(files, {{0, 15, 10}});
  CHECK(run(middle, {15, 16, 17, 18, 19, 20, 21, 22, 23, 24}, 10 + 3 + 16) ==
        values{15, 16, 17, 18, 19, 20, 22, 23, 24});
  auto gap = original(files, {{0, 2, 4}});
  CHECK(run(gap, {2, 3, 4, 5}, 0) == values{2, 3, 4, 5});
}

TEST_CASE("Paimon deletion vectors preserve the schema of empty and fully deleted batches",
          "[scan][paimon_dv][paimon_dv_device]")
{
  device_group gpu;
  for (int64_t rows : {0, 1, 256, 257}) {
    CAPTURE(rows);
    // The first seven rows were pruned. Only the decoded rows need a launch.
    int64_t const total = 7 + rows;
    bitmap bits((total + 7) / 8, 0xff);
    if (total % 8) bits.back() = (1u << (total % 8)) - 1;
    std::vector<file_deletions> files{{{"a", total}, std::move(bits)}};
    auto positions = rows ? original(files, {{0, 7, rows}}) : original(files, {});
    auto budget    = measure_deletion_masks(positions, rows, files);
    auto visible   = apply_deletion_vectors(
      gpu.upload(values(rows, 7)), positions, files, budget, gpu.stream, gpu.mr);
    CHECK(visible.num_rows() == 0);
    REQUIRE(visible.n_columns() == 1);
    CHECK(visible.column(0).type().id() == cudf::type_id::INT64);
  }

  for (uint8_t bits : {0, 2, 7}) {
    CAPTURE(bits);
    std::vector<file_deletions> files{{{"decimal", 3}, bitmap{bits}}};
    auto positions = original(files, {{0, 0, 3}});
    auto budget    = measure_deletion_masks(positions, 3, files);
    values raw{-123, 456, 789};
    auto decimal = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL64, -2},
                                                 3,
                                                 rmm::device_buffer{},
                                                 0,
                                                 gpu.stream,
                                                 gpu.mr);
    RMM_CUDA_TRY(cudaMemcpyAsync(decimal->mutable_view().data<int64_t>(),
                                 raw.data(),
                                 raw.size() * sizeof(int64_t),
                                 cudaMemcpyHostToDevice,
                                 gpu.stream.value()));
    gpu.stream.synchronize();
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::move(decimal));
    owning_table_view input{std::make_unique<cudf::table>(std::move(columns))};
    auto visible =
      apply_deletion_vectors(std::move(input), positions, files, budget, gpu.stream, gpu.mr);
    REQUIRE(visible.n_columns() == 1);
    CHECK(visible.column(0).type().id() == cudf::type_id::DECIMAL64);
    CHECK(visible.column(0).type().scale() == -2);
    values expected = bits == 0 ? values{-123, 456, 789} : bits == 2 ? values{-123, 789} : values{};
    CHECK(gpu.download(visible) == expected);
  }
}

TEST_CASE("Paimon deletion vectors keep nullable payloads aligned across thread blocks",
          "[scan][paimon_dv][paimon_dv_device]")
{
  device_group gpu;
  // File positions 5, 260, 261 and 262 survive. The first five rows were pruned.
  bitmap bits(33, 0xff);
  bits.front() = 0xdf;
  bits.back()  = 0x0f;
  std::vector<file_deletions> files{{{"a", 263}, std::move(bits)}};
  auto positions = original(files, {{0, 5, 258}});
  values data(258);
  std::iota(data.begin(), data.end(), int64_t{5});
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(gpu.upload_column(data));
  std::iota(data.begin(), data.end(), int64_t{1000});
  auto payload = gpu.upload_column(data);
  payload->set_null_mask(
    cudf::create_null_mask(258, cudf::mask_state::ALL_VALID, gpu.stream, gpu.mr), 1);
  cudf::set_null_mask(payload->mutable_view().null_mask(), 256, 257, false, gpu.stream);
  gpu.stream.synchronize();
  columns.push_back(std::move(payload));
  owning_table_view input{std::make_unique<cudf::table>(std::move(columns))};
  auto result = apply_deletion_vectors(std::move(input),
                                       positions,
                                       files,
                                       measure_deletion_masks(positions, 258, files),
                                       gpu.stream,
                                       gpu.mr);
  REQUIRE(result.n_columns() == 2);
  REQUIRE(gpu.download(result) == values{5, 260, 261, 262});
  auto out = result.column(1);
  REQUIRE(out.offset() == 0);
  REQUIRE(out.null_count() == 1);
  cudf::bitmask_type valid{};
  RMM_CUDA_TRY(cudaMemcpy(&valid, out.null_mask(), sizeof(valid), cudaMemcpyDeviceToHost));
  CHECK((valid & 0xf) == 0xb);
  auto actual = gpu.download(result, 1);
  CHECK(actual[0] == 1000);
  CHECK(actual[1] == 1255);
  CHECK(actual[3] == 1257);
}

TEST_CASE("Paimon deletion vectors use file positions across skipped groups and mixed files",
          "[scan][paimon_dv][paimon_dv_device]")
{
  device_group gpu;
  // a[7,8,12,17,19] are deleted. a[12] was skipped by the decoder.
  std::vector<file_deletions> files{
    {{"a", 21}, bitmap{0x80, 0x11, 0x0a}}, {{"b", 8}, no_deletions{}}, {{"c", 9}, bitmap{1, 1}}};
  auto positions = original(files, {{0, 6, 3}, {0, 16, 4}, {1, 0, 2}, {2, 0, 2}, {2, 8, 1}});
  values ids{6, 7, 8, 16, 17, 18, 19, 100, 101, 200, 201, 208};
  std::weak_ptr<owning_table_view> source;
  auto run = [&](deletion_mask_bytes budget) {
    auto owner = std::make_shared<owning_table_view>(gpu.upload(ids));
    source     = owner;
    auto view  = owner->view();
    return apply_deletion_vectors(
      owning_table_view{std::move(owner), view}, positions, files, budget, gpu.stream, gpu.mr);
  };
  auto const exact = measure_deletion_masks(positions, ids.size(), files);
  CHECK_THROWS_AS(run({exact.host - 1, exact.device}), std::length_error);
  CHECK_THROWS_AS(run({exact.host, exact.device - 1}), std::length_error);
  for (auto stage : {detail::read_checkpoint::COPY, detail::read_checkpoint::PAYLOAD_GATHER}) {
    detail::read_retirement_test_hooks hooks(stage);
    REQUIRE_THROWS_AS(run(exact), rmm::out_of_memory);
    CHECK(hooks.checkpoint_reached);
    CHECK_FALSE(hooks.retained.has_value());
    CHECK(source.expired());
  }
  // Both exceptional cleanup and normal completion must retain unjoined reads.
  using point = detail::read_checkpoint;
  for (auto stage :
       std::array<std::optional<point>, 3>{point::COPY, point::PAYLOAD_GATHER, std::nullopt}) {
    {
      detail::read_retirement_test_hooks hooks(stage, true);
      REQUIRE_THROWS_AS(run(exact), sirius::unjoined_gpu_work);
      CHECK(hooks.checkpoint_reached == stage.has_value());
      CHECK_FALSE(source.expired());
    }
    // The injected failure retains storage only after a real successful stream wait.
    CHECK(source.expired());
  }
  {
    // Cancel after the gather has been submitted, through the actual reader event.
    struct cancel_on_read {
      owning_table_view owner;
      std::stop_source stop;
      void record_reader_event(::cuda::stream_ref) const { stop.request_stop(); }
    };
    std::stop_source stop;
    auto data = gpu.upload(ids);
    auto view = data.view();
    owning_table_view input{cancel_on_read{std::move(data), stop}, view};
    CHECK_THROWS_AS(
      apply_deletion_vectors(
        std::move(input), positions, files, exact, gpu.stream, gpu.mr, stop.get_token()),
      sirius::query_interrupted);
    CHECK(stop.stop_requested());
  }
  CHECK(gpu.download(run(exact)) == values{6, 16, 18, 100, 101, 201});
  files[0].mask = bitmap{0, 0, 0};
  files[2].mask = no_deletions{};
  detail::read_retirement_test_hooks hooks(detail::read_checkpoint::COPY);
  auto input  = gpu.upload(ids);
  auto before = input.column(0).data<int64_t>();
  auto out = apply_deletion_vectors(std::move(input), positions, files, {3, 0}, gpu.stream, gpu.mr);
  CHECK(out.column(0).data<int64_t>() == before);
  CHECK_FALSE(hooks.checkpoint_reached);
}

TEST_CASE("Paimon deletion vectors isolate equal keys and file ordinals across partitions",
          "[scan][paimon_dv][paimon_dv_device]")
{
  // Deduplicate updates key 7 in both partitions. The old row is at a
  // different offset in each base file. Both updates are unmasked.
  device_group gpu;
  std::vector<file_deletions> files{{{"p=10/bucket-0/base.parquet", 2}, bitmap{1}},
                                    {{"p=10/bucket-0/update.parquet", 1}, no_deletions{}},
                                    {{"p=20/bucket-0/base.parquet", 2}, bitmap{2}},
                                    {{"p=20/bucket-0/update.parquet", 1}, no_deletions{}}};
  auto positions = original(files, {{0, 0, 2}, {1, 0, 1}, {2, 0, 2}, {3, 0, 1}});
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(gpu.upload_column({7, 8, 7, 6, 7, 7}));
  columns.push_back(gpu.upload_column({101, 108, 102, 206, 201, 202}));
  columns.push_back(gpu.upload_column({10, 10, 10, 20, 20, 20}));
  auto charge = measure_deletion_masks(positions, 6, files);
  auto out =
    apply_deletion_vectors(owning_table_view{std::make_unique<cudf::table>(std::move(columns))},
                           positions,
                           files,
                           charge,
                           gpu.stream,
                           gpu.mr);
  CHECK(gpu.download(out, 0) == values{8, 7, 6, 7});
  CHECK(gpu.download(out, 1) == values{108, 102, 206, 202});
  CHECK(gpu.download(out, 2) == values{10, 10, 20, 20});
}

TEST_CASE("Paimon deletion vectors hide the old file across reinsertion and reread",
          "[scan][paimon_dv][paimon_dv_device]")
{
  device_group gpu;
  // Original customer values in physical order. Key 2 returns in a new file
  // at row zero with value 78007. Its obsolete value 78002 must stay hidden.
  values original_rows{78002, 102727, 134707, 93106, 102728, 134708, 93107};
  values updated{102728, 134708, 93107};
  std::vector<file_deletions> const four_files{{{"base", 4}, bitmap{0x0f}},
                                               {{"updates", 3}, no_deletions{}}};
  auto run = [&](row_lineage const& positions, std::vector<file_deletions> const& files) {
    return gpu.download(apply_deletion_vectors(
      gpu.upload(original_rows), positions, files, {1, 57}, gpu.stream, gpu.mr));
  };
  auto four = original(four_files, {{0, 0, 4}, {1, 0, 3}});
  CHECK(run(four, four_files) == updated);
  auto six_files = four_files;
  six_files.push_back({{"reinsert", 1}, no_deletions{}});
  original_rows.push_back(78007);
  auto six = original(six_files, {{0, 0, 4}, {1, 0, 3}, {2, 0, 1}});
  {
    // Only the decisions are stale. The eight decoded rows match the new lineage.
    detail::read_retirement_test_hooks hooks(detail::read_checkpoint::COPY);
    CHECK_THROWS_AS(run(six, four_files), std::invalid_argument);
    CHECK_FALSE(hooks.checkpoint_reached);
  }
  CHECK(run(six, six_files) == values{102728, 134708, 93107, 78007});
  original_rows.pop_back();
  CHECK_THROWS_AS(run(four, six_files), std::invalid_argument);
  CHECK(run(four, four_files) == updated);
}
}  // namespace
