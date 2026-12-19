// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "io/bulk_read.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/append_packed_source.hpp"
#include "op/scan/sirius_gpu_scan_operator_data.hpp"
#include "scan_manager/preparation_fixture.hpp"

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "pipeline/gpu_pipeline_task.hpp"
#include "pipeline/oom_reschedule_exception.hpp"
#include "pipeline/repository_wiring.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "sirius/exception.hpp"
#include "utils/telemetry_utils.hpp"

#include <thrust/system/system_error.h>
#endif

#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <catch.hpp>
#include <core_functions_extension.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <duckdb.hpp>
#include <parquet_extension.hpp>
#include <utils/local_ioctx.hpp>

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <semaphore>
#include <stop_token>

namespace {
using namespace sirius::op::scan::paimon_parquet;
namespace fs = std::filesystem;
struct fixture {
  duckdb::DuckDB db{nullptr};
  duckdb::Connection con{db};
  std::string dir;
  std::shared_ptr<append_split> split =
    std::make_shared<append_split>(append_split{17,
                                                4,
                                                8,
                                                {{11, "v", 15, 2, true}, {41, "k", 0, 0, true}},
                                                {},
                                                append_split::eligibility::independent_append});
  group_limits limits{2, 1 << 20, 4 << 20, 128 << 20, 1 << 20, 64 << 20};
  std::weak_ptr<void const> lease;
  std::stop_source cancel;
  int opened{};
  int stop_on{};
  bool pressure{};
  auto open(std::size_t first                         = 0,
            std::shared_ptr<cucascade::io::ioctx> ctx = sirius::test::make_test_local_ioctx())
  {
    return testing::prepare(
      split,
      first,
      42,
      limits,
      [&](group_size const& g) -> std::shared_ptr<void const> {
        if (pressure || !lease.expired()) return {};
        auto token = std::make_shared<group_size>(g);
        lease      = token;
        return token;
      },
      [&](std::string_view) {
        if (++opened == stop_on) cancel.request_stop();
        return ctx;
      },
      sirius::scan_manager::preparation_stop_token{cancel.get_token()});
  }

  fixture()
  {
    db.LoadStaticExtension<duckdb::CoreFunctionsExtension>();
    db.LoadStaticExtension<duckdb::ParquetExtension>();
    dir       = (fs::temp_directory_path() / "sirius-append-XXXXXX").string();
    auto name = ::mkdtemp(dir.data());
    REQUIRE(name != nullptr);
  }
  ~fixture()
  {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  void write(int rows, std::string codec = "ZSTD", std::string key = "i%13")
  {
    auto index     = std::to_string(split->files.size());
    auto path      = (fs::path(dir) / (index + ".parquet")).string();
    auto precision = std::to_string(split->fields.front().precision);
    auto res       = con.Query(
      "COPY (SELECT " + key + " AS k, i AS unused, CASE WHEN i%5!=0 THEN (i%17-7+" + index +
      ")::DECIMAL(" + precision + ",2) END AS v FROM range(" + std::to_string(rows) +
      ") t(i)) TO " + duckdb::Value(path).ToSQLString() + " (FORMAT PARQUET, COMPRESSION " + codec +
      ", ROW_GROUP_SIZE 2048, FIELD_IDS {k:41,unused:5,v:11})");
    if (res->HasError()) { FAIL(res->GetError()); }
    split->files.push_back({path, static_cast<int64_t>(fs::file_size(path)), rows, 4});
  }
};

template <class T>
std::vector<T> download(void const* ptr, std::size_t count)
{
  std::vector<T> values(count);
  REQUIRE(cudaMemcpy(values.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
  return values;
}

void check_output(decoded_group const& batch, append_split const& split, std::size_t first)
{
  auto const& input = batch.source();
  auto view         = batch.view();
  auto v            = download<int64_t>(view.column(0).head(), view.num_rows());
  auto k            = download<int64_t>(view.column(1).head(), view.num_rows());
  REQUIRE(view.column(0).nullable());
  auto mask = download<cudf::bitmask_type>(view.column(0).null_mask(), (view.num_rows() + 31) / 32);
  int64_t pos = 0;
  for (std::size_t j = 0; j < input.charge.files; ++j) {
    auto const& file = split.files.at(first + j);
    REQUIRE(input.positions.domain()->files.at(j).identity == file.path);
    for (int64_t i = 0; i < file.row_count; ++i, ++pos) {
      bool valid = (mask.at(pos / 32) >> (pos % 32)) & 1;
      if (input.positions.resolve(pos) != std::pair{j, i} || k.at(pos) != i % 13 ||
          valid != (i % 5 != 0) ||
          (valid && v.at(pos) != (i % 17 - 7 + static_cast<int64_t>(first + j)) * 100))
        FAIL("Incorrect Paimon value or position at file " << first + j << " row " << i);
    }
  }
  REQUIRE(pos == view.num_rows());
}

TEST_CASE("Paimon append projects the requested order and retains file ordinals through decode",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  f.write(5017);
  f.write(2099);
  rmm::cuda_stream stream;
  for (std::size_t first = 0; first < f.split->files.size();) {
    auto batch = decode(f.open(first), stream, cudf::get_current_device_resource_ref(), {});
    REQUIRE_FALSE(f.lease.expired());
    auto const& input = batch->source();
    REQUIRE(input.charge.files == (first == 0 ? 2 : 1));
    REQUIRE(input.first_file == first);
    REQUIRE(input.split->split_index == 8);
    REQUIRE(input.positions.domain()->file_runs.size() == (first == 0 ? 6 : 2));
    check_output(*batch, *f.split, first);
    first += input.charge.files;
    batch.reset();
    REQUIRE(f.lease.expired());
  }
}

TEST_CASE("Paimon append reads the name-bound fixed decimal fixture only with explicit mapping",
          "[scan][paimon_append]")
{
  fixture f;
  f.split->fields = {{0, "id", 0, 0, false}, {1, "amount", 12, 2, true}};
  auto dir        = fs::path(__FILE__).parent_path().parent_path() /
             "integration/data/paimon_conformance/warehouse/reference.db/append_basic/bucket-0";
  for (auto const& [name, rows] : std::vector<std::pair<std::string, int>>{
         {"data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet", 3},
         {"data-0e37a213-7502-41ca-a735-1ce737074985-0.parquet", 1}}) {
    auto path = fs::absolute(dir / name);
    f.split->files.push_back({path.string(), static_cast<int64_t>(fs::file_size(path)), rows, 4});
  }
  REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  f.split->binding = append_split::mapping::same_schema_names;
  rmm::cuda_stream stream;
  auto ctx = sirius::test::make_test_local_ioctx();
  sirius::io::bulk_read_registration registration;
  bool prepare_bulk = false, decode_bulk = false;
  SECTION("demand read") {}
  SECTION("bulk read") { prepare_bulk = decode_bulk = true; }
  SECTION("bulk enabled after preparation") { decode_bulk = true; }
  SECTION("bulk withdrawn after preparation") { prepare_bulk = true; }
  if (prepare_bulk) registration = sirius::io::bulk_read_registration(*ctx);
  auto group = f.open(0, ctx);
  REQUIRE(prefers_bulk_materialize(group->sources, group->options) == prepare_bulk);
  if (!decode_bulk)
    registration.reset();
  else if (!prepare_bulk)
    registration = sirius::io::bulk_read_registration(*ctx);
  REQUIRE(prefers_bulk_materialize(group->sources, group->options) == decode_bulk);
  auto batch = decode(std::move(group), stream, cudf::get_current_device_resource_ref(), {});
  auto view  = batch->view();
  auto ids   = download<int64_t>(view.column(0).head(), 4);
  REQUIRE(ids == std::vector<int64_t>({1, 1, 2, 3}));
  auto amount = download<int64_t>(view.column(1).head(), 4);
  REQUIRE(amount[0] == 1000);
  REQUIRE(amount[1] == 1000);
  REQUIRE(amount[3] == 500);
  REQUIRE(view.column(1).nullable());
  REQUIRE((download<cudf::bitmask_type>(view.column(1).null_mask(), 1)[0] & 15) == 11);
}

TEST_CASE("Paimon append reads decimal precision endpoints with nullable BIGINT",
          "[scan][paimon_append]")
{
  fixture f;
  SECTION("precision 10") { f.split->fields.front().precision = 10; }
  SECTION("precision 18") { f.split->fields.front().precision = 18; }
  f.write(3, "ZSTD", "NULLIF(i, 1)");
  rmm::cuda_stream stream;
  auto batch = decode(f.open(), stream, cudf::get_current_device_resource_ref(), {});
  auto view  = batch->view();
  REQUIRE(view.num_rows() == 3);
  auto k = view.column(1);
  REQUIRE(k.null_count() == 1);
  REQUIRE((download<cudf::bitmask_type>(k.null_mask(), 1)[0] & 7) == 5);
  REQUIRE(download<int64_t>(k.head(), 3)[2] == 2);
  auto cents = download<int64_t>(view.column(0).head(), 3);
  REQUIRE(cents[1] == -600);
  REQUIRE(cents[2] == -500);
}

TEST_CASE("Paimon append bounds projected workspace across files and row groups",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  f.write(5017);
  f.split->projection_count = 1;
  uint64_t projected        = 0;
  {
    auto group = f.open();
    for (auto const& src : group->sources) {
      REQUIRE(src.metadata->row_groups.size() > 1);
      for (auto const& rg : src.metadata->row_groups) {
        // DuckDB wrote k, unused, v. Only v was requested.
        auto const& v = rg.columns.at(2).meta_data;
        REQUIRE(v.path_in_schema.at(0) == "v");
        projected += v.total_uncompressed_size;
      }
    }
  }
  REQUIRE(f.lease.expired());
  f.limits.workspace_bytes = projected - 1;
  REQUIRE_THROWS_AS(f.open(), std::length_error);
  REQUIRE(f.lease.expired());
  f.limits.workspace_bytes = projected;
  auto exact               = f.open();
  REQUIRE(exact->charge.files == 2);
  REQUIRE(exact->buffer_limit + projected == exact->charge.device_bytes);
}

TEST_CASE("Paimon append measures decode allocations and enforces the output grant",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  f.write(5017);
  rmm::cuda_stream stream;
  using clock       = std::chrono::steady_clock;
  auto const start  = clock::now();
  auto group        = f.open();
  auto const ready  = clock::now();
  auto const grant  = group->buffer_limit;
  auto const budget = group->charge.device_bytes;
  uint64_t chunks   = 0;
  for (auto const& src : group->sources)
    for (auto const& rg : src.metadata->row_groups)
      for (auto const i : {0, 2})
        chunks += rg.columns.at(i).meta_data.total_compressed_size;
  REQUIRE(chunks > 0);
  REQUIRE(chunks <= group->charge.compressed_bytes);
  REQUIRE(grant < budget);
  auto mr = cudf::get_current_device_resource_ref();
  SECTION("insufficient output space cannot borrow workspace")
  {
    namespace detail = sirius::op::scan::detail;
    detail::read_retirement_test_hooks hooks(detail::read_checkpoint::BATCH);
    group->buffer_limit = 1;
    REQUIRE_THROWS_AS(decode(std::move(group), stream, mr, {}), rmm::out_of_memory);
    REQUIRE_FALSE(hooks.checkpoint_reached);
    REQUIRE(f.lease.expired());
  }
  SECTION("retained output cannot borrow compressed space")
  {
    // Leave enough transient room to read but only one byte for the result.
    group->charge.compressed_bytes = grant - 1;
    REQUIRE_THROWS_WITH(decode(std::move(group), stream, mr, {}),
                        Catch::Matchers::ContainsSubstring("Paimon output exceeds group grant"));
    REQUIRE(f.lease.expired());
  }
  SECTION("successful read")
  {
    // Test only. Count both allocations routed through the explicit
    // resource and cuDF scratch on the current device, without double counting.
    cuda::mr::any_resource<cuda::mr::device_accessible> const upstream{mr};
    rmm::mr::statistics_resource_adaptor total{upstream};
    rmm::mr::statistics_resource_adaptor handed{
      cuda::mr::any_resource<cuda::mr::device_accessible>{rmm::device_async_resource_ref{total}}};
    struct restore_device {
      cuda::mr::any_resource<cuda::mr::device_accessible> previous;
      ~restore_device() { cudf::set_current_device_resource(std::move(previous)); }
    } restore{cudf::set_current_device_resource(rmm::device_async_resource_ref{total})};
    auto const begin = clock::now();
    auto batch       = decode(std::move(group), stream, rmm::device_async_resource_ref{handed}, {});
    auto const end   = clock::now();
    auto const peak  = total.get_bytes_counter().peak;
    auto const supplied = handed.get_bytes_counter().peak;
    std::cout << "paimon_append prepare_ns="
              << std::chrono::duration_cast<std::chrono::nanoseconds>(ready - start).count()
              << " read_decode_join_ns="
              << std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count()
              << " projected_compressed_bytes=" << chunks << " explicit_mr_peak=" << supplied
              << " observed_device_peak=" << peak << " device_grant=" << budget << '\n';
    REQUIRE(supplied > 0);
    REQUIRE(static_cast<uint64_t>(supplied) <= grant);
    REQUIRE(peak >= supplied);
    REQUIRE(static_cast<uint64_t>(peak) <= budget);
    check_output(*batch, *f.split, 0);
    batch.reset();
    REQUIRE(handed.get_bytes_counter().value == 0);
    REQUIRE(f.lease.expired());
  }
}

TEST_CASE("Paimon append rejects mismatched footer evidence and returns its grant",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  auto& field = f.split->fields.front();
  auto& file  = f.split->files.front();
  SECTION("missing")
  {
    field.name = "absent";
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("wrong ID")
  {
    field.id = 7;
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("scale")
  {
    field.scale = 1;
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("required")
  {
    field.nullable = false;
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("rows")
  {
    --file.row_count;
    REQUIRE_THROWS_AS(f.open(), std::runtime_error);
  }
  SECTION("size")
  {
    --file.file_size;
    REQUIRE_THROWS_AS(f.open(), std::runtime_error);
  }
  SECTION("codec")
  {
    f.write(2048, "GZIP");
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("timestamp annotation")
  {
    f.write(100, "ZSTD", "TIMESTAMP '2024-01-01'");
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("unsigned annotation")
  {
    f.write(100, "ZSTD", "i::UBIGINT");
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("footer")
  {
    f.limits.footer_bytes_per_file = 1;
    REQUIRE_THROWS_AS(f.open(), std::length_error);
  }
  SECTION("pressure")
  {
    f.pressure = true;
    REQUIRE_THROWS_AS(f.open(), std::system_error);
    REQUIRE(f.opened == 0);
  }
  SECTION("cancel between files")
  {
    f.write(2111);
    f.write(2150);
    f.limits.files = 3;
    f.stop_on      = 2;
    REQUIRE_THROWS_AS(f.open(), std::system_error);
    REQUIRE(f.opened == 2);
  }
  REQUIRE(f.lease.expired());
}

TEST_CASE("Paimon append releases file handles with a shared uring cache",
          "[scan][paimon_append][paimon_cached_files]")
{
  fixture f;
  f.write(64);
  auto const seed = f.split->files.front();
  // More distinct opens than a 1024-FD process can retain, even for one FD per file.
  for (int i = 1; i < 1024; ++i) {
    auto copy = seed;
    copy.path = (fs::path(f.dir) / (std::to_string(i) + ".parquet")).string();
    fs::copy_file(seed.path, copy.path);
    f.split->files.push_back(std::move(copy));
  }

  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(2ULL << 30)
    .set_reservation_fraction_per_gpu(0.75)
    .set_per_numa_region_capacity(256ULL << 20)
    .set_host_pool_features(1ULL << 20, 16, 1)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(1.0);
  cucascade::memory::memory_reservation_manager memory(builder.build());
  auto ctx = sirius::test::make_test_local_ioctx();
  cucascade::io::cache::config config;
  config.mode = cucascade::io::cache::cache_mode::cucs;
  config.apply_mode();
  ctx->initialize_cache(memory, config, nullptr);
  REQUIRE(ctx->uses_fs_cache());

  // A generation can outlive the datasource and keep the underlying file open.
  std::vector<std::weak_ptr<cucascade::io::io_object const>> opened;
  for (std::size_t i = 0; i < f.split->files.size(); i += 2) {
    INFO(i);
    std::shared_ptr<prepared_group> group = f.open(i, ctx);
    REQUIRE(group->sources.size() == 2);
    for (auto const& source : group->sources) {
      opened.push_back(source.datasource->get_io_object().weak_from_this());
      REQUIRE_FALSE(opened.back().expired());
    }
    sirius::op::scan::scan_operator_input input(std::move(group), nullptr, 0, 0);
  }
  // Join reactor completions before checking, but keep the cache alive.
  ctx->shutdown();
  REQUIRE(ctx->uses_fs_cache());
  REQUIRE(f.lease.expired());
  REQUIRE(opened.size() == 1024);
  for (auto const& handle : opened)
    REQUIRE(handle.expired());
}

TEST_CASE("Paimon append waits for the previous output and reopens after a later file fails",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  f.write(2111);
  f.limits.files = 1;
  auto ctx       = sirius::test::make_test_local_ioctx();
  rmm::cuda_stream stream;
  auto read = [&](size_t first) {
    return decode(f.open(first, ctx), stream, cudf::get_current_device_resource_ref(), {});
  };
  auto output = read(0);
  check_output(*output, *f.split, 0);
  try {
    read(1);
    FAIL("Second group bypassed the single live grant");
  } catch (std::system_error const& e) {
    REQUIRE(e.code() == std::errc::resource_unavailable_try_again);
  }
  REQUIRE(f.opened == 1);
  output.reset();
  REQUIRE(f.lease.expired());

  auto const& path = f.split->files[1].path;
  fs::copy_file(path, path + ".original");
  fs::resize_file(path, 12);
  REQUIRE_THROWS_WITH(read(1), "Paimon file size or trailer mismatch");
  REQUIRE(f.lease.expired());

  fs::rename(path + ".original", path);
  for (size_t i = 0; i < f.split->files.size(); ++i) {
    auto reopened = read(i);
    REQUIRE(reopened->source().first_file == i);
    REQUIRE(reopened->source().charge.files == 1);
    check_output(*reopened, *f.split, i);
  }
  REQUIRE(f.lease.expired());
}

// Request cancellation from inside cuDF materialization, after decode's entry checks.
struct cancel_on_allocation {
  rmm::device_async_resource_ref upstream;
  std::stop_source stop;

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment)
  {
    auto* ptr = upstream.allocate(stream, bytes, alignment);
    stop.request_stop();
    return ptr;
  }
  void deallocate(::cuda::stream_ref stream,
                  void* p,
                  std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    upstream.deallocate(stream, p, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment)
  {
    auto* ptr = upstream.allocate_sync(bytes, alignment);
    stop.request_stop();
    return ptr;
  }
  void deallocate_sync(void* p, std::size_t bytes, std::size_t alignment) noexcept
  {
    upstream.deallocate_sync(p, bytes, alignment);
  }
  friend void get_property(cancel_on_allocation const&, ::cuda::mr::device_accessible) noexcept {}
  bool operator==(cancel_on_allocation const& other) const noexcept { return stop == other.stop; }
};

TEST_CASE("Paimon append reads uring files on demand and retires cancelled groups",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  f.write(2111);
  rmm::cuda_stream stream;
  auto group = f.open();
  REQUIRE(group->charge.files == 2);
  REQUIRE(group->fadvise_hints().size() == 2);
  REQUIRE(group->datasources().size() == 2);
  for (size_t i = 0; i < 2; ++i) {
    auto const& source = group->sources.at(i).datasource;
    REQUIRE(source != nullptr);
    REQUIRE(group->datasources()[i] == source);
    REQUIRE(group->fadvise_hints()[i].datasource == source);
    REQUIRE(group->fadvise_hints()[i].ranges.empty());
  }
  std::weak_ptr<cucascade::io::datasource> file = group->sources.front().datasource;
  cancel_on_allocation mr{cudf::get_current_device_resource_ref(), {}};
  auto read = [&] {
    return decode(std::move(group),
                  stream,
                  rmm::device_async_resource_ref{mr},
                  sirius::scan_manager::preparation_stop_token{mr.stop.get_token()});
  };
  SECTION("joined")
  {
    try {
      read();
      FAIL("Cancelled group reached the consumer");
    } catch (std::system_error const& e) {
      REQUIRE(e.code() == std::errc::operation_canceled);
    }
  }
  SECTION("failed join retains the files and grant despite cancellation")
  {
    namespace detail = sirius::op::scan::detail;
    detail::read_retirement_test_hooks hooks(std::nullopt, true);
    REQUIRE_THROWS_AS(read(), sirius::unjoined_gpu_work);
    REQUIRE(hooks.retained.get<decoded_group>() != nullptr);
    REQUIRE_FALSE(file.expired());
    REQUIRE_FALSE(f.lease.expired());
  }
  REQUIRE(mr.stop.stop_requested());
  REQUIRE(file.expired());
  REQUIRE(f.lease.expired());
  auto batch = decode(f.open(), stream, mr.upstream, {});
  REQUIRE(batch->view().num_rows() == 7111);
}

TEST_CASE("Paimon append drains late failure before returning capacity and reopening",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  rmm::cuda_stream stream;
  auto read = [&] { return decode(f.open(), stream, cudf::get_current_device_resource_ref(), {}); };
  {
    namespace detail = sirius::op::scan::detail;
    detail::read_retirement_test_hooks hooks(detail::read_checkpoint::BATCH);
    REQUIRE_THROWS_AS(read(), rmm::out_of_memory);
    REQUIRE(hooks.checkpoint_reached);
    REQUIRE(f.lease.expired());
  }
  {
    namespace detail = sirius::op::scan::detail;
    detail::read_retirement_test_hooks hooks(detail::read_checkpoint::BATCH, true);
    REQUIRE_THROWS_AS(read(), sirius::unjoined_gpu_work);
    REQUIRE(hooks.retained.get<decoded_group>() != nullptr);
    REQUIRE_FALSE(f.lease.expired());
  }
  REQUIRE(f.lease.expired());
  REQUIRE(read()->view().num_rows() == 5000);
}
}  // namespace

TEST_CASE("Paimon append checks all field IDs against the complete same-schema mapping",
          "[scan][paimon_append]")
{
  fixture f;
  auto& s            = *f.split;
  s.binding          = append_split::mapping::same_schema_names;
  s.fields           = {{1, "amount", 0, 0, true}, {0, "id", 0, 0, true}};
  s.projection_count = 1;
  auto write         = [&](std::string const& ids) {
    auto path = (fs::path(f.dir) / "numbered.parquet").string();
    auto res  = f.con.Query(
      "COPY (SELECT * FROM (VALUES (8::BIGINT, 2::BIGINT), (NULL, NULL)) t(id, amount)) TO " +
      duckdb::Value(path).ToSQLString() + " (FORMAT PARQUET, FIELD_IDS " + ids + ")");
    if (res->HasError()) { FAIL(res->GetError()); }
    s.files.push_back({path, static_cast<int64_t>(fs::file_size(path)), 2, s.schema_id});
  };
  SECTION("reverse projection")
  {
    s.projection_count = 2;
    write("{id:0, amount:1}");
    rmm::cuda_stream stream;
    auto batch = decode(f.open(), stream, cudf::get_current_device_resource_ref(), {});
    auto view  = batch->view();
    REQUIRE(view.num_rows() == 2);
    REQUIRE(view.num_columns() == 2);
    REQUIRE(download<int64_t>(view.column(0).head(), 1)[0] == 2);
    REQUIRE(download<int64_t>(view.column(1).head(), 1)[0] == 8);
  }
  SECTION("only amount")
  {
    write("{id:0, amount:1}");
    REQUIRE(f.open()->estimated_working_set_bytes() == 2 * sizeof(int64_t));
  }
  auto reject = [&](char const* reason, std::string const& ids) {
    DYNAMIC_SECTION(reason)
    {
      write(ids);
      REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
      REQUIRE(f.lease.expired());
    }
  };
  reject("wrong unselected ID", "{id:2, amount:1}");
  reject("swapped IDs", "{id:1, amount:0}");
  reject("missing unselected ID", "{amount:1}");
  reject("missing selected ID", "{id:0}");
}

TEST_CASE("Paimon append verifies every unnumbered column before decoding a projection",
          "[scan][paimon_append]")
{
  fixture f;
  auto& s            = *f.split;
  s.snapshot_id      = 1;
  s.schema_id        = 0;
  s.split_index      = 0;
  s.fields           = {{1, "amount", 12, 2, true}, {0, "id", 0, 0, false}};
  s.binding          = append_split::mapping::same_schema_names;
  s.projection_count = 1;
  auto path =
    fs::absolute(fs::path(__FILE__).parent_path().parent_path() /
                 "integration/data/paimon_conformance/warehouse/reference.db/append_basic/bucket-0/"
                 "data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet");
  s.files.push_back({path.string(), static_cast<int64_t>(fs::file_size(path)), 3, s.schema_id});
  SECTION("omitted metadata") { s.fields.pop_back(); }
  SECTION("unselected required column") { s.fields.back().nullable = true; }
  SECTION("selected optional column") { s.fields.front().nullable = false; }
  SECTION("unselected spelling") { s.fields.back().name = "ID"; }
  SECTION("only amount reaches the output")
  {
    rmm::cuda_stream stream;
    auto group = f.open();
    REQUIRE(group->estimated_working_set_bytes() == 3 * sizeof(int64_t));
    REQUIRE(group->charge.device_bytes > group->estimated_working_set_bytes());
    auto result = decode(std::move(group), stream, cudf::get_current_device_resource_ref(), {});
    auto v      = result->view();
    REQUIRE(v.num_columns() == 1);
    REQUIRE(v.num_rows() == 3);
    auto c = v.column(0);
    REQUIRE(c.type() == cudf::data_type(cudf::type_id::DECIMAL64, -2));
    REQUIRE(c.nullable());
    REQUIRE((download<cudf::bitmask_type>(c.null_mask(), 1)[0] & 7) == 3);
    auto cents = download<int64_t>(c.head(), 3);
    REQUIRE(cents[0] == 1000);
    REQUIRE(cents[1] == 1000);
    return;
  }
  REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  REQUIRE(f.lease.expired());
}

namespace {
namespace prep = sirius::test::preparation;
namespace sm   = sirius::scan_manager;
using namespace std::chrono_literals;

// Model only the external query budget. Jobs, publication, file I/O and
// materialization use the actual coordinator, connector and decoder.
struct scheduled_scan {
  std::atomic<int> capacity{1}, live{}, opened{}, denied{};
  std::counting_semaphore<> published{0};
  std::binary_semaphore pressure{0};
  bool relabel = false;
  std::exception_ptr reserve_error;
  std::atomic<int> claims{};
  std::atomic<uint64_t> requested_device{};
  std::atomic<size_t> requested_files{};
  std::optional<sm::stop_reason> first_stop;
  sm::preparation_wakeup wake;
  std::shared_ptr<prep::sink> out = std::make_shared<prep::sink>();
  prep::fixture runner;
  struct grant {
    scheduled_scan& scan;
    explicit grant(scheduled_scan& s) : scan(s) { ++scan.live; }
    ~grant()
    {
      --scan.live;
      scan.wake();
    }
  };

  void start(group_limits limits,
             std::vector<std::shared_ptr<append_split const>> splits,
             std::function<void(int)> on_open = {},
             bool observe_stop                = false,
             keyed_read keyed                 = {},
             bool packed                      = false)
  {
    auto reserve = [this](group_size const& g) -> std::shared_ptr<void const> {
      ++claims;
      requested_device = g.device_bytes;
      requested_files  = g.files;
      if (reserve_error) std::rethrow_exception(reserve_error);
      if (!g.host_bytes || !g.device_bytes) throw std::logic_error("Missing charge");
      if (live >= capacity) {
        if (++denied == 1) pressure.release();
        return {};
      }
      return std::make_shared<grant>(*this);
    };
    auto bind    = [this](auto w) { wake = std::move(w); };
    auto resolve = [this, ctx = sirius::test::make_test_local_ioctx(), on_open](std::string_view) {
      auto i = ++opened;
      if (on_open) on_open(i);
      return ctx;
    };
    auto source =
      packed ? make_packed_append_source(std::move(splits), 42, 17, limits, reserve, bind, resolve)
             : make_append_source(
                 std::move(splits), 42, 17, limits, reserve, bind, resolve, std::move(keyed));
    if (observe_stop) {
      // Observe the first notification before cleanup can upgrade the reason.
      // Frontends may translate cancellation to different exception types.
      source.try_claim = [this, claim = std::move(source.try_claim)] {
        auto result = claim();
        if (auto* job = std::get_if<sm::preparation_job>(&result)) {
          *job = sm::preparation_job{
            [this, work = std::move(*job)](sm::preparation_stop_token stop) mutable {
              std::stop_callback observe(stop.token(), [&] { first_stop = stop.reason(); });
              return work.run(stop);
            }};
        }
        return result;
      };
    }
    runner.coordinator.after_publication_for_testing(
      [this](size_t, auto const&, size_t) { published.release(); });
    runner.register_source({std::move(source.coalescer),
                            std::move(source.try_claim),
                            [this](auto batch) {
                              if (relabel) batch->set_contract_payload(43, {}, {});
                              auto bytes = batch->estimated_bytes();
                              return prep::make_publication(std::move(batch), bytes);
                            },
                            out->connector,
                            std::move(source.close),
                            std::move(source.bind_wakeup),
                            source.execution},
                           out);
    runner.start();
  }

  auto next()
  {
    REQUIRE(published.try_acquire_for(10s));
    auto result = out->connector->get_next_split();
    REQUIRE(result.has_value());
    return std::move(*result);
  }
};
auto const& metadata(sirius::op::operator_data& input)
{
  return dynamic_cast<sirius::op::scan::scan_operator_input&>(input).get_scan_info();
}

TEST_CASE("Paimon append fails before publication on claim errors",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.write(10);
  scheduled_scan run;
  SECTION("late impossible file is rejected before scheduling")
  {
    f.limits.files = 1;
    f.write(20);
    f.split->files.back().file_size = f.limits.compressed_bytes + 1;
    REQUIRE_THROWS_AS(run.start(f.limits, {f.split}), std::length_error);
    REQUIRE(run.claims.load() == 0);
    REQUIRE_FALSE(run.runner.owner.joinable());
  }
  SECTION("limit")
  {
    run.reserve_error = std::make_exception_ptr(std::length_error("query grant limit"));
  }
  SECTION("cancellation")
  {
    run.reserve_error = std::make_exception_ptr(
      std::system_error(std::make_error_code(std::errc::operation_canceled)));
  }
  if (run.reserve_error) {
    int notifications = 0;
    std::stop_callback observe(run.runner.completion.execution_stop_token(),
                               [&] { ++notifications; });
    run.start(f.limits, {f.split});
    run.runner.finish();
    REQUIRE(notifications == 1);
    REQUIRE(run.runner.completion.terminal_error() == run.reserve_error);
    REQUIRE(run.runner.completion.failure().cause ==
            sirius::transparent::late_failure_cause::other);
    REQUIRE(run.claims.load() == 1);
    REQUIRE(run.opened.load() == 0);
    REQUIRE(run.live.load() == 0);
    REQUIRE_FALSE(run.published.try_acquire());
    REQUIRE(run.out->connector->is_closed());
  }
}

TEST_CASE("Paimon append rejects a relabeled publication under either contract",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.write(10);
  scheduled_scan run;
  run.relabel = true;
  run.start(f.limits, {f.split});
  auto input       = run.next();
  auto const& info = metadata(*input);
  REQUIRE(info.contract_id() == 43);
  rmm::cuda_stream stream;
  for (auto contract : {42, 43}) {
    REQUIRE_THROWS_AS(
      decode_scheduled(info, contract, 17, stream, cudf::get_current_device_resource_ref(), {}),
      std::invalid_argument);
  }
  input.reset();
  run.runner.finish();
  REQUIRE(run.live.load() == 0);
}

TEST_CASE("Paimon append resumes bounded groups without skipping files under pressure",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  for (int rows : {4021, 21, 2120, 202, 317})
    f.write(rows);
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  scheduled_scan run;
  auto left  = std::make_shared<append_split>(*f.split);
  auto right = std::make_shared<append_split>(*f.split);
  left->files.resize(3);
  right->files.erase(right->files.begin(), right->files.begin() + 3);
  ++right->split_index;
  run.start(f.limits, {left, right});
  size_t unit = 0;
  for (size_t first : {0, 2, 3}) {
    auto input       = run.next();
    auto const& info = metadata(*input);
    REQUIRE(info.contract_id() == 42);
    REQUIRE_THROWS_AS(decode_scheduled(info, 42, 18, stream, mr, {}), std::invalid_argument);
    REQUIRE_THROWS_AS(decode_scheduled(info, 43, 17, stream, mr, {}), std::invalid_argument);
    auto batch = decode_scheduled(info, 42, 17, stream, mr, {});
    REQUIRE_THROWS_AS(decode_scheduled(info, 42, 17, stream, mr, {}), std::logic_error);
    input.reset();
    if (!first) REQUIRE(run.pressure.try_acquire_for(10s));
    REQUIRE(run.live.load() == 1);
    const size_t count = first == 2 ? 1 : 2;
    REQUIRE(run.opened.load() == static_cast<int>(first + count));
    REQUIRE(batch->source().unit == unit);
    ++unit;
    REQUIRE(batch->source().split == (first == 3 ? right : left));
    REQUIRE(batch->source().first_file == (first == 3 ? 0 : first));
    REQUIRE(batch->source().charge.files == count);
    check_output(*batch, *f.split, first);
  }
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
  REQUIRE(run.out->connector->is_closed());
  REQUIRE(run.live.load() == 0);
}

TEST_CASE("Paimon append retries the unconsumed packed file after a workspace split",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.write(5000);
  f.write(5017);
  uint64_t workspace = 0;
  {
    auto group = f.open();
    for (auto const& src : group->sources) {
      REQUIRE(src.row_group_indices.size() > 1);
      for (auto const& rg : src.metadata->row_groups)
        for (auto const& c : rg.columns)
          if (c.meta_data.path_in_schema.front() != "unused")
            workspace += c.meta_data.total_uncompressed_size;
    }
  }
  f.limits.workspace_bytes = workspace - 1;
  scheduled_scan run;
  run.start(f.limits, {f.split}, {}, false, {}, true);
  rmm::cuda_stream stream;
  for (size_t first = 0; first < 2; ++first) {
    auto input = run.next();
    auto batch = decode_scheduled(
      metadata(*input), 42, 17, stream, cudf::get_current_device_resource_ref(), {}, f.split.get());
    REQUIRE(batch->source().charge.files == 1);
    REQUIRE(batch->source().first_file == first);
    REQUIRE(batch->source().unit == first);
    check_output(*batch, *f.split, first);
    if (!first) REQUIRE(run.pressure.try_acquire_for(10s));
  }
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
  REQUIRE(run.opened.load() == 3);
  REQUIRE(run.live.load() == 0);
}

TEST_CASE("Paimon append prepares the next footer during device materialization",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.limits.files = 1;
  f.write(5000);
  f.write(3111);
  rmm::cuda_stream stream;
  scheduled_scan run;
  using clock = std::chrono::steady_clock;
  clock::time_point allocation, footer, ready;
  std::thread::id worker, consumer;
  run.start(f.limits, {f.split}, [&](int i) {
    if (i == 2) {
      worker = std::this_thread::get_id();
      footer = clock::now();
    }
  });
  auto guard = run.runner.shutdown_guard();
  auto first = run.next();
  REQUIRE(run.pressure.try_acquire_for(10s));
  // The allocator's first notification is inside actual cuDF work. Only
  // then may group two enter prepare. Bound this test barrier independently.
  cancel_on_allocation mr{cudf::get_current_device_resource_ref(), {}};
  std::stop_callback pulse(mr.stop.get_token(), [&] {
    consumer     = std::this_thread::get_id();
    allocation   = clock::now();
    run.capacity = 2;
    run.wake();
    if (run.published.try_acquire_for(10s)) ready = clock::now();
  });
  auto a =
    decode_scheduled(metadata(*first), 42, 17, stream, rmm::device_async_resource_ref{mr}, {});
  auto done = clock::now();
  REQUIRE(ready != clock::time_point{});
  REQUIRE(worker != consumer);
  REQUIRE(allocation < footer);
  REQUIRE(footer < ready);
  REQUIRE(ready <= done);
  std::cout << "paimon_append next_footer_to_publication_ns="
            << std::chrono::duration_cast<std::chrono::nanoseconds>(ready - footer).count()
            << " allocation_to_decode_return_ns="
            << std::chrono::duration_cast<std::chrono::nanoseconds>(done - allocation).count()
            << '\n';
  REQUIRE(run.live.load() == 2);
  auto second = run.out->connector->get_next_split();
  REQUIRE(second.has_value());
  auto b = decode_scheduled(metadata(**second), 42, 17, stream, mr.upstream, {});
  check_output(*a, *f.split, 0);
  check_output(*b, *f.split, 1);
  a.reset();
  b.reset();
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
  REQUIRE(run.live.load() == 0);
}

TEST_CASE("Paimon append retires a stopped job and late device failure before reopening",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.write(4097);
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  {
    scheduled_scan run;
    SECTION("stop while opening the file")
    {
      f.write(279);
      auto held = run.runner.make_hold();
      run.start(f.limits, {f.split}, [held](int) { held->wait(10s); }, true);
      REQUIRE(held->await(10s));
      run.runner.coordinator.request_stop(sm::stop_reason::user_cancel);
      // The worker cannot have supplied its later I/O error while held.
      auto cancellation = run.runner.completion.terminal_error();
      held->release();
      run.runner.finish();
      REQUIRE(run.opened.load() == 1);
      REQUIRE_FALSE(run.published.try_acquire());
      REQUIRE(cancellation != nullptr);
      REQUIRE(run.runner.completion.terminal_error() == cancellation);
      REQUIRE(run.first_stop == sm::stop_reason::user_cancel);
    }
    SECTION("later metadata fails while the first output is borrowed")
    {
      f.write(279);
      f.limits.files = 1;
      auto held      = run.runner.make_hold();
      run.capacity   = 2;
      run.start(f.limits, {f.split}, [held](int i) {
        if (i == 2) {
          held->wait(10s);
          throw std::runtime_error("second Paimon footer");
        }
      });
      auto input = run.next();
      auto batch = decode_scheduled(metadata(*input), 42, 17, stream, mr, {});
      REQUIRE(held->await(10s));
      held->release();
      run.runner.finish();
      REQUIRE(run.runner.completion.has_error());
      REQUIRE(run.runner.completion.failure().detail == "second Paimon footer");
      REQUIRE_FALSE(run.published.try_acquire());
      REQUIRE(run.live.load() == 1);
      check_output(*batch, *f.split, 0);
      f.limits.files = 2;
    }
    SECTION("throw after the device read")
    {
      run.start(f.limits, {f.split});
      auto input       = run.next();
      namespace detail = sirius::op::scan::detail;
      detail::read_retirement_test_hooks hooks(detail::read_checkpoint::BATCH);
      REQUIRE_THROWS_AS(decode_scheduled(metadata(*input), 42, 17, stream, mr, {}),
                        rmm::out_of_memory);
      REQUIRE(hooks.checkpoint_reached);
      run.runner.finish();
    }
    REQUIRE(run.live.load() == 0);
  }
  scheduled_scan retry;
  retry.start(f.limits, {f.split});
  auto input = retry.next();
  auto batch = decode_scheduled(metadata(*input), 42, 17, stream, mr, {});
  check_output(*batch, *f.split, 0);
  retry.runner.finish();
  REQUIRE_FALSE(retry.runner.completion.has_error());
}

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
// Exercise compute_task itself. Before take the executor must get the very
// same input back. After take it must get the original error instead.
struct failing_append_reader final : sirius::op::sirius_physical_operator {
  append_split const* expected;
  bool launch;
  int calls{};
  std::weak_ptr<cucascade::io::datasource> file;
  failing_append_reader(append_split const* expected, bool launch)
    : sirius_physical_operator(sirius::op::SiriusPhysicalOperatorType::FILTER, {}, 0),
      expected(expected),
      launch(launch)
  {
  }
  sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }
  std::string get_name() const override { return "append_fault"; }
  std::unique_ptr<sirius::op::operator_data> execute(sirius::op::operator_data const& input,
                                                     ::cuda::stream_ref stream) override
  {
    auto const& info =
      dynamic_cast<sirius::op::scan::scan_operator_input const&>(input).get_scan_info();
    auto fail_launch = [] {
      throw thrust::system_error(static_cast<int>(cudaErrorLaunchOutOfResources),
                                 thrust::cuda_category(),
                                 "append launch fault");
    };
    if (++calls == 1) {
      if (launch) fail_launch();
      throw rmm::out_of_memory("before append take");
    }
    auto mr    = cudf::get_current_device_resource_ref();
    auto batch = decode_scheduled(info, 42, 17, stream, mr, {}, expected);
    file       = batch->source().sources.front().datasource;
    if (launch) fail_launch();
    auto view = batch->view();
    sirius::op::scan::owning_table_view owned{std::move(batch), view};
    (void)owned.release(stream, mr);
    throw std::logic_error("missed append copy fault");
  }
};

void check_retry(bool launch,
                 group_limits limits,
                 std::shared_ptr<append_split> const& split,
                 std::function<merge_layout(size_t)> const& layout,
                 decltype(keyed_read::read) const& read,
                 auto verify)
{
  namespace pipe   = sirius::pipeline;
  namespace detail = sirius::op::scan::detail;
  rmm::cuda_stream stream;
  failing_append_reader reader(split.get(), launch);
  auto pipeline = std::make_shared<pipe::sirius_pipeline>(pipe::pipeline_build_context{nullptr});
  pipeline->set_pipeline_id(1);
  pipe::sirius_pipeline_build_state build;
  build.set_pipeline_source(*pipeline, reader);
  build.add_pipeline_operator(*pipeline, reader);
  pipe::assign_operator_ids({pipeline});
  auto global = std::make_shared<pipe::gpu_pipeline_task_global_state>(
    pipeline, sirius::test::make_test_telemetry_context());
  auto compute = [&](pipe::gpu_pipeline_task& task) {
    task.telemetry_fsm().queued(
      {.queue = {.target = quent::task_queue::TaskQueueId{quent::nil_uuid()},
                 .data   = {.entries = 1}}});
    task.telemetry_fsm().reserving(
      {.requested_bytes      = 0,
       .input_basis          = 0,
       .peak_estimate        = 0,
       .bytes_to_materialize = 0,
       .manager_thread       = {
               .target = quent::task_manager_loop_thread::TaskManagerLoopThreadId{quent::nil_uuid()},
               .data   = {}}});
    task.telemetry_fsm().preparing(
      {.origin_tier     = {},
       .target_tier     = "GPU",
       .input_bytes     = 0,
       .executor_thread = {.target = quent::executor_thread::ExecutorThreadId{quent::nil_uuid()},
                           .data   = {}},
       .reservation     = {.target = quent::memory_space::MemorySpaceId{quent::nil_uuid()},
                           .data   = {.bytes = 0}}});

    auto output = task.compute_task(stream);
    REQUIRE_FALSE(output);
  };
  scheduled_scan run;
  run.start(limits, {split}, {}, false, {layout, read});
  auto input     = run.next();
  auto* original = input.get();
  std::unique_ptr<pipe::gpu_pipeline_task> retry_task;
  {
    auto local = std::make_unique<pipe::gpu_pipeline_task_local_state>(std::move(input));
    local->set_reservation(nullptr, {.exclude_from_history = true});
    auto* prior = local.get();
    pipe::gpu_pipeline_task first(1, {}, std::move(local), global);
    try {
      compute(first);
      FAIL("missing pre-take retry");
    } catch (pipe::task_reschedule_exception& error) {
      if (launch) {
        auto const& retry = dynamic_cast<pipe::cuda_launch_reschedule_exception const&>(error);
        REQUIRE(retry.get_cuda_error_code() == static_cast<int>(cudaErrorLaunchOutOfResources));
      } else {
        REQUIRE(dynamic_cast<pipe::oom_reschedule_exception*>(&error) != nullptr);
      }
      REQUIRE(error.get_resume_operator_index() == 0);
      input = error.release_intermediate_data();
      REQUIRE(input.get() == original);
      // As in the executor, register the successor before retiring the first task.
      auto next = std::make_unique<pipe::gpu_pipeline_task_local_state>(
        std::move(input), error.get_resume_operator_index());
      next->retry_count      = prior->retry_count + 1;
      next->original_task_id = first.get_task_id();
      next->inherit_retry_reservation_floor(*prior);
      next->set_reservation(nullptr, {.exclude_from_history = true});
      retry_task = first.create_rescheduled_task(2, std::move(next));
    }
  }
  REQUIRE(retry_task);
  REQUIRE_FALSE(reader.finalized.load());
  REQUIRE_FALSE(pipeline->is_pipeline_finished());
  REQUIRE(run.live.load() == 1);
  {
    detail::read_retirement_test_hooks hooks(detail::read_checkpoint::COPY);
    try {
      compute(*retry_task);
      FAIL("missing terminal failure");
    } catch (rmm::out_of_memory const& error) {
      REQUIRE_FALSE(launch);
      REQUIRE(hooks.checkpoint_reached);
      REQUIRE(std::string_view(error.what()).find("injected scan read failure") !=
              std::string_view::npos);
    } catch (thrust::system_error const& error) {
      REQUIRE(launch);
      REQUIRE(error.code().value() == static_cast<int>(cudaErrorLaunchOutOfResources));
      REQUIRE(std::string_view(error.what()).find("append launch fault") != std::string_view::npos);
    }
  }
  retry_task.reset();
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
  REQUIRE(run.out->connector->is_closed());
  REQUIRE(reader.calls == 2);
  REQUIRE(reader.file.expired());
  REQUIRE(run.opened.load() == split->files.size());
  REQUIRE(run.live.load() == 0);
  REQUIRE(run.claims.load() == 1);
  REQUIRE(run.requested_files.load() == split->files.size());
  if (layout || read) REQUIRE(run.requested_device.load() == limits.device_bytes);
  scheduled_scan fresh;
  fresh.start(limits, {split}, {}, false, {layout, read});
  auto reopened = fresh.next();
  auto result   = decode_scheduled(
    metadata(*reopened), 42, 17, stream, cudf::get_current_device_resource_ref(), {}, split.get());
  verify(*result);
  result.reset();
  fresh.runner.finish();
  REQUIRE_FALSE(fresh.runner.completion.has_error());
  REQUIRE(fresh.out->connector->is_closed());
  REQUIRE(fresh.opened.load() == split->files.size());
  REQUIRE(fresh.claims.load() == 1);
  REQUIRE(fresh.live.load() == 0);
}

TEST_CASE("Paimon retries only before the scheduled append take",
          "[scan][paimon_append][paimon_append_retry]")
{
  bool const launch = GENERATE(false, true);
  CAPTURE(launch);
  fixture f;
  f.write(4097);
  check_retry(launch, f.limits, f.split, {}, {}, [&](decoded_group const& result) {
    check_output(result, *f.split, 0);
  });
}

TEST_CASE("Paimon retries only before taking the scheduled MOR input",
          "[scan][paimon_append][paimon_keyed_retry]")
{
  auto dir = fs::canonical(fs::path(__FILE__).parent_path() / "data/paimon");
  group_limits limits{8, 32 << 20, 64 << 20, 256 << 20, 2 << 20, 64 << 20};
  auto split =
    std::make_shared<append_split>(append_split{2,
                                                0,
                                                0,
                                                {{0, "o_orderkey", 0, 0, false},
                                                 {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
                                                 {2147483645, "_VALUE_KIND", 0, 0, false, true},
                                                 {1, "o_custkey", 0, 0, true},
                                                 {1073741823, "_KEY_o_orderkey", 0, 0, false}},
                                                {{(dir / "mor-a.parquet").string(), 1717, 51, 0},
                                                 {(dir / "mor-b.parquet").string(), 1698, 51, 0}},
                                                append_split::eligibility::merge,
                                                append_split::mapping::field_ids,
                                                4});
  auto layout = [split](size_t i) {
    if (i) throw std::logic_error("unexpected split");
    return merge_layout{{{split->files[0].path, 51, 2, 994}, {split->files[1].path, 51, 2, 994}},
                        {{{{0}, {1}}}}};
  };

  SECTION("a denied whole group retries in place and a discarded job returns the grant")
  {
    size_t requests = 0;
    std::weak_ptr<void const> live;
    auto make_source = [&] {
      return make_append_source(
        {split},
        42,
        17,
        limits,
        [&](group_size const& g) -> std::shared_ptr<void const> {
          REQUIRE(g.files == split->files.size());
          REQUIRE(g.device_bytes == limits.device_bytes);
          if (++requests == 1) return {};
          auto grant = std::make_shared<int>();
          live       = grant;
          return grant;
        },
        [](auto) {},
        [](std::string_view) { return sirius::test::make_test_local_ioctx(); },
        {layout, {}});
    };
    auto const decode   = next_group(split->files, 4, limits, false, true);
    limits.device_bytes = decode.device_bytes + 2 * decoded_column_bytes(decode.rows) +
                          deduplicate_workspace(layout(0), limits.files) - 1;
    REQUIRE_THROWS_AS(make_source(), std::length_error);
    REQUIRE(requests == 0);
    ++limits.device_bytes;
    auto source = make_source();
    REQUIRE(std::holds_alternative<sm::preparation_pending>(source.try_claim()));
    REQUIRE(live.expired());
    {
      auto job = source.try_claim();
      REQUIRE(std::holds_alternative<sm::preparation_job>(job));
      REQUIRE_FALSE(live.expired());
    }
    REQUIRE(live.expired());
    REQUIRE(requests == 2);
  }
  SECTION("retry only before take")
  {
    bool const launch = GENERATE(false, true);
    CAPTURE(launch);
    check_retry(launch, limits, split, layout, {}, [](decoded_group const& result) {
      REQUIRE(result.view().num_rows() == 102);
      auto keys = download<int64_t>(result.view().column(0).head(), 102);
      REQUIRE(keys.front() == 2);
      REQUIRE(keys.back() == 994);
      REQUIRE(std::equal(keys.begin(), keys.begin() + 51, keys.begin() + 51));
      REQUIRE(std::adjacent_find(keys.begin(), keys.begin() + 51, std::greater_equal<>{}) ==
              keys.begin() + 51);
      REQUIRE(result.view().column(2).type().id() == cudf::type_id::INT8);
    });
  }
}

TEST_CASE("Paimon retries only before taking the scheduled DV input",
          "[scan][paimon_append][paimon_keyed_retry]")
{
  auto dir = fs::canonical(fs::path(__FILE__).parent_path() / "data/paimon");
  group_limits limits{8, 32 << 20, 64 << 20, 256 << 20, 2 << 20, 64 << 20};
  auto split = std::make_shared<append_split>(append_split{
    4,
    0,
    0,
    {{0, "o_orderkey", 0, 0, false},
     {1, "o_custkey", 0, 0, true},
     {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
     {2147483645, "_VALUE_KIND", 0, 0, false, true},
     {1073741823, "_KEY_o_orderkey", 0, 0, false}},
    {{(dir / "dv-a.parquet").string(), 1366, 4, 0}, {(dir / "dv-b.parquet").string(), 1281, 3, 0}},
    append_split::eligibility::raw_dv,
    append_split::mapping::field_ids,
    2});

  SECTION("a stopped DV reader distinguishes normal EOS, cancellation and read errors")
  {
    enum class outcome { eos, cancel, failure };
    auto const mode = GENERATE(outcome::eos, outcome::cancel, outcome::failure);
    CAPTURE(mode);
    scheduled_scan run;
    auto held  = run.runner.make_hold();
    auto error = std::make_exception_ptr(std::runtime_error("DV read failed"));
    auto reason =
      mode == outcome::cancel ? sm::stop_reason::user_cancel : sm::stop_reason::normal_eos;
    run.start(limits,
              {split},
              {},
              true,
              {{},
               [held, mode, error](prepared_group const&,
                                   sm::preparation_stop_token stop) -> std::vector<file_deletions> {
                 held->wait(10s);
                 if (!stop.stop_requested()) throw std::logic_error("expected stopped DV reader");
                 if (mode == outcome::failure) std::rethrow_exception(error);
                 throw sirius::query_interrupted{};
               }});
    REQUIRE(held->await(10s));
    run.runner.coordinator.request_stop(reason);
    held->release();
    run.runner.finish();
    REQUIRE(run.first_stop == reason);
    REQUIRE_FALSE(run.published.try_acquire());
    REQUIRE(run.out->connector->is_closed());
    REQUIRE(run.live.load() == 0);
    auto terminal = run.runner.completion.terminal_error();
    if (mode == outcome::eos) {
      REQUIRE_FALSE(terminal);
    } else if (mode == outcome::failure) {
      REQUIRE(terminal == error);
    } else {
      REQUIRE(terminal);
      REQUIRE_THROWS_AS(std::rethrow_exception(terminal), sirius::query_interrupted);
    }
  }
  SECTION("retry only before take")
  {
    bool const launch = GENERATE(false, true);
    CAPTURE(launch);
    auto read = [](prepared_group const& group, sm::preparation_stop_token) {
      auto const& files = group.positions.domain()->files;
      return std::vector<file_deletions>{{files.at(0), std::vector<uint8_t>{15}},
                                         {files.at(1), no_deletions{}}};
    };
    check_retry(launch, limits, split, {}, read, [](decoded_group const& result) {
      REQUIRE(result.view().num_rows() == 7);
      auto keys = download<int64_t>(result.view().column(0).head(), 7);
      std::vector<int64_t> expected{2, 6789, 186789, 3552389, 6789, 186789, 3552389};
      REQUIRE(keys == expected);
      REQUIRE(result.source().positions.domain()->file_runs.size() == 2);
    });
  }
}
#endif
}  // namespace
