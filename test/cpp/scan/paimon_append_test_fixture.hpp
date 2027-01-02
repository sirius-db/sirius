// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/append_packed_source.hpp"
#include "op/scan/paimon/append_packing.hpp"
#include "op/scan/sirius_gpu_scan_operator_data.hpp"
#include "scan_manager/preparation_fixture.hpp"

#include <cudf/types.hpp>

#include <catch.hpp>
#include <core_functions_extension.hpp>
#include <duckdb.hpp>
#include <parquet_extension.hpp>
#include <utils/local_ioctx.hpp>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <semaphore>
#include <stop_token>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::op::scan::paimon_parquet::append_test {

namespace fs   = std::filesystem;
namespace prep = sirius::test::preparation;
namespace sm   = sirius::scan_manager;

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
  group_limits limits{0, 1 << 20, 4 << 20, 128 << 20, 1 << 20, 64 << 20, 0, 1, 1, 4};
  std::weak_ptr<void const> lease;
  std::stop_source cancel;
  int opened{};
  int stop_on{};
  bool pressure{};
  std::optional<append_range> range;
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
      sm::preparation_stop_token{cancel.get_token()},
      range);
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
    if (res->HasError()) FAIL(res->GetError());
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

// NULL payload bytes alone can still match an expected value, especially zero.
inline auto download_required_int64(cudf::column_view const& keys)
{
  REQUIRE(keys.type().id() == cudf::type_id::INT64);
  REQUIRE(keys.null_count() == 0);
  if (keys.nullable()) {
    auto const end = size_t(keys.offset()) + keys.size();
    auto mask      = download<cudf::bitmask_type>(keys.null_mask(), (end + 31) / 32);
    for (size_t i = keys.offset(); i < end; ++i)
      if (!((mask[i / 32] >> (i % 32)) & 1)) FAIL("Unexpected NULL at row " << i - keys.offset());
  }
  return download<int64_t>(keys.data<int64_t>(), keys.size());
}

inline void check_fixture_rows(cudf::table_view view,
                               append_split const& split,
                               std::size_t first,
                               std::size_t files)
{
  REQUIRE(view.column(0).type() == cudf::data_type(cudf::type_id::DECIMAL64, -2));
  auto v = download<int64_t>(view.column(0).head(), view.num_rows());
  auto k = download_required_int64(view.column(1));
  REQUIRE(view.column(0).nullable());
  auto mask = download<cudf::bitmask_type>(view.column(0).null_mask(), (view.num_rows() + 31) / 32);
  int64_t pos = 0;
  for (std::size_t j = 0; j < files; ++j) {
    auto const& file = split.files.at(first + j);
    for (int64_t i = 0; i < file.row_count; ++i, ++pos) {
      bool valid = (mask.at(pos / 32) >> (pos % 32)) & 1;
      if (k.at(pos) != i % 13 || valid != (i % 5 != 0) ||
          (valid && v.at(pos) != (i % 17 - 7 + static_cast<int64_t>(first + j)) * 100))
        FAIL("Incorrect Paimon value at file " << first + j << " row " << i);
    }
  }
  REQUIRE(pos == view.num_rows());
}

inline void check_output(decoded_group const& batch, append_split const& split, std::size_t first)
{
  auto const& input = batch.source();
  check_fixture_rows(batch.view(), split, first, input.charge.files);
  int64_t pos = 0;
  for (std::size_t j = 0; j < input.charge.files; ++j) {
    auto const& file = split.files.at(first + j);
    REQUIRE(input.positions.domain()->files.at(j).identity == file.path);
    for (int64_t i = 0; i < file.row_count; ++i, ++pos)
      if (input.positions.resolve(pos) != std::pair{j, i})
        FAIL("Incorrect Paimon position at file " << first + j << " row " << i);
  }
}

struct cancel_on_allocation {
  ::cuda::mr::device_resource_ref upstream;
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

struct scheduled_scan {
  std::atomic<int> capacity{1}, live{}, opened{}, denied{};
  std::counting_semaphore<> published{0};
  std::binary_semaphore pressure{0};
  bool relabel = false;
  std::function<void(std::string_view)> before_open;
  std::function<void(size_t)> before_settle;
  std::atomic<size_t> starts{}, finishes{};
  uint64_t max_h{}, max_g{}, window_host{};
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
    auto bind = [this](auto w) { wake = std::move(w); };
    auto resolve =
      [this, ctx = sirius::test::make_test_local_ioctx(), on_open](std::string_view p) {
        if (before_open) before_open(p);
        auto i = ++opened;
        if (on_open) on_open(i);
        return ctx;
      };
    group_hooks hooks{2,
                      [this](uint64_t h, uint64_t g, uint64_t w, uint64_t, packed_bounds) {
                        max_h       = h;
                        max_g       = g;
                        window_host = w;
                      },
                      [this](auto const& lease) {
                        if (!lease || &static_cast<grant const*>(lease.get())->scan != this)
                          throw std::logic_error("wrong startup lease");
                        ++starts;
                      },
                      [this](auto const&) { ++finishes; },
                      [](uint64_t n) { return std::make_shared<uint64_t>(n); }};
    std::shared_ptr<read_layout> layout;
    if (before_settle) {
      layout          = std::make_shared<read_layout>();
      layout->ends    = {splits.front()->files.size()};
      hooks.available = [limits] {
        return group_capacity{limits.host_bytes, limits.device_bytes, 2};
      };
    }
    auto source =
      packed
        ? make_packed_append_source(
            std::move(splits), 42, 17, limits, reserve, bind, resolve, hooks, {}, layout)
        : make_append_source(
            std::move(splits), 42, 17, limits, reserve, bind, resolve, std::move(keyed), hooks);
    if (before_settle) {
      source.try_claim = [this, claim = std::move(source.try_claim), n = size_t{}]() mutable {
        auto result = claim();
        if (auto* job = std::get_if<sm::preparation_job>(&result)) {
          *job = std::move(*job).map_output([this, i = n++](auto input) {
            before_settle(i);
            return input;
          });
        }
        return result;
      };
    }
    if (observe_stop) {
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
    using namespace std::chrono_literals;
    REQUIRE(published.try_acquire_for(10s));
    auto result = out->connector->get_next_split();
    REQUIRE(result.has_value());
    return std::move(*result);
  }
};

inline auto const& metadata(sirius::op::operator_data& input)
{
  return dynamic_cast<sirius::op::scan::scan_operator_input&>(input).get_scan_info();
}

}  // namespace sirius::op::scan::paimon_parquet::append_test
