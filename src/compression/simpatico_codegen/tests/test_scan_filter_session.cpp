// SPDX-License-Identifier: Apache-2.0
#include "api/simpatico_codegen.hpp"
#include "codegen/plan/plan_interpreter.hpp"
#include "decode/decode_session.hpp"
#include "test_utils.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda/memory_resource>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

namespace {

namespace sc                        = sirius::codegen;
constexpr cudf::size_type row_count = 1037;  // partial mask word and partial chunk

std::unique_ptr<cudf::column> sequence(int base,
                                       ::cuda::stream_ref stream,
                                       ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::int32_t> values(row_count);
  std::iota(values.begin(), values.end(), base);
  auto column = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, row_count, cudf::mask_state::UNALLOCATED, stream, mr);
  cuda_check(cudaMemcpyAsync(column->mutable_view().head<std::int32_t>(),
                             values.data(),
                             values.size() * sizeof(values[0]),
                             cudaMemcpyHostToDevice,
                             stream.get()));
  stream.sync();
  return column;
}

template <typename T>
std::vector<T> read(cudf::column_view column, ::cuda::stream_ref stream)
{
  std::vector<T> values(column.size());
  // No producer wait/event here: completed public results must be readable on
  // this unrelated stream. Finish the verification copy before output teardown.
  cuda_check(cudaMemcpyAsync(values.data(),
                             column.head<T>(),
                             values.size() * sizeof(T),
                             cudaMemcpyDeviceToHost,
                             stream.get()));
  stream.sync();
  return values;
}

void verify_values(cudf::table_view output,
                   std::vector<std::int32_t> const& rows,
                   ::cuda::stream_ref stream)
{
  expect(output.num_columns() == 2 && output.num_rows() == static_cast<int>(rows.size()),
         "numeric filtered output shape");
  for (int column = 0; column < 2; ++column) {
    auto actual = read<std::int32_t>(output.column(column), stream);
    for (std::size_t i = 0; i < rows.size(); ++i)
      expect(actual[i] == rows[i] + column * 10000, "numeric filtered output value/order");
  }
}

struct probe_failure : std::runtime_error {
  probe_failure() : std::runtime_error("injected membership failure") {}
};

void numeric_sources(simpatico::stream_pool& pool,
                     ::cuda::stream_ref stream,
                     ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(sequence(0, stream, mr));
  columns.push_back(sequence(10000, stream, mr));
  cudf::table input{std::move(columns)};
  auto compressed = simpatico::compress_with_plan(
    input.view(), "input -> bitpack\n---\ninput -> identity\n", stream, mr);
  std::array<std::size_t, 2> selected{0, 1};
  std::vector<std::int32_t> first_twenty(20);
  std::iota(first_twenty.begin(), first_twenty.end(), 0);
  sc::scan_filter_request request;
  request.fused_scan.max_membership_sources = 4;
  request.routes            = {sc::decode_route::bitpack_mask, sc::decode_route::full};
  request.source_generation = 42;
  request.filters.push_back({0, {0, 19}});
  sc::scan_filter_result result;
  auto output =
    simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
  expect(result.applied && result.survivor_count == 20, "range ballot + full grouped gather");
  verify_values(output->view(), first_twenty, stream);
  {
    auto mask = result.view();
    simpatico::decode_selection selection;
    selection.mask             = &mask;
    selection.survivor_count   = mask.survivor_count;
    selection.survivor_indices = cudf::column_view{
      cudf::data_type{cudf::type_id::INT32}, 20, result.row_indices.data(), nullptr, 0};
    selection.route = sc::decode_route::full;
    std::string error;
    auto full = simpatico::decompress_column(
      *compressed.columns[0].plan_tree, stream, mr, &error, nullptr, &selection);
    expect(full != nullptr, error.c_str());
    expect(read<std::int32_t>(full->view(), stream) == first_twenty,
           "direct FULL remains legal on a compact-capable bitpack plan");
  }
  output.reset();

  // A full-width output uses this request's own threshold on every decode.
  for (bool const accept : {false, true, false}) {
    request.fused_scan.full_route_max_selectivity =
      (20.0 / static_cast<double>(row_count)) * (accept ? 2.0 : 0.5);
    output =
      simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
    expect(result.applied == accept, "full-route selectivity threshold is per request");
    if (accept) {
      verify_values(output->view(), first_twenty, stream);
    } else {
      expect(result.status == sc::scan_filter_status::declined_unselective &&
               output->num_rows() == row_count,
             "full-route threshold decline returns every row");
    }
    output.reset();
  }
  request.fused_scan.full_route_max_selectivity = 0.10;

  request.filters.front().pred = {0, row_count - 1};
  output =
    simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
  expect(!result.applied && result.status == sc::scan_filter_status::declined_unselective,
         "unselective range uses explicit completed policy decline");
  std::vector<std::int32_t> all(row_count);
  std::iota(all.begin(), all.end(), 0);
  verify_values(output->view(), all, stream);
  output.reset();

  auto limit = std::make_shared<cudf::numeric_scalar<std::int32_t>>(20, true, stream, mr);
  stream.sync();
  std::weak_ptr<cudf::numeric_scalar<std::int32_t>> snapshot = limit;
  request.filters.clear();
  request.routes     = {sc::decode_route::full, sc::decode_route::full};
  std::size_t probes = 0;
  request.membership_filters.push_back(
    {0,
     [limit, &probes, &pool](cudf::column_view keys,
                             std::uint32_t const*,
                             ::cuda::stream_ref lane,
                             ::cuda::mr::device_resource_ref resource) {
       expect(std::find(pool.streams.begin(), pool.streams.end(), lane.get()) != pool.streams.end(),
              "probe uses a supplied lane");
       ++probes;
       return cudf::binary_operation(keys,
                                     *limit,
                                     cudf::binary_operator::LESS,
                                     cudf::data_type{cudf::type_id::BOOL8},
                                     lane,
                                     resource);
     }});
  limit.reset();
  expect(!snapshot.expired(), "membership closure pins immutable snapshot");
  request.membership_filters.push_back(
    {1,
     [](cudf::column_view,
        std::uint32_t const*,
        ::cuda::stream_ref,
        ::cuda::mr::device_resource_ref) { return std::unique_ptr<cudf::column>{}; }});
  std::vector<std::uint32_t> keep((row_count + 31) / 32, 0);
  for (int i = 0; i < row_count; i += 2)
    keep[i / 32] |= std::uint32_t{1} << (i % 32);
  request.keep_mask_words = keep.data();
  request.keep_mask_rows  = row_count;
  output =
    simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
  expect(result.applied && result.survivor_count == 10 && result.keep_mask_applied,
         "accepted + declined membership sources and keep-mask tail");
  expect(probes == 1 && result.source_generation == 42, "membership call/generation preserved");
  std::vector<std::int32_t> even;
  for (int i = 0; i < 20; i += 2)
    even.push_back(i);
  verify_values(output->view(), even, stream);
  output.reset();

  request.membership_filters.erase(request.membership_filters.begin());
  expect(snapshot.expired(), "completed session does not retain probe capture");
  output =
    simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
  expect(!result.applied && result.status == sc::scan_filter_status::refused,
         "all-declined source is explicit policy decline before padded mask count");
  expect(result.source_generation == 42, "decline preserves source generation");
  verify_values(output->view(), all, stream);
  output.reset();
  request.keep_mask_words = nullptr;
  request.keep_mask_rows  = 0;

  request.membership_filters.front().probe =
    [](cudf::column_view,
       std::uint32_t const*,
       ::cuda::stream_ref,
       ::cuda::mr::device_resource_ref) -> std::unique_ptr<cudf::column> { throw probe_failure{}; };
  bool const propagated = throws<probe_failure>([&] {
    (void)simpatico::decompress_scan_filter(
      compressed, selected, request, result, pool, stream, mr);
  });
  expect(propagated && result.status == sc::scan_filter_status::failed,
         "probe execution failure is not converted to plain decode");

  request.membership_filters.front().probe = [](cudf::column_view keys,
                                                std::uint32_t const*,
                                                ::cuda::stream_ref lane,
                                                ::cuda::mr::device_resource_ref resource) {
    return cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                     keys.size(),
                                     cudf::mask_state::UNALLOCATED,
                                     lane,
                                     resource);
  };
  expect(throws<std::invalid_argument>([&] {
           (void)simpatico::decompress_scan_filter(
             compressed, selected, request, result, pool, stream, mr);
         }),
         "non-BOOL8 membership result is an error, not semantic decline");
  output = simpatico::decompress(compressed, selected, pool, mr);
  verify_values(output->view(), all, stream);
}

std::vector<std::int32_t> first_rows(std::int32_t count, std::int32_t step = 1)
{
  std::vector<std::int32_t> rows;
  for (std::int32_t row = 0; row < count; row += step)
    rows.push_back(row);
  return rows;
}

// What the membership probes of one decompress_scan_filter call observed, in call order.
struct probe_trace {
  std::vector<cudaStream_t> lanes;
  std::vector<std::vector<std::uint32_t>> priors;  // empty when the probe received no prior
};

// A probe that keeps rows whose key is below @p keep_below, or declines when it is empty, after
// copying its prior to the host on the probe's own stream.
decltype(sc::membership_filter_directive::probe) traced_probe(
  probe_trace& trace,
  std::optional<std::int32_t> keep_below,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  std::shared_ptr<cudf::numeric_scalar<std::int32_t>> limit;
  if (keep_below) {
    limit = std::make_shared<cudf::numeric_scalar<std::int32_t>>(*keep_below, true, stream, mr);
    stream.sync();
  }
  return [&trace, limit](
           cudf::column_view keys,
           std::uint32_t const* prior,
           ::cuda::stream_ref lane,
           ::cuda::mr::device_resource_ref resource) -> std::unique_ptr<cudf::column> {
    trace.lanes.push_back(lane.get());
    auto& words = trace.priors.emplace_back();
    if (prior != nullptr) {
      words.resize((row_count + 31) / 32);
      cuda_check(cudaMemcpyAsync(
        words.data(), prior, words.size() * sizeof(words[0]), cudaMemcpyDeviceToHost, lane.get()));
      lane.sync();
    }
    if (!limit) { return nullptr; }
    return cudf::binary_operation(keys,
                                  *limit,
                                  cudf::binary_operator::LESS,
                                  cudf::data_type{cudf::type_id::BOOL8},
                                  lane,
                                  resource);
  };
}

// Compares the bits of @p words for the batch's rows; padding bits past the last row are ignored.
template <typename Keep>
void expect_rows(std::vector<std::uint32_t> const& words, Keep keep, char const* message)
{
  expect(words.size() == (row_count + 31) / 32, message);
  for (int row = 0; row < row_count; ++row)
    expect(((words[row / 32] >> (row % 32)) & 1U) == (keep(row) ? 1U : 0U), message);
}

// With a range or keep-mask source, membership probes run one at a time on the first lane, each
// given the running combined mask as its prior. Membership-only chunks probe concurrently without
// a prior, and a declined probe's all-ones strip must then be an exact AND identity.
void membership_cascade(simpatico::stream_pool& pool,
                        ::cuda::stream_ref stream,
                        ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(sequence(0, stream, mr));
  columns.push_back(sequence(10000, stream, mr));
  cudf::table input{std::move(columns)};
  auto compressed = simpatico::compress_with_plan(
    input.view(), "input -> bitpack\n---\ninput -> identity\n", stream, mr);
  std::array<std::size_t, 2> selected{0, 1};
  cudaStream_t const first_lane = pool.streams.front();
  auto const on_first_lane      = [&](probe_trace const& trace) {
    return std::all_of(
      trace.lanes.begin(), trace.lanes.end(), [&](auto lane) { return lane == first_lane; });
  };

  {
    sc::scan_filter_request request;
    request.fused_scan.max_membership_sources = 4;
    request.routes = {sc::decode_route::bitpack_mask, sc::decode_route::full};
    request.filters.push_back({0, {0, 199}});
    probe_trace trace;
    request.membership_filters.push_back({1, traced_probe(trace, 10150, stream, mr)});
    request.membership_filters.push_back({1, traced_probe(trace, std::nullopt, stream, mr)});
    request.membership_filters.push_back({1, traced_probe(trace, 10050, stream, mr)});
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
    expect(result.applied && result.survivor_count == 50, "cascade survivor count");
    expect(trace.lanes.size() == 3 && on_first_lane(trace), "cascade probes run on the first lane");
    expect_rows(trace.priors[0], [](int row) { return row < 200; }, "first prior is the range");
    expect_rows(
      trace.priors[1], [](int row) { return row < 150; }, "prior includes the accepted probe");
    expect_rows(
      trace.priors[2],
      [](int row) { return row < 150; },
      "a declined cascade probe leaves the mask unchanged");
    verify_values(output->view(), first_rows(50), stream);
  }

  // A keep mask alone primes the cascade.
  {
    sc::scan_filter_request request;
    request.fused_scan.max_membership_sources = 4;
    request.routes                            = {sc::decode_route::full, sc::decode_route::full};
    std::vector<std::uint32_t> keep((row_count + 31) / 32, 0);
    for (int i = 0; i < row_count; i += 2)
      keep[i / 32] |= std::uint32_t{1} << (i % 32);
    request.keep_mask_words = keep.data();
    request.keep_mask_rows  = row_count;
    probe_trace trace;
    request.membership_filters.push_back({1, traced_probe(trace, std::nullopt, stream, mr)});
    request.membership_filters.push_back({1, traced_probe(trace, 10010, stream, mr)});
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
    expect(result.applied && result.keep_mask_applied && result.survivor_count == 5,
           "keep-mask cascade counts only visible rows");
    expect(trace.lanes.size() == 2 && on_first_lane(trace), "keep-mask cascade lane");
    for (auto const& prior : trace.priors)
      expect_rows(prior, [](int row) { return row % 2 == 0; }, "keep-mask cascade prior");
    verify_values(output->view(), first_rows(10, 2), stream);
  }

  // A probe that throws after an earlier probe queued work and declined.
  {
    sc::scan_filter_request request;
    request.fused_scan.max_membership_sources = 4;
    request.routes = {sc::decode_route::bitpack_mask, sc::decode_route::full};
    request.filters.push_back({0, {0, 19}});
    auto const limit =
      std::make_shared<cudf::numeric_scalar<std::int32_t>>(10010, true, stream, mr);
    stream.sync();
    request.membership_filters.push_back(
      {1,
       [limit](cudf::column_view keys,
               std::uint32_t const*,
               ::cuda::stream_ref lane,
               ::cuda::mr::device_resource_ref resource) -> std::unique_ptr<cudf::column> {
         (void)cudf::binary_operation(keys,
                                      *limit,
                                      cudf::binary_operator::LESS,
                                      cudf::data_type{cudf::type_id::BOOL8},
                                      lane,
                                      resource);
         return nullptr;
       }});
    request.membership_filters.push_back(
      {1,
       [](cudf::column_view,
          std::uint32_t const*,
          ::cuda::stream_ref,
          ::cuda::mr::device_resource_ref) -> std::unique_ptr<cudf::column> {
         throw probe_failure{};
       }});
    sc::scan_filter_result result;
    bool const propagated = throws<probe_failure>([&] {
      (void)simpatico::decompress_scan_filter(
        compressed, selected, request, result, pool, stream, mr);
    });
    expect(propagated && result.status == sc::scan_filter_status::failed,
           "cascade probe failure propagates");
  }

  {
    sc::scan_filter_request request;
    request.routes = {sc::decode_route::full, sc::decode_route::full};
    probe_trace trace;
    request.membership_filters.push_back({1, traced_probe(trace, 10030, stream, mr)});
    request.fused_scan.max_membership_sources = 4;
    request.membership_filters.push_back({1, traced_probe(trace, std::nullopt, stream, mr)});
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
    expect(result.applied && result.survivor_count == 30, "a declined probe is an AND identity");
    expect(trace.priors.size() == 2 && trace.priors[0].empty(), "the first probe has no prior");
    expect_rows(
      trace.priors[1], [](int row) { return row < 30; }, "the first probe primes the prior");
    verify_values(output->view(), first_rows(30), stream);
  }

  {
    sc::scan_filter_request request;
    request.routes = {sc::decode_route::full, sc::decode_route::full};
    probe_trace trace;
    request.membership_filters.push_back({1, traced_probe(trace, std::nullopt, stream, mr)});
    request.membership_filters.push_back({1, traced_probe(trace, std::nullopt, stream, mr)});
    request.fused_scan.max_membership_sources = 4;
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
    expect(!result.applied && result.status == sc::scan_filter_status::refused,
           "all-declined probes refuse the selection");
    verify_values(output->view(), first_rows(row_count), stream);
  }
}

// A measuring request reports the rows each membership probe was evaluated on and kept, counted
// on the device and read back with the survivor count, for the cascade and for concurrent probes,
// and keeps the measurement when it gives compaction up.
void membership_measurement(simpatico::stream_pool& pool,
                            ::cuda::stream_ref stream,
                            ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(sequence(0, stream, mr));
  columns.push_back(sequence(10000, stream, mr));
  cudf::table input{std::move(columns)};
  auto compressed = simpatico::compress_with_plan(
    input.view(), "input -> bitpack\n---\ninput -> identity\n", stream, mr);
  std::array<std::size_t, 2> selected{0, 1};
  auto const expect_probe = [](sc::scan_filter_result const& result,
                               std::size_t index,
                               std::int64_t rows_in,
                               std::int64_t rows_out,
                               char const* message) {
    expect(index < result.membership_probe_rows.size() &&
             result.membership_probe_rows[index].rows_in == rows_in &&
             result.membership_probe_rows[index].rows_out == rows_out,
           message);
  };

  // The cascade after a range: each probe sees the rows the range and the earlier probes kept.
  {
    sc::scan_filter_request request;
    request.fused_scan.max_membership_sources = 4;
    request.routes = {sc::decode_route::bitpack_mask, sc::decode_route::full};
    request.filters.push_back({0, {0, 199}});
    request.measure_membership = true;
    probe_trace trace;
    request.membership_filters.push_back({1, traced_probe(trace, 10150, stream, mr)});
    request.membership_filters.push_back({1, traced_probe(trace, std::nullopt, stream, mr)});
    request.membership_filters.push_back({1, traced_probe(trace, 10050, stream, mr)});
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
    expect(result.applied && result.survivor_count == 50, "measured cascade survivor count");
    expect(result.membership_probes_applied == 2, "measured cascade counts the probes that ran");
    expect(result.membership_rows_in == 200 && result.membership_rows_out == 50,
           "measured cascade starts from the range's survivors");
    expect(result.membership_probe_rows.size() == 3, "one entry per requested probe");
    expect_probe(result, 0, 200, 150, "first cascade probe sees the range's survivors");
    expect_probe(result, 1, -1, -1, "a declined probe reports nothing");
    expect_probe(result, 2, 150, 50, "a later probe sees the earlier probes' survivors");
    verify_values(output->view(), first_rows(50), stream);
  }

  // Concurrent probes without another source: the first sees every row, the next the rows the
  // earlier ones kept, skipping a declined probe.
  {
    sc::scan_filter_request request;
    request.routes             = {sc::decode_route::full, sc::decode_route::full};
    request.measure_membership = true;
    probe_trace trace;
    request.fused_scan.max_membership_sources = 4;
    request.membership_filters.push_back({1, traced_probe(trace, 10100, stream, mr)});
    request.membership_filters.push_back({1, traced_probe(trace, std::nullopt, stream, mr)});
    request.membership_filters.push_back({1, traced_probe(trace, 10030, stream, mr)});
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
    expect(result.applied && result.survivor_count == 30, "measured concurrent survivor count");
    expect(result.membership_rows_in == row_count && result.membership_rows_out == 30,
           "measured concurrent probes start from every row");
    expect_probe(result, 0, row_count, 100, "first concurrent probe sees every row");
    expect_probe(result, 1, -1, -1, "a declined concurrent probe reports nothing");
    expect_probe(result, 2, 100, 30, "a later concurrent probe sees the earlier survivors");
    verify_values(output->view(), first_rows(30), stream);
  }

  // A probe that keeps too many rows: the decode gives compaction up and returns every row, but
  // the measurement it took survives the decline.
  {
    sc::scan_filter_request request;
    request.routes             = {sc::decode_route::full, sc::decode_route::full};
    request.measure_membership = true;
    probe_trace trace;
    request.membership_filters.push_back({1, traced_probe(trace, 10600, stream, mr)});
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
    expect(!result.applied && result.status == sc::scan_filter_status::declined_unselective,
           "unselective measured probe declines compaction");
    expect(result.membership_probes_applied == 1 && result.membership_rows_in == row_count &&
             result.membership_rows_out == 600,
           "an unselective decline keeps the measurement");
    expect_probe(result, 0, row_count, 600, "an unselective decline keeps the probe's rows");
    verify_values(output->view(), first_rows(row_count), stream);
  }

  // Without the request, nothing is counted.
  {
    sc::scan_filter_request request;
    request.routes = {sc::decode_route::bitpack_mask, sc::decode_route::full};
    request.filters.push_back({0, {0, 199}});
    probe_trace trace;
    request.membership_filters.push_back({1, traced_probe(trace, 10050, stream, mr)});
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
    expect(result.applied && result.membership_probes_applied == 1,
           "unmeasured decode still counts the probes that ran");
    expect(result.membership_rows_in == -1 && result.membership_rows_out == -1 &&
             result.membership_probe_rows.empty(),
           "unmeasured decode reports no rows");
  }
}

void bool8_delivery(simpatico::stream_pool& pool,
                    ::cuda::stream_ref stream,
                    ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::string> strings(row_count, "other");
  std::vector<std::int32_t> matched;
  for (int i = 0; i < row_count; i += 97) {
    strings[i] = "match";
    matched.push_back(i);
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_strings_column(strings, {}, stream));
  columns.push_back(sequence(0, stream, mr));
  cudf::table input{std::move(columns)};
  auto compressed =
    simpatico::compress_with_plan(input.view(),
                                  "input -> dictionary -> keys_offsets, keys_chars, indices\n"
                                  "dictionary.indices -> bitpack\n---\ninput -> identity\n",
                                  stream,
                                  mr);

  for (std::vector<std::size_t> selected : {std::vector<std::size_t>{0}, {0, 1}}) {
    sc::scan_filter_request request;
    request.routes = {sc::decode_route::dict_codes};
    if (selected.size() == 2) request.routes.push_back(sc::decode_route::full);
    request.bool8_filters.push_back({0, {"match"}});
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
    expect(result.applied && output->num_rows() == static_cast<int>(matched.size()),
           "BOOL8 dual delivery survivor count");
    expect(output->view().column(0).type().id() == cudf::type_id::BOOL8,
           "predicate result keeps BOOL8, not stored STRING type");
    auto flags = read<std::uint8_t>(output->view().column(0), stream);
    expect(std::all_of(flags.begin(), flags.end(), [](auto value) { return value != 0; }),
           "BOOL8 dual delivery values");
    {
      auto mask = result.view();
      simpatico::decode_selection selection;
      selection.mask             = &mask;
      selection.survivor_count   = mask.survivor_count;
      selection.survivor_indices = cudf::column_view{cudf::data_type{cudf::type_id::INT32},
                                                     static_cast<cudf::size_type>(matched.size()),
                                                     result.row_indices.data(),
                                                     nullptr,
                                                     0};
      selection.route            = sc::decode_route::full;
      simpatico::decode_predicate predicate;
      predicate.equals_any = {"match"};
      std::string error;
      auto full = simpatico::decompress_column(
        *compressed.columns[0].plan_tree, stream, mr, &error, &predicate, &selection);
      expect(full != nullptr, error.c_str());
      expect(full->type().id() == cudf::type_id::BOOL8 && full->size() == output->num_rows(),
             "direct dictionary predicate + FULL keeps BOOL8 and survivor shape");
      expect(read<std::uint8_t>(full->view(), stream) == flags,
             "direct dictionary predicate + FULL gathers once");
    }
    if (selected.size() == 2)
      expect(read<std::int32_t>(output->view().column(1), stream) == matched,
             "BOOL8 and full values share one correctly ordered gather");
  }

  std::array<std::size_t, 2> selected{0, 1};
  sc::scan_filter_request request;
  request.routes = {sc::decode_route::dict_codes, sc::decode_route::full};
  request.bool8_filters.push_back({0, {"other"}});
  sc::scan_filter_result result;
  auto output =
    simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
  expect(!result.applied && result.status == sc::scan_filter_status::declined_unselective,
         "unselective BOOL8/full request declines selection");
  expect(
    output->num_rows() == row_count && output->view().column(0).type().id() == cudf::type_id::BOOL8,
    "policy decline preserves full-width BOOL8 substitution");
  auto flags = read<std::uint8_t>(output->view().column(0), stream);
  for (int i = 0; i < row_count; ++i)
    expect((flags[i] != 0) == (i % 97 != 0), "unselected BOOL8 predicate value");
}

// INT32 column of @p values, null where @p valid is false (no mask when @p valid is empty).
std::unique_ptr<cudf::column> int32_column(std::vector<std::int32_t> const& values,
                                           std::vector<bool> const& valid,
                                           ::cuda::stream_ref stream,
                                           ::cuda::mr::device_resource_ref mr)
{
  auto const n = static_cast<cudf::size_type>(values.size());
  auto column  = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, n, cudf::mask_state::UNALLOCATED, stream, mr);
  cuda_check(cudaMemcpyAsync(column->mutable_view().head<std::int32_t>(),
                             values.data(),
                             values.size() * sizeof(values[0]),
                             cudaMemcpyHostToDevice,
                             stream.get()));
  if (!valid.empty()) {
    std::vector<cudf::bitmask_type> words(static_cast<std::size_t>(cudf::num_bitmask_words(n)), 0);
    cudf::size_type nulls = 0;
    for (cudf::size_type i = 0; i < n; ++i) {
      if (valid[i]) {
        words[i / 32] |= cudf::bitmask_type{1} << (i % 32);
      } else {
        ++nulls;
      }
    }
    auto mask = cudf::create_null_mask(n, cudf::mask_state::UNINITIALIZED, stream, mr);
    cuda_check(cudaMemcpyAsync(mask.data(),
                               words.data(),
                               words.size() * sizeof(words[0]),
                               cudaMemcpyHostToDevice,
                               stream.get()));
    column->set_null_mask(std::move(mask), nulls);
  }
  stream.sync();
  return column;
}

// The column's mask bits as stored, whatever its null_count says; all true without a mask.
std::vector<bool> stored_validity(cudf::column_view column)
{
  std::vector<bool> valid(static_cast<std::size_t>(column.size()), true);
  if (column.null_mask() == nullptr) return valid;
  std::vector<cudf::bitmask_type> words(
    static_cast<std::size_t>(cudf::num_bitmask_words(column.size())));
  cuda_check(cudaMemcpy(
    words.data(), column.null_mask(), words.size() * sizeof(words[0]), cudaMemcpyDeviceToHost));
  for (cudf::size_type i = 0; i < column.size(); ++i)
    valid[i] = (words[i / 32] >> (i % 32)) & 1U;
  return valid;
}

// @p column holds @p expected_valid's pattern in its mask and its null_count.
void expect_validity(cudf::column_view column,
                     std::vector<bool> const& expected_valid,
                     char const* message)
{
  auto const nulls = std::count(expected_valid.begin(), expected_valid.end(), false);
  expect(column.null_count() == nulls, message);
  expect(stored_validity(column) == expected_valid, message);
}

// An equality on a null row is null, so the dictionary-answered source never selects it, even
// where the string stored under the null matches.
void nullable_bool8_applies(simpatico::stream_pool& pool,
                            ::cuda::stream_ref stream,
                            ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::string> strings(row_count, "other");
  std::vector<bool> valid(row_count, true);
  for (int i = 0; i < row_count; ++i) {
    if (i % 97 == 0) strings[i] = "match";
    if (i % 31 == 0) valid[i] = false;
  }
  // make_strings_column stores no characters under a null, so every null row holds the empty
  // string; row 1 holds a valid one.
  strings[1]    = "";
  auto nullable = make_strings_column(strings, valid, stream);
  // The validity rides the plan tree's sidecar; the dictionary itself is null-free.
  auto dictionary = simpatico::compress_with_plan(
    cudf::table_view{{nullable->view()}},
    "input -> dictionary -> keys_offsets, keys_chars, indices\ndictionary.indices -> bitpack\n",
    stream,
    mr);
  auto compressed = simpatico::compress_with_plan(
    cudf::table_view{{sequence(0, stream, mr)->view()}}, "input -> identity\n", stream, mr);
  compressed.columns.push_back(std::move(dictionary.columns[0]));
  stream.sync();
  expect(!valid[0] && valid[1], "fixture has a null row and a valid empty string");

  std::vector<std::int32_t> matched;
  for (int i = 0; i < row_count; ++i)
    if (valid[i] && strings[i] == "match") matched.push_back(i);

  std::array<std::size_t, 2> selected{1, 0};
  sc::scan_filter_request request;
  request.routes = {sc::decode_route::dict_codes, sc::decode_route::full};
  request.bool8_filters.push_back({0, {"match"}});
  sc::scan_filter_result result;
  auto output =
    simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
  expect(result.applied && result.survivor_count == static_cast<std::int64_t>(matched.size()),
         "nullable BOOL8 source drops null rows");
  auto const predicate = output->view().column(0);
  expect(predicate.type().id() == cudf::type_id::BOOL8 && predicate.null_count() == 0,
         "nullable BOOL8 survivors are valid");
  auto const flags = read<std::uint8_t>(predicate, stream);
  expect(std::all_of(flags.begin(), flags.end(), [](auto flag) { return flag != 0; }),
         "nullable BOOL8 survivor values");
  expect(read<std::int32_t>(output->view().column(1), stream) == matched,
         "nullable BOOL8 companion values and row order");
  output.reset();

  // The predicate flags of a selected request are in survivor order and the stored bitmask is not,
  // so a ballot on a null-masked column is refused rather than ANDed with the wrong rows.
  {
    auto mask = result.view();
    simpatico::decode_selection selection;
    selection.mask           = &mask;
    selection.survivor_count = mask.survivor_count;
    selection.survivor_indices =
      cudf::column_view{cudf::data_type{cudf::type_id::INT32},
                        static_cast<cudf::size_type>(mask.survivor_count),
                        result.row_indices.data(),
                        nullptr,
                        0};
    selection.route                      = sc::decode_route::full;
    selection.caller_reattaches_validity = true;
    rmm::device_buffer words(
      cudf::bitmask_allocation_size_bytes(static_cast<cudf::size_type>(mask.survivor_count)),
      stream,
      mr);
    simpatico::decode_session session(pool.refs(), mr);
    expect(throws<simpatico::unsupported_nullable_selection>([&] {
             session.append(simpatico::column_decode_request{
               .source = std::cref(*compressed.columns[1].plan_tree),
               .result = simpatico::predicate_result{simpatico::decode_predicate{{"match"}},
                                                     simpatico::mask_destination{
                                                       static_cast<std::uint32_t*>(words.data()),
                                                       mask.survivor_count}},
               .selection =
                 simpatico::validated_selection(*compressed.columns[1].plan_tree, selection)});
             (void)session.finish();
           }),
           "a selected ballot on a null-masked column is refused");
  }

  // Every null row stores the empty string, so only the validity keeps them out.
  request.bool8_filters.front().equals_any = {""};
  output =
    simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
  expect(result.applied && result.survivor_count == 1, "empty needle skips the null rows");
  expect(output->view().column(0).null_count() == 0 &&
           read<std::uint8_t>(output->view().column(0), stream) == std::vector<std::uint8_t>{1},
         "empty needle survivor is a valid true");
  expect(read<std::int32_t>(output->view().column(1), stream) == std::vector<std::int32_t>{1},
         "empty needle keeps the valid empty string");
  output.reset();

  // An unselective batch still declines with the predicated decode, which keeps the validity.
  request.bool8_filters.front().equals_any = {"other"};
  output =
    simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
  expect(result.status == sc::scan_filter_status::declined_unselective &&
           output->num_rows() == row_count,
         "unselective nullable BOOL8 declines");
  expect(validity_equal(output->view().column(0), nullable->view()),
         "nullable BOOL8 decline preserves exact predicate validity");

  rmm::device_buffer ballot(cudf::bitmask_allocation_size_bytes(row_count), stream, mr);
  std::array<simpatico::mask_destination, 2> const malformed{{
    {static_cast<std::uint32_t*>(ballot.data()), row_count - 1},
    {nullptr, row_count},
  }};
  auto const streams = pool.refs();
  for (auto const destination : malformed) {
    simpatico::decode_session session(streams, mr);
    bool rejected = false;
    try {
      session.append(simpatico::column_decode_request{
        .source = std::cref(*compressed.columns[1].plan_tree),
        .result =
          simpatico::predicate_result{simpatico::decode_predicate{{"match"}}, destination}});
      (void)session.finish();
    } catch (simpatico::unsupported_nullable_selection const&) {
      expect(false, "malformed predicate ballot must fail before nullable selection decline");
    } catch (std::invalid_argument const&) {
      rejected = true;
    }
    expect(rejected, "malformed nullable predicate ballot must propagate invalid_argument");
  }
}

// A null-masked `full` column decodes full width, gathers its values and gets its validity
// compacted to the same survivors.
void nullable_full_route_applies(simpatico::stream_pool& pool,
                                 ::cuda::stream_ref stream,
                                 ::cuda::mr::device_resource_ref mr)
{
  auto compressed = simpatico::compress_with_plan(
    cudf::table_view{{sequence(0, stream, mr)->view()}}, "input -> bitpack\n", stream, mr);
  auto nullable = sequence(10000, stream, mr);
  nullable->set_null_mask(cudf::create_null_mask(row_count, cudf::mask_state::ALL_VALID), 0);
  cudf::set_null_mask(nullable->mutable_view().null_mask(), 3, 4, false);
  nullable->set_null_count(1);
  // The validity rides the plan tree's sidecar; the identity leaf stores the null-free values.
  auto stored = simpatico::compress_with_plan(
    cudf::table_view{{nullable->view()}}, "input -> identity\n", stream, mr);
  compressed.columns.push_back(std::move(stored.columns[0]));
  stream.sync();

  std::array<std::size_t, 2> selected{0, 1};
  sc::scan_filter_request request;
  request.routes = {sc::decode_route::bitpack_mask, sc::decode_route::full};
  request.filters.push_back({0, {0, 19}});
  sc::scan_filter_result result;
  auto output =
    simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
  expect(result.applied && result.survivor_count == 20, "a null-masked full route applies");
  verify_values(output->view(), first_rows(20), stream);
  std::vector<bool> valid(20, true);
  valid[3] = false;
  expect_validity(output->view().column(1), valid, "full route compacts validity");
}

// Range sources on nullable columns never select a null row, whatever value is stored under it,
// and every carried column comes back with its survivors' validity: mixed, all null, and none.
// Both enumerations of the compacted bitpack route are exercised.
void nullable_range_and_carried(simpatico::stream_pool& pool,
                                ::cuda::stream_ref stream,
                                ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::int32_t> filter(row_count), mixed(row_count), clean(row_count);
  std::vector<bool> filter_valid(row_count), mixed_valid(row_count);
  for (int i = 0; i < row_count; ++i) {
    filter_valid[i] = i % 5 != 0;
    // Under a null the stored value is inside the range, so only validity can reject the row.
    filter[i]      = filter_valid[i] ? i : 7;
    mixed_valid[i] = i % 3 != 0;
    mixed[i]       = 10000 + i;
    clean[i]       = 20000 + i;
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(int32_column(filter, filter_valid, stream, mr));
  columns.push_back(int32_column(mixed, mixed_valid, stream, mr));
  columns.push_back(int32_column(clean, std::vector<bool>(row_count, false), stream, mr));
  columns.push_back(int32_column(clean, {}, stream, mr));
  cudf::table input{std::move(columns)};
  auto compressed = simpatico::compress_with_plan(
    input.view(),
    "input -> bitpack\n---\ninput -> bitpack\n---\ninput -> bitpack\n---\n"
    "input -> delta -> differences\ndelta.differences -> bitpack\n",
    stream,
    mr);
  expect(compressed.columns[2].plan_tree->validity.kind == simpatico::validity_kind::all_null,
         "fixture has an all-null column");
  expect(simpatico::probe_column(*compressed.columns[1].plan_tree).compact_route ==
           sc::decode_route::bitpack_mask,
         "validity does not change the route");

  std::vector<std::int32_t> rows;
  for (int i = 0; i < 100; ++i)
    if (filter_valid[i]) rows.push_back(i);
  std::vector<bool> expected_mixed;
  for (auto const row : rows)
    expected_mixed.push_back(mixed_valid[row]);

  std::array<std::size_t, 4> selected{0, 1, 2, 3};
  for (double const index_walk : {1e-9, 0.99}) {
    sc::scan_filter_request request;
    request.fused_scan.index_walk_max_selectivity = index_walk;
    request.routes                                = {sc::decode_route::bitpack_mask,
                                                     sc::decode_route::bitpack_mask,
                                                     sc::decode_route::bitpack_mask,
                                                     sc::decode_route::delta_mask};
    request.filters.push_back({0, {0, 99}});
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
    expect(result.applied && result.survivor_count == static_cast<std::int64_t>(rows.size()),
           "nullable range source drops null rows");
    auto const view = output->view();
    expect(read<std::int32_t>(view.column(0), stream) == rows, "nullable range survivors");
    expect_validity(
      view.column(0), std::vector<bool>(rows.size(), true), "range source survivors are valid");
    auto const mixed_out = read<std::int32_t>(view.column(1), stream);
    for (std::size_t i = 0; i < rows.size(); ++i)
      expect(mixed_out[i] == 10000 + rows[i], "carried nullable values");
    expect_validity(view.column(1), expected_mixed, "carried nullable validity");
    expect_validity(
      view.column(2), std::vector<bool>(rows.size(), false), "carried all-null validity");
    auto const clean_out = read<std::int32_t>(view.column(3), stream);
    for (std::size_t i = 0; i < rows.size(); ++i)
      expect(clean_out[i] == 20000 + rows[i], "carried clean values");
    expect(view.column(3).null_count() == 0, "carried clean column has no nulls");
  }

  // A range over the all-null column selects nothing.
  sc::scan_filter_request request;
  request.routes = {sc::decode_route::bitpack_mask,
                    sc::decode_route::bitpack_mask,
                    sc::decode_route::bitpack_mask,
                    sc::decode_route::delta_mask};
  request.filters.push_back(
    {2, {std::numeric_limits<std::int32_t>::min(), std::numeric_limits<std::int32_t>::max()}});
  sc::scan_filter_result result;
  auto output =
    simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
  expect(result.applied && result.survivor_count == 0 && output->num_rows() == 0,
         "a range over an all-null column selects nothing");

  // The standalone range ballot follows the same rule.
  rmm::device_buffer words(
    static_cast<std::size_t>(sc::selection_mask::AllocWordsFor(row_count)) * sizeof(std::uint32_t),
    stream,
    mr);
  std::string error;
  expect(simpatico::decompress_column_selection_mask(*compressed.columns[0].plan_tree,
                                                     {0, 99},
                                                     static_cast<std::uint32_t*>(words.data()),
                                                     stream,
                                                     mr,
                                                     &error),
         error.c_str());
  std::vector<std::uint32_t> host((row_count + 31) / 32);
  cuda_check(
    cudaMemcpy(host.data(), words.data(), host.size() * sizeof(host[0]), cudaMemcpyDeviceToHost));
  expect_rows(
    host, [&](int row) { return row < 100 && filter_valid[row]; }, "standalone ballot drops nulls");
}

// A membership probe receives its keys with their validity and decides a null row by its own
// policy: a NULL-rejecting key drops it, a NULL-preserving one keeps it. The values stored under
// the nulls would decide the other way, so a probe of those values is caught. Covers the
// concurrent (membership-only) and the cascaded (behind a range) submissions, and the key column
// delivered with its validity compacted.
void nullable_membership(simpatico::stream_pool& pool,
                         ::cuda::stream_ref stream,
                         ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::int32_t> keys(row_count);
  std::vector<bool> valid(row_count);
  for (int i = 0; i < row_count; ++i) {
    valid[i] = i % 16 != 0;
    // Under a null: a member on every other null row, a non-member on the rest.
    keys[i] = valid[i] ? i : ((i / 16) % 2 != 0 ? 0 : 100000);
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(sequence(0, stream, mr));
  columns.push_back(int32_column(keys, valid, stream, mr));
  cudf::table input{std::move(columns)};
  auto compressed = simpatico::compress_with_plan(
    input.view(), "input -> bitpack\n---\ninput -> bitpack\n", stream, mr);
  std::array<std::size_t, 2> selected{0, 1};

  for (bool const keep_nulls : {false, true}) {
    // keys < 150, with a null key deciding by policy, as compute_mask does.
    auto limit  = std::make_shared<cudf::numeric_scalar<std::int32_t>>(150, true, stream, mr);
    auto policy = std::make_shared<cudf::numeric_scalar<bool>>(keep_nulls, true, stream, mr);
    stream.sync();
    cudf::size_type seen_nulls = -1;
    auto probe                 = [limit, policy, &seen_nulls](cudf::column_view k,
                                              std::uint32_t const*,
                                              ::cuda::stream_ref lane,
                                              ::cuda::mr::device_resource_ref resource) {
      seen_nulls      = k.null_count();
      auto const less = cudf::binary_operation(k,
                                               *limit,
                                               cudf::binary_operator::LESS,
                                               cudf::data_type{cudf::type_id::BOOL8},
                                               lane,
                                               resource);
      return cudf::replace_nulls(less->view(), *policy, lane, resource);
    };
    // A `full` key column is the one wave 1 already decoded: an applied decode gathers it, and a
    // declined one hands it to the plain decode, which must still restore its nulls.
    for (auto const key_route : {sc::decode_route::bitpack_mask, sc::decode_route::full}) {
      for (bool const cascade : {false, true}) {
        for (bool const declined : {false, true}) {
          sc::scan_filter_request request;
          request.routes                     = {sc::decode_route::bitpack_mask, key_route};
          request.fused_scan.max_selectivity = declined ? 1e-9 : 1.0;
          request.fused_scan.full_route_max_selectivity = declined ? 1e-9 : 1.0;
          if (cascade) request.filters.push_back({0, {0, 99}});
          request.membership_filters.push_back({1, probe});
          sc::scan_filter_result result;
          auto output = simpatico::decompress_scan_filter(
            compressed, selected, request, result, pool, stream, mr);
          expect(seen_nulls == (row_count + 15) / 16, "probe sees the keys' nulls");
          auto const out_keys = read<std::int32_t>(output->view().column(1), stream);
          if (declined) {
            expect(!result.applied && result.status == sc::scan_filter_status::declined_unselective,
                   "nullable membership declines");
            std::vector<std::int32_t> all(row_count);
            std::iota(all.begin(), all.end(), 0);
            expect(read<std::int32_t>(output->view().column(0), stream) == all,
                   "declined nullable membership rows");
            expect_validity(output->view().column(1), valid, "declined key validity");
            for (int i = 0; i < row_count; ++i)
              if (valid[i]) expect(out_keys[i] == keys[i], "declined key values");
            continue;
          }
          std::vector<std::int32_t> rows;
          std::vector<bool> rows_valid;
          for (int i = 0; i < row_count; ++i) {
            bool const keep = (!cascade || i < 100) && (valid[i] ? i < 150 : keep_nulls);
            if (keep) {
              rows.push_back(i);
              rows_valid.push_back(valid[i]);
            }
          }
          expect(result.applied && result.survivor_count == static_cast<std::int64_t>(rows.size()),
                 "nullable membership survivors");
          expect(read<std::int32_t>(output->view().column(0), stream) == rows,
                 "nullable membership rows");
          expect_validity(output->view().column(1), rows_valid, "nullable membership key validity");
          for (std::size_t i = 0; i < rows.size(); ++i)
            if (rows_valid[i]) expect(out_keys[i] == rows[i], "nullable membership key values");
        }
      }
    }
  }
}

// A delivered `full` key column that wave 1 decoded for its probe is reused, by the gather of an
// applied decode or by the plain decode of a declined one. Either way it keeps its logical type,
// which the walk's integer storage does not carry. Only the key is delivered, so the scan supplies
// one output type while the declined decode returns the trailing range column too.
void kept_key_types(simpatico::stream_pool& pool,
                    ::cuda::stream_ref stream,
                    ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::int32_t> all(row_count);
  std::iota(all.begin(), all.end(), 0);
  for (auto const type : {cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
                          cudf::data_type{cudf::type_id::DECIMAL32, -2},
                          cudf::data_type{cudf::type_id::INT32}}) {
    for (auto const* plan : {"input -> identity\n", "input -> bitpack\n"}) {
      auto key = cudf::make_fixed_width_column(type, row_count, cudf::mask_state::UNALLOCATED);
      cuda_check(cudaMemcpy(key->mutable_view().head<std::int32_t>(),
                            all.data(),
                            all.size() * sizeof(all[0]),
                            cudaMemcpyHostToDevice));
      auto compressed =
        simpatico::compress_with_plan(cudf::table_view{{key->view()}}, plan, stream, mr);
      auto range = simpatico::compress_with_plan(
        cudf::table_view{{sequence(0, stream, mr)->view()}}, "input -> bitpack\n", stream, mr);
      compressed.columns.push_back(std::move(range.columns[0]));
      stream.sync();

      auto limit = std::make_shared<cudf::numeric_scalar<std::int32_t>>(990, true, stream, mr);
      stream.sync();
      cudf::data_type seen{cudf::type_id::EMPTY};
      auto probe = [limit, &seen](cudf::column_view keys,
                                  std::uint32_t const*,
                                  ::cuda::stream_ref lane,
                                  ::cuda::mr::device_resource_ref resource) {
        seen = keys.type();
        return cudf::binary_operation(cudf::bit_cast(keys, cudf::data_type{cudf::type_id::INT32}),
                                      *limit,
                                      cudf::binary_operator::LESS,
                                      cudf::data_type{cudf::type_id::BOOL8},
                                      lane,
                                      resource);
      };
      std::array<std::size_t, 2> selected{0, 1};
      for (bool const declined : {false, true}) {
        sc::scan_filter_request request;
        request.routes           = {sc::decode_route::full, sc::decode_route::bitpack_mask};
        request.delivered_prefix = 1;
        request.output_types     = {type};
        request.fused_scan.max_selectivity            = declined ? 1e-9 : 1.0;
        request.fused_scan.full_route_max_selectivity = declined ? 1e-9 : 1.0;
        request.filters.push_back({1, {0, 1023}});
        request.membership_filters.push_back({0, probe});
        sc::scan_filter_result result;
        auto output = simpatico::decompress_scan_filter(
          compressed, selected, request, result, pool, stream, mr);
        expect(seen == type, "probe sees the key's logical type");
        auto const view = output->view();
        if (declined) {
          expect(result.status == sc::scan_filter_status::declined_unselective &&
                   view.num_columns() == 2 && view.num_rows() == row_count,
                 "declined decode returns every selected column");
          expect(view.column(0).type() == type, "declined kept key keeps its logical type");
          expect(read<std::int32_t>(view.column(0), stream) == all, "declined kept key values");
          expect(view.column(1).type() == cudf::data_type{cudf::type_id::INT32} &&
                   read<std::int32_t>(view.column(1), stream) == all,
                 "declined trailing range column");
          continue;
        }
        expect(result.applied && view.num_columns() == 1 && view.num_rows() == 990,
               "applied decode returns the delivered key");
        expect(view.column(0).type() == type, "gathered kept key keeps its logical type");
        expect(read<std::int32_t>(view.column(0), stream) == first_rows(990),
               "gathered kept key values");
      }
    }
  }
}

// Borrowed lanes may repeat and may include the output stream, as lanes taken from a shared pool
// do. The phase joins, the index waits, and the cleanup waits must stay correct; results must match
// the stream_pool overloads; and the call must leave every lane usable.
void aliased_borrowed_lanes(simpatico::stream_pool& pool,
                            ::cuda::stream_ref stream,
                            ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(sequence(0, stream, mr));
  columns.push_back(sequence(10000, stream, mr));
  cudf::table input{std::move(columns)};
  auto compressed = simpatico::compress_with_plan(
    input.view(), "input -> bitpack\n---\ninput -> identity\n", stream, mr);
  // Non-blocking, as production lanes are: no implicit ordering with the legacy default stream.
  rmm::cuda_stream lane{rmm::cuda_stream::flags::non_blocking};
  rmm::cuda_stream out{rmm::cuda_stream::flags::non_blocking};
  std::array<::cuda::stream_ref, 4> const lanes{lane, out, lane, out};
  std::array<std::size_t, 2> selected{0, 1};

  // Two sources on different lanes, a full-width column, and a keep mask exercise every join.
  sc::scan_filter_request request;
  request.routes = {sc::decode_route::bitpack_mask, sc::decode_route::full};
  request.filters.push_back({0, {0, 19}});
  request.filters.push_back({0, {5, row_count - 1}});
  std::vector<std::uint32_t> keep((row_count + 31) / 32, ~std::uint32_t{0});
  request.keep_mask_words = keep.data();
  request.keep_mask_rows  = row_count;
  std::vector<std::int32_t> survivors(15);
  std::iota(survivors.begin(), survivors.end(), 5);
  for (bool pooled : {true, false}) {
    sc::scan_filter_result result;
    auto output =
      pooled
        ? simpatico::decompress_scan_filter(compressed, selected, request, result, pool, out, mr)
        : simpatico::decompress_scan_filter(compressed, selected, request, result, lanes, out, mr);
    expect(result.applied && result.survivor_count == 15,
           "borrowed lanes: filtered decode applied");
    verify_values(output->view(), survivors, stream);
  }

  // A membership probe runs on its assigned lane, whichever handle that repeats.
  request.filters.pop_back();
  request.keep_mask_words = nullptr;
  request.keep_mask_rows  = 0;
  cudf::numeric_scalar<std::int32_t> const lower(10005, true, stream, mr);
  stream.sync();
  request.membership_filters.push_back(
    {1,
     [&lanes, &lower](cudf::column_view keys,
                      std::uint32_t const*,
                      ::cuda::stream_ref assigned,
                      ::cuda::mr::device_resource_ref resource) {
       expect(std::find(lanes.begin(), lanes.end(), assigned) != lanes.end(),
              "probe uses a borrowed lane");
       return cudf::binary_operation(keys,
                                     lower,
                                     cudf::binary_operator::GREATER_EQUAL,
                                     cudf::data_type{cudf::type_id::BOOL8},
                                     assigned,
                                     resource);
     }});
  {
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(compressed, selected, request, result, lanes, out, mr);
    expect(result.applied && result.survivor_count == 15, "borrowed lanes: membership source");
    verify_values(output->view(), survivors, stream);
  }

  std::vector<std::int32_t> all(row_count);
  std::iota(all.begin(), all.end(), 0);
  std::array<simpatico::decode_predicate, 2> const no_predicates{};
  verify_values(simpatico::decompress(compressed, selected, pool, mr)->view(), all, stream);
  verify_values(simpatico::decompress(compressed, selected, lanes, mr)->view(), all, stream);
  verify_values(
    simpatico::decompress(compressed, selected, no_predicates, lanes, mr)->view(), all, stream);

  // A BOOL8-only request leaves wave 2 empty, so the phase itself waits on the repeated lanes.
  {
    std::vector<std::string> strings(row_count, "other");
    cudf::size_type matches = 0;
    for (int i = 0; i < row_count; i += 97, ++matches)
      strings[i] = "match";
    std::vector<std::unique_ptr<cudf::column>> string_columns;
    string_columns.push_back(make_strings_column(strings, {}, stream));
    cudf::table string_input{std::move(string_columns)};
    auto dictionary =
      simpatico::compress_with_plan(string_input.view(),
                                    "input -> dictionary -> keys_offsets, keys_chars, indices\n"
                                    "dictionary.indices -> bitpack\n",
                                    stream,
                                    mr);
    std::array<std::size_t, 1> const only{0};
    sc::scan_filter_request bool8;
    bool8.routes = {sc::decode_route::dict_codes};
    bool8.bool8_filters.push_back({0, {"match"}});
    sc::scan_filter_result result;
    auto output =
      simpatico::decompress_scan_filter(dictionary, only, bool8, result, lanes, out, mr);
    expect(result.applied && output->num_rows() == matches, "borrowed lanes: BOOL8-only request");
    auto flags = read<std::uint8_t>(output->view().column(0), stream);
    expect(std::all_of(flags.begin(), flags.end(), [](auto flag) { return flag != 0; }),
           "borrowed lanes: BOOL8 values");
  }

  // The borrowed lanes still accept work after the calls.
  rmm::device_buffer probe(sizeof(std::uint32_t), stream, mr);
  stream.sync();
  for (auto const borrowed : lanes) {
    cuda_check(cudaMemsetAsync(probe.data(), 0, probe.size(), borrowed.get()));
    cuda_check(cudaStreamSynchronize(borrowed.get()));
  }
}

// The dict_codes route with a published key width gathers straight from the stored key chars;
// with the hint cleared the same request takes the general route (compacted codes, then a
// dictionary rebuilt with an unknown width it measures). Both must yield the filtered strings.
void dict_codes_gather(simpatico::stream_pool& pool,
                       ::cuda::stream_ref stream,
                       ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::string> const keys{"AB", "CD", "EF"};
  std::vector<std::string> strings(row_count);
  for (int i = 0; i < row_count; ++i)
    strings[i] = keys[(i * 5 + i / 7) % keys.size()];
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_strings_column(strings, {}, stream));
  columns.push_back(sequence(0, stream, mr));
  cudf::table input{std::move(columns)};
  auto compressed =
    simpatico::compress_with_plan(input.view(),
                                  "input -> dictionary -> keys_offsets, keys_chars, indices\n"
                                  "dictionary.indices -> bitpack\n---\ninput -> bitpack\n",
                                  stream,
                                  mr);
  auto& tree      = *compressed.columns[0].plan_tree;
  auto dictionary = std::find_if(
    tree.nodes.begin(), tree.nodes.end(), [](auto const& node) { return node.op == "dictionary"; });
  expect(dictionary != tree.nodes.end() && dictionary->dictionary_key_width_hint == 2,
         "dict_codes fixture did not publish its key width");

  std::vector<std::string> const expected_strings(strings.begin(), strings.begin() + 20);
  auto expected = make_strings_column(expected_strings, {}, stream);
  std::array<std::size_t, 2> selected{0, 1};
  sc::scan_filter_request request;
  request.routes = {sc::decode_route::dict_codes, sc::decode_route::bitpack_mask};
  request.filters.push_back({1, {0, 19}});
  sc::scan_filter_result result;
  auto output =
    simpatico::decompress_scan_filter(compressed, selected, request, result, pool, stream, mr);
  expect(result.applied && result.survivor_count == 20, "dict_codes range filter applied");
  expect(output->view().column(0).type().id() == cudf::type_id::STRING &&
           strings_equal(expected->view(), output->view().column(0), stream),
         "dict_codes gather strings");

  auto mask = result.view();
  simpatico::decode_selection selection;
  selection.mask           = &mask;
  selection.survivor_count = mask.survivor_count;
  selection.route          = sc::decode_route::dict_codes;
  std::string error;
  auto hinted = simpatico::decompress_column(tree, stream, mr, &error, nullptr, &selection);
  expect(hinted != nullptr, error.c_str());
  expect(strings_equal(expected->view(), hinted->view(), stream),
         "direct dict_codes gather with the published width");
  // Clearing the hint before the decode is a test-only way to force the general route.
  dictionary->dictionary_key_width_hint = -1;
  auto measured = simpatico::decompress_column(tree, stream, mr, &error, nullptr, &selection);
  expect(measured != nullptr, error.c_str());
  expect(strings_equal(hinted->view(), measured->view(), stream),
         "dict_codes general route differs from the hinted gather");
  // A positive hint that does not describe the stored key chars is corrupt metadata: the gather
  // specialization declines instead of addressing the chars with it, and the general route then
  // rejects the hint.
  dictionary->dictionary_key_width_hint = 3;
  bool rejected                         = false;
  try {
    (void)simpatico::decompress_column(tree, stream, mr, &error, nullptr, &selection);
  } catch (std::invalid_argument const&) {
    rejected = true;
  }
  expect(rejected, "dict_codes gather accepted a key width hint that contradicts the key chars");
}

// A full-width output caps compaction at full_route_max_selectivity, unless a dict_codes output
// shares the batch: then the ordinary max_selectivity ceiling applies.
void dict_codes_lifts_full_route_ceiling(simpatico::stream_pool& pool,
                                         ::cuda::stream_ref stream,
                                         ::cuda::mr::device_resource_ref mr)
{
  std::vector<std::string> const keys{"MAIL", "SHIP", "AIR"};
  std::vector<std::string> strings(row_count);
  for (int i = 0; i < row_count; ++i)
    strings[i] = keys[(i * 5 + i / 7) % keys.size()];
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(make_strings_column(strings, {}, stream));
  columns.push_back(sequence(0, stream, mr));
  columns.push_back(sequence(10000, stream, mr));
  cudf::table input{std::move(columns)};
  auto compressed =
    simpatico::compress_with_plan(input.view(),
                                  "input -> dictionary -> keys_offsets, keys_chars, indices\n"
                                  "dictionary.indices -> bitpack\n---\ninput -> bitpack\n---\n"
                                  "input -> identity\n",
                                  stream,
                                  mr);

  auto filtered = [&](std::vector<std::size_t> const& selected,
                      std::vector<sc::decode_route> routes,
                      std::int64_t keep,
                      sc::scan_filter_result& result) {
    sc::scan_filter_request request;
    request.routes = std::move(routes);
    request.filters.push_back({selected.size() - 2, {0, keep - 1}});
    expect(request.fused_scan.full_route_max_selectivity == 0.10 &&
             request.fused_scan.max_selectivity == 0.35,
           "default selectivity ceilings");
    return simpatico::decompress_scan_filter(
      compressed, selected, request, result, pool, stream, mr);
  };
  std::int64_t const fifth = row_count / 5;

  sc::scan_filter_result result;
  auto output =
    filtered({0, 1, 2},
             {sc::decode_route::dict_codes, sc::decode_route::bitpack_mask, sc::decode_route::full},
             fifth,
             result);
  expect(result.applied && result.survivor_count == fifth,
         "a dict_codes output keeps compaction above the full-route ceiling");
  std::vector<std::string> const expected_strings(strings.begin(), strings.begin() + fifth);
  auto expected = make_strings_column(expected_strings, {}, stream);
  expect(strings_equal(expected->view(), output->view().column(0), stream),
         "dict_codes strings beside a full output");
  auto const full = read<std::int32_t>(output->view().column(2), stream);
  for (std::int64_t i = 0; i < fifth; ++i)
    expect(full[i] == 10000 + i, "full output gathered beside a dict_codes output");
  output.reset();

  output =
    filtered({1, 2}, {sc::decode_route::bitpack_mask, sc::decode_route::full}, fifth, result);
  expect(!result.applied && result.status == sc::scan_filter_status::declined_unselective,
         "without a dict_codes output the full-route ceiling applies");
  output.reset();

  output =
    filtered({0, 1, 2},
             {sc::decode_route::dict_codes, sc::decode_route::bitpack_mask, sc::decode_route::full},
             row_count / 2,
             result);
  expect(!result.applied && result.status == sc::scan_filter_status::declined_unselective &&
           output->num_rows() == row_count,
         "a dict_codes output still declines above max_selectivity beside a full output");
}

}  // namespace

int main()
{
  try {
    // cuDF intentionally retains its default pinned pool until process exit.
    // Use individually freed pinned allocations so this standalone fixture can
    // check complete teardown without suppressing process-global pool leaks.
    setenv("LIBCUDF_PINNED_POOL_SIZE", "0", 1);
    setenv("LIBCUDF_PINNED_POOL_MAX_SIZE", "0", 1);
    expect(cudf::config_default_pinned_memory_resource({.pool_size = 0}),
           "pinned resource was initialized before test configuration");
    rmm::mr::cuda_async_memory_resource resource{64U << 20};
    current_resource_guard current{resource};
    rmm::cuda_stream stream;
    simpatico::stream_pool pool;
    expect(pool.init(4), "stream pool initialization");
    numeric_sources(pool, stream, resource);
    membership_cascade(pool, stream, resource);
    membership_measurement(pool, stream, resource);
    bool8_delivery(pool, stream, resource);
    nullable_bool8_applies(pool, stream, resource);
    dict_codes_gather(pool, stream, resource);
    dict_codes_lifts_full_route_ceiling(pool, stream, resource);
    nullable_full_route_applies(pool, stream, resource);
    nullable_range_and_carried(pool, stream, resource);
    nullable_membership(pool, stream, resource);
    kept_key_types(pool, stream, resource);
    aliased_borrowed_lanes(pool, stream, resource);
    cuda_check(pool.sync_all());
    stream.synchronize();
    cuda_check(cudaDeviceSynchronize());
    std::puts("test_scan_filter_session: OK");
    return 0;
  } catch (std::exception const& error) {
    std::fprintf(stderr, "test_scan_filter_session: FAIL: %s\n", error.what());
    return 1;
  }
}
