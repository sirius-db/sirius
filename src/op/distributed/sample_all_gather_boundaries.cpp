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

#include "op/distributed/sample_all_gather_boundaries.hpp"

#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "exchange/all_gather.hpp"
#include "exchange/exchange_service.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/distributed/sort_range_sizing.hpp"
#include "op/merge/gpu_merge_impl.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "sirius/exception.hpp"

#include <cudf/copying.hpp>
#include <cudf/search.hpp>

#include <algorithm>
#include <cmath>
#include <exception>
#include <numeric>
#include <utility>

namespace sirius::op {

namespace {

//! Whether @p gpu charges an allocation to the reservation of the stream it is made on, not to the
//! one of the thread that makes it. A space no reservation manager knows is taken to track per
//! thread, as Sirius configures its own.
bool reserves_per_stream(cucascade::memory::memory_space const& gpu)
{
  using manager = sirius::memory::sirius_memory_reservation_manager;
  return manager::gpu_allocation_tracking_scope(gpu) ==
         manager::allocation_tracking_scope::PER_STREAM;
}

std::size_t ceil_div(std::size_t count, std::size_t divisor)
{
  return count == 0 ? 0 : 1 + (count - 1) / divisor;
}

//! Where a cut of the global sample falls.
struct sample_cut {
  //! Of the rows equal to the cut's key that lie in its range, the fraction below the cut.
  double fraction = 0;
  //! The cut, in rows of the sample: it may lie inside a row.
  double rank = 0;
};

/**
 * @brief Places a cut that is wanted at @p rank of the sorted global sample.
 *
 * @param rank The rank, in rows: it lies in row floor(rank), whose key the cut's boundary is.
 * @param run The rows of the sample equal to that key.
 * @param first The start of the range the cut divides, in rows; it may lie inside a row.
 * @param past The end of that range.
 * @param fine Whether each part of the range holds at least fine_rows_per_range sample rows.
 */
sample_cut place_cut(
  double rank, sirius_physical_sort_sample::equal_key_run run, double first, double past, bool fine)
{
  // The rows equal to the key that lie in the range.
  auto const begin = std::max(static_cast<double>(run.first), first);
  auto const end   = std::min(static_cast<double>(run.past), past);
  if (!(begin < end)) {
    throw sirius::internal_exception(
      "[sort_sample] a boundary's key has no row in its range of the global sample");
  }
  // A key the sample holds once, in a range with many sample rows: the cut goes before the key,
  // as it does without the split, and no batch is searched for the rows equal to it.
  if (fine && run.past - run.first == 1) { return {0.0, begin}; }
  // Below 1: the rank is below the range's end, and rounding must not make the fraction 1.
  auto const fraction = std::clamp((rank - begin) / (end - begin), 0.0, std::nextafter(1.0, 0.0));
  // The rank asked for, not one worked back from the fraction: rounding can put that just below
  // a whole row, and the range that ends at this cut would lose the row.
  return {fraction, std::clamp(rank, begin, end)};
}

// Loads are expressed in merge partitions. The row budget applies independently of the
// receiver's byte target. Local amounts include projections derived from a sender's own run.
struct merge_load {
  long double local_rows     = 0;
  long double observed_rows  = 0;
  long double unread_rows    = 0;
  long double local_bytes    = 0;
  long double expected_bytes = 0;

  void add(merge_load const& source, long double fraction)
  {
    local_rows += source.local_rows * fraction;
    observed_rows += source.observed_rows * fraction;
    // Any one unfinished sender could hold more than its equal share of the rows still missing
    // from the cluster plan (uncounted_rows_share()).
    unread_rows = std::max(unread_rows, source.unread_rows * fraction);
    local_bytes += source.local_bytes * fraction;
    expected_bytes += source.expected_bytes * fraction;
  }
};

merge_load sender_load(exchange::input_estimate const& input,
                       sort_input_shares const& shares,
                       std::size_t sender,
                       std::size_t target)
{
  constexpr long double row_budget = max_sort_rows_per_range;
  bool const reading               = has_planner_estimate(input) || input.observed_rows;
  auto const bytes = [&](long double amount) { return target == 0 ? 0.L : amount / target; };
  // Use this sender's contribution to the cluster estimate wherever its keys go. Its own
  // projection can be higher when the senders disagree about the cluster cardinality.
  auto const shared_bytes =
    input.local.bytes + static_cast<long double>(shares.unread_bytes_by_sender[sender]);
  auto const expected_bytes =
    std::max<long double>(shared_bytes, own_sort_input(input, shares).bytes);
  auto const unread =
    reading ? uncounted_rows_share(shares.unobserved_plan_rows, shares.reading) : std::uint64_t{0};
  return {input.local.rows / row_budget,
          input.observed_rows.value_or(input.local.rows) / row_budget,
          unread / row_budget,
          bytes(input.local.bytes),
          bytes(expected_bytes)};
}

std::size_t range_count(long double load)
{
  return static_cast<std::size_t>(
    std::min<long double>(std::ceil(load), std::numeric_limits<cudf::size_type>::max()));
}

// How much more work to assign to the cuts, subject to the planner or sample cap.
// The load that already determined the cuts retains its full weight when a cap binds.
long double additional_load(long double used, long double extra, long double cap)
{
  return std::min(extra, std::max(0.L, cap - used));
}

struct weighted_interval {
  double first;
  double past;
  merge_load load{};
  long double weight = 0;
};

std::vector<double> partition_ranks(std::vector<weighted_interval>& intervals,
                                    std::size_t parts,
                                    std::size_t byte_cap,
                                    bool& can_snap)
{
  long double total = 0;
  for (auto& bin : intervals) {
    bin.weight = bin.load.local_rows;
    total += bin.weight;
  }
  // A range must fit both resources, even when wide keys and numerous rows occupy different
  // parts of the interval. Only add the pressure that the preceding constraints did not cover.
  auto include = [&](auto pressure, long double cap) {
    long double extra = 0;
    for (auto const& bin : intervals) {
      extra += std::max(0.L, pressure(bin.load) - bin.weight);
    }
    if (extra == 0) { return; }
    auto const add = additional_load(total, extra, cap);
    for (auto& bin : intervals) {
      bin.weight += std::max(0.L, pressure(bin.load) - bin.weight) * (add / extra);
    }
    total += add;
  };
  include([](auto const& load) { return load.local_bytes; }, byte_cap);
  // Only the extra weight needed at an under-covered key spends the planner allowance.
  // Row cuts can exceed the sample's byte cap, including when measured bytes filled it.
  auto const planner_limit = total + max_estimated_sort_ranges;
  include([](auto const& load) { return load.observed_rows + load.unread_rows; }, planner_limit);
  include([](auto const& load) { return load.expected_bytes; },
          std::min<long double>(byte_cap, planner_limit));
  parts = std::max(parts, range_count(total));
  std::vector<double> ranks(parts - 1);
  auto const first   = intervals.front().first;
  auto const past    = intervals.back().past;
  auto const density = total / (past - first);
  // Keep the exact rank arithmetic and cheap singleton cuts for a uniform sample. Snapping
  // can move one sample row into the next range, so it also needs that much headroom.
  bool const uniform = std::all_of(intervals.begin(), intervals.end(), [&](auto const& bin) {
    auto const expected = density * (bin.past - bin.first);
    return std::abs(bin.weight - expected) <=
           32 * std::numeric_limits<double>::epsilon() * std::max(bin.weight, expected);
  });
  can_snap           = uniform && total / parts + density <= 1;
  if (uniform) {
    for (std::size_t i = 1; i < parts; ++i) {
      ranks[i - 1] = first + (past - first) * static_cast<double>(i) / parts;
    }
    return ranks;
  }
  auto bin           = intervals.begin();
  long double before = 0;
  for (std::size_t i = 1; i < parts; ++i) {
    auto const wanted = total * i / parts;
    while (bin + 1 != intervals.end() && before + bin->weight <= wanted) {
      before += bin->weight;
      ++bin;
    }
    auto const fraction = bin->weight > 0 ? (wanted - before) / bin->weight : 0.L;
    ranks[i - 1]        = std::clamp(
      static_cast<double>(bin->first + (bin->past - bin->first) * fraction),
      bin->first,
      std::min(bin->past, std::nextafter(intervals.back().past, intervals.front().first)));
  }
  return ranks;
}

}  // namespace

sample_all_gather_boundaries::sample_all_gather_boundaries(
  std::shared_ptr<exchange::exchange_service> service,
  exchange::stream_id stream,
  cucascade::memory::memory_space& gpu,
  std::vector<cudf::order> column_order,
  std::vector<cudf::null_order> null_precedence,
  set_exchange_boundaries_fn set_exchange_boundaries,
  std::chrono::milliseconds timeout)
  : _service(std::move(service)),
    _stream(stream),
    _gpu(&gpu),
    _column_order(std::move(column_order)),
    _null_precedence(std::move(null_precedence)),
    _set_exchange_boundaries(std::move(set_exchange_boundaries)),
    _timeout(timeout)
{
}

sample_all_gather_boundaries::~sample_all_gather_boundaries() = default;

void sample_all_gather_boundaries::on_ready(std::function<void()> wake) { _wake = std::move(wake); }

bool sample_all_gather_boundaries::ready() const
{
  std::lock_guard lock{_mutex};
  return _made || (_gather && _gather->complete());
}

bool sample_all_gather_boundaries::holds_gathered_samples() const
{
  std::lock_guard lock{_mutex};
  return _gather != nullptr;
}

void sample_all_gather_boundaries::throw_if_failed() const
{
  std::exception_ptr error;
  {
    std::lock_guard lock{_mutex};
    if (_gather) { error = _gather->error(); }
  }
  if (error) { std::rethrow_exception(error); }
}

std::size_t sample_all_gather_boundaries::make_peak_bytes() const
{
  std::lock_guard lock{_mutex};
  // A failed gather allocates nothing: make() rethrows its error.
  if (!_gather || _gather->error()) { return 0; }
  auto const held = _gather->held();
  // A summary that landed off the GPU is copied to it on the converter's stream. Where
  // reservations are tracked per stream that copy is charged outside this task's, so reserving
  // for it would take the room the copy needs.
  auto const copied = reserves_per_stream(*_gpu) ? std::size_t{0} : held.off_gpu_bytes;
  // One summary is the global sample as it stands. Several are merged into a copy of them all.
  auto const merged = held.tables > 1 ? held.bytes : std::size_t{0};
  // The exchange's world - 1 boundaries are rows of the sample: all of it at most, and a row
  // more than once when it has fewer rows than that.
  auto const boundaries = static_cast<std::size_t>(_service->world_size()) - 1;
  auto const repeats    = held.rows == 0 ? boundaries : (boundaries + held.rows - 1) / held.rows;
  auto const exchange   = memory::saturating_mul(held.bytes, repeats);
  std::size_t own       = _num_parts > 1 ? held.bytes : 0;
  if (_split_equal_keys) {
    // Its boundaries' keys are rows of the sample, each held once however many boundaries share
    // it: all of the sample at most, with an index and both search positions for each row.
    auto const counts = count_ranges(_gather->input_estimates(), held.rows);
    auto const parts  = std::max(counts.own, counts.max_received);
    own               = parts > 1 ? memory::saturating_add(
                        held.bytes, std::min(parts - 1, held.rows) * 3 * sizeof(cudf::size_type))
                                  : 0;
    if (counts.max_received > 1 && held.tables > 1) {
      // Both search positions for each sampled row in this receiver's slice. Either end may
      // cut a partial row or snap to the start of a singleton key.
      auto const slice = std::min(held.rows, ceil_div(held.rows, boundaries + 1) + 2);
      own              = memory::saturating_add(own, slice * 2 * sizeof(cudf::size_type));
    }
  }
  return memory::saturating_add(memory::saturating_add(copied, merged),
                                memory::saturating_add(exchange, own));
}

sample_all_gather_boundaries::range_counts sample_all_gather_boundaries::count_ranges(
  std::span<exchange::input_estimate const> inputs, std::size_t sample_rows) const
{
  if (!_split_equal_keys) { return {_num_parts, 0, {}}; }
  auto shares    = share_sort_input(inputs, _plan_rows);
  auto const own = size_own_sort_ranges(
    shares, _input, _num_parts, _target_range_bytes, sample_rows, _service->world_size());
  merge_load all;
  long double possible_unread = 0;
  for (std::size_t sender = 0; sender < inputs.size(); ++sender) {
    auto const load = sender_load(inputs[sender], shares, sender, _target_range_bytes);
    all.add(load, 1);
    possible_unread += load.unread_rows;
  }
  if (std::max({all.local_rows, all.observed_rows + all.unread_rows, all.expected_bytes}) <= 1) {
    return {own, 1, std::move(shares)};
  }
  // Before seeing the keys, allow each sender to occupy a different part of this worker's
  // range. This bounds the pointwise loads and the caps used by partition_ranks().
  auto const byte_cap = std::max<std::size_t>(2, sample_rows / _service->world_size());
  auto upper          = all.local_rows;
  upper += additional_load(upper, all.local_bytes, byte_cap);
  auto const planner_limit = upper + max_estimated_sort_ranges;
  upper += additional_load(upper, possible_unread, planner_limit);
  upper += additional_load(
    upper, all.expected_bytes - all.local_bytes, std::min<long double>(byte_cap, planner_limit));
  return {own, range_count(upper), std::move(shares)};
}

void sample_all_gather_boundaries::share(request const& request, ::cuda::stream_ref stream)
{
  auto const& sample_keys = request.sample_keys;
  auto const sample_bytes = request.sample_bytes;
  // The ranges this worker's summary is sized for. The planner's cardinality is cluster-wide:
  // scale it before using it to decide how many sample keys this sender contributes. What the
  // other workers counted is not known yet; make() sizes this worker's ranges once it is.
  //
  // Only a sort that splits equal keys is corrected, here and in make(), because the planner
  // gives this hook no other sort. wrap_order_by() plans every ORDER BY with
  // split_equal_keys::yes. The one sort planned with split_equal_keys::no is the input of a
  // framed window (build_window_sort_exchange()). distribute_plan() refuses its WINDOW parent
  // before it reaches the sort below, and would refuse the sort as well: its ranges are cut on
  // the partition keys, a prefix of its sort keys. A distributed window needs both corrections
  // for its sort before distribute_plan() places it.
  auto summary_parts = request.num_parts;
  if (request.split_equal_keys && has_planner_estimate(request.input)) {
    auto const world = _service->world_size();
    summary_parts    = choose_sort_range_count(
      std::max<std::size_t>(request.input.local.bytes,
                            ceil_div(request.input.planner.bytes, world)),
      std::max<std::size_t>(request.input.local.rows, ceil_div(request.input.planner.rows, world)),
      request.target_range_bytes,
      sample_keys.num_rows());
  }
  auto& gpu     = *_gpu;
  auto const mr = gpu.get_default_allocator();
  {
    std::lock_guard lock{_mutex};
    // A retry of a task whose summary went out.
    if (_gather || _made) { return; }
    // The peers may hold part of what a failed send left: another would not match it.
    if (_share_entered) {
      throw sirius::internal_exception("[sort_sample] the boundary all-gather cannot run again");
    }
  }

  // This worker's summary: evenly spaced rows of its sample, enough to give each of summary_parts
  // partitions summary_rows_per_partition rows of the global sample in this worker's range. Fewer
  // when the sample fell short of sort_sample_bytes, so a worker with little input has little say
  // in where the ranges fall. Not the local sample alone: it describes the rows this worker sends,
  // not the ones it receives.
  std::shared_ptr<::cucascade::data_batch> summary;
  if (auto const rows = sample_keys.num_rows(); rows > 0) {
    auto const full =
      std::max(distributed_summary_rows, summary_rows_per_partition * summary_parts);
    auto const say  = request.target_sample_bytes == 0
                        ? 1.0
                        : std::min(1.0,
                                  static_cast<double>(sample_bytes) /
                                    static_cast<double>(request.target_sample_bytes));
    auto const take = std::clamp<std::size_t>(
      static_cast<std::size_t>(say * static_cast<double>(full)), 1, static_cast<std::size_t>(rows));
    std::vector<int32_t> indices(take);
    for (std::size_t i = 0; i < take; ++i) {
      indices[i] = static_cast<int32_t>(i * static_cast<std::size_t>(rows) / take);
    }
    auto const column = sirius_physical_sort_sample::index_column(indices, stream, mr);
    summary           = make_data_batch(
      cudf::gather(sample_keys, column->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr),
      gpu,
      stream,
      request.telemetry);
  }
  // The task that makes the boundaries reads this summary on another stream, and the caller
  // frees the key rows it was taken from: it is written before either.
  CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));

  {
    std::lock_guard lock{_mutex};
    _num_parts          = request.num_parts;
    _input              = request.split_equal_keys ? request.input : exchange::input_estimate{};
    _plan_rows          = request.split_equal_keys ? request.plan_rows : 0;
    _split_equal_keys   = request.split_equal_keys;
    _target_range_bytes = request.target_range_bytes;
    _telemetry          = request.telemetry;
    _share_entered      = true;
  }
  // Not under _mutex: summaries that are already here complete the gather while it is made, and
  // _wake may ask ready(). The caller looks at ready() again once this has returned.
  auto gather = std::make_unique<exchange::pending_all_gather>(
    *_service,
    _stream,
    std::move(summary),
    _wake,
    _timeout,
    request.split_equal_keys ? request.input : exchange::input_estimate{});
  std::lock_guard lock{_mutex};
  _gather = std::move(gather);
}

sort_boundaries sample_all_gather_boundaries::make(::cuda::stream_ref stream)
{
  exchange::pending_all_gather const* gather = nullptr;
  {
    std::lock_guard lock{_mutex};
    // The peers are past this gather: its summaries were released with the boundaries.
    if (_made) {
      throw sirius::internal_exception("[sort_sample] the boundary all-gather cannot run again");
    }
    gather = _gather.get();
  }
  if (gather == nullptr) {
    throw sirius::internal_exception(
      "[sort_sample] boundaries asked for before this worker shared its sample");
  }
  auto const inputs = gather->input_estimates();
  auto const counts = count_ranges(inputs, gather->held().rows);
  // Every worker's summary, merged in worker order: the same global sample on every worker. Only
  // this task resets _gather, so it outlives the lock.
  auto const gathered = gather->tables(*_gpu, stream.get());
  sort_boundaries made;
  try {
    made = boundaries_from(gathered, inputs, counts, _telemetry, stream);
    // The boundaries may be copied straight from a gathered batch: that read ends before the
    // batch is freed.
    CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
  } catch (...) {
    // A summary copied here from host is owned by `gathered` alone and freed on the stream that
    // copied it, so what this task still reads of it on `stream` must end before it unwinds. The
    // failure on its way out is the one to report. The status of this wait is left for the
    // task's own handler, which waits on the stream again and classifies what it finds.
    static_cast<void>(cudaStreamSynchronize(stream.get()));
    throw;
  }
  std::unique_ptr<exchange::pending_all_gather> released;
  {
    std::lock_guard lock{_mutex};
    released = std::move(_gather);
    _made    = true;
  }
  return made;
}

std::vector<double> sample_all_gather_boundaries::weighted_ranks(
  std::span<cudf::table_view const> summaries,
  cudf::table_view global,
  std::span<exchange::input_estimate const> inputs,
  range_counts const& counts,
  double first,
  double past,
  ::cuda::stream_ref stream,
  bool& can_snap) const
{
  auto const begin  = static_cast<cudf::size_type>(first);
  auto const end    = static_cast<cudf::size_type>(std::ceil(past));
  auto const sample = cudf::slice(global, {begin, end}, stream).front();
  auto const single = std::count_if(summaries.begin(), summaries.end(), [](auto const& keys) {
                        return keys.num_rows() > 0;
                      }) == 1;
  auto const bins   = single ? 1 : sample.num_rows();
  std::vector<weighted_interval> intervals;
  intervals.reserve(bins);
  std::vector<cudf::size_type> copies(bins);
  for (int i = 0; i < bins; ++i) {
    intervals.push_back(
      {std::max<double>(first, begin + i), single ? past : std::min<double>(past, begin + i + 1)});
  }
  merge_load unknown;
  for (std::size_t sender = 0; sender < inputs.size(); ++sender) {
    auto const load  = sender_load(inputs[sender], counts.shares, sender, _target_range_bytes);
    auto const& keys = summaries[sender];
    if (keys.num_rows() == 0) {
      unknown.add(load, 1);
      continue;
    }
    if (single) {
      // Every sample row represents the same fraction of this sender.
      intervals.front().load.add(load, 1.L / keys.num_rows());
      copies.front() = 1;
      continue;
    }
    auto const runs = sirius_physical_sort_sample::equal_key_runs(
      keys, sample, _column_order, _null_precedence, stream, _gpu->get_default_allocator());
    for (int i = 0; i < bins; ++i) {
      auto const equal = runs[i].past - runs[i].first;
      copies[i] += equal;
      intervals[i].load.add(load, static_cast<long double>(equal) / keys.num_rows());
    }
  }
  for (int i = 0; i < bins; ++i) {
    auto& bin = intervals[i];
    // All occurrences of one key share its pooled mass. Exchange cuts can route just a
    // fraction of that key here, even when the summary holds only one occurrence.
    auto const width = bin.past - bin.first;
    merge_load clipped;
    clipped.add(bin.load, static_cast<long double>(width) / copies[i]);
    clipped.add(unknown, width / (past - first));
    bin.load = clipped;
  }
  auto const byte_cap = std::max<std::size_t>(2, global.num_rows() / _service->world_size());
  return partition_ranks(intervals, counts.own, byte_cap, can_snap);
}

sort_boundaries sample_all_gather_boundaries::boundaries_from(
  std::vector<std::shared_ptr<::cucascade::data_batch>> const& gathered,
  std::span<exchange::input_estimate const> inputs,
  range_counts const& counts,
  telemetry::batch_telemetry_info const& telemetry,
  ::cuda::stream_ref stream)
{
  auto const& column_order    = _column_order;
  auto const& null_precedence = _null_precedence;
  auto& gpu                   = *_gpu;
  auto const mr               = gpu.get_default_allocator();
  auto const world            = _service->world_size();
  auto const worker           = _service->worker();

  std::vector<::cucascade::read_only_data_batch> parts;
  std::vector<cudf::table_view> sender_keys;
  for (auto const& g : gathered) {
    if (g) { parts.push_back(g->to_read_only()); }
    if (counts.max_received > 1) {
      sender_keys.push_back(g ? get_cudf_table_view(parts.back()) : cudf::table_view{});
    }
  }
  if (parts.empty()) { return {}; }
  std::vector<int> keys(column_order.size());
  std::iota(keys.begin(), keys.end(), 0);
  std::shared_ptr<::cucascade::data_batch> merged;
  if (parts.size() > 1) {
    merged = gpu_merge_impl::merge_order_by(
      parts, keys, column_order, null_precedence, stream, gpu, telemetry);
  }
  auto const global =
    merged ? get_cudf_table_view(merged->to_read_only()) : get_cudf_table_view(parts.front());
  auto const total = global.num_rows();

  // The range exchange's world - 1 boundaries, evenly spaced over the global sample.
  cudf::size_type lo = 0;
  cudf::size_type hi = total;
  // With the split, this worker's range of the global sample in rows: either end may lie inside
  // a row.
  double first = 0;
  auto past    = static_cast<double>(total);

  if (world > 1) {
    std::shared_ptr<cudf::table const> exchange_boundaries =
      sirius_physical_sort_sample::evenly_spaced(global, 0, total, world, stream, mr);
    std::vector<double> exchange_fractions;
    std::vector<cudf::size_type> at(world - 1);
    if (_split_equal_keys) {
      // The exchange cuts at each boundary's rank in the global sample, i * total / world, which
      // may lie inside the rows equal to the boundary and inside one row of them. With fewer
      // sample rows than workers several boundaries are one row, and their ranks tell them apart.
      // Each worker's range of the global sample is then its equal share of it.
      auto const runs = sirius_physical_sort_sample::equal_key_runs(
        global, exchange_boundaries->view(), column_order, null_precedence, stream, mr);
      auto const rows = static_cast<std::size_t>(total);
      bool const fine = rows >= fine_rows_per_range * world;
      std::vector<double> cuts(world - 1);
      exchange_fractions.resize(world - 1);
      for (std::size_t i = 1; i < world; ++i) {
        // i * total / world: the row it lies in, and how far into that row.
        auto const rank = static_cast<double>(rows * i / world) +
                          static_cast<double>(rows * i % world) / static_cast<double>(world);
        auto const cut = place_cut(rank, runs[i - 1], 0.0, static_cast<double>(total), fine);
        exchange_fractions[i - 1] = cut.fraction;
        cuts[i - 1]               = cut.rank;
        at[i - 1]                 = static_cast<cudf::size_type>(cut.rank);
      }
      if (worker > 0) { first = cuts[worker - 1]; }
      if (worker + 1 < world) { past = cuts[worker]; }
    } else {
      // This worker's range of the global sample: from the first row not below its lower boundary
      // to the first not below its upper one, as the exchange routes rows.
      auto const starts = cudf::lower_bound(
        global, exchange_boundaries->view(), column_order, null_precedence, stream, mr);
      CUDF_CUDA_TRY(cudaMemcpyAsync(at.data(),
                                    starts->view().data<cudf::size_type>(),
                                    at.size() * sizeof(cudf::size_type),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
      CUDF_CUDA_TRY(cudaStreamSynchronize(stream.get()));
    }
    if (worker > 0) { lo = at[worker - 1]; }
    if (worker + 1 < world) { hi = at[worker]; }
    _set_exchange_boundaries(std::move(exchange_boundaries), std::move(exchange_fractions));
  }

  // This worker's partition boundaries, from the part of the global sample inside its range.
  // With the split a boundary can lie inside a sample row, so the rows of the sample in this
  // worker's range do not limit its ranges.
  std::vector<double> ranks;
  bool const weighted = !sender_keys.empty();
  bool can_snap       = true;
  if (weighted) {
    ranks = weighted_ranks(sender_keys, global, inputs, counts, first, past, stream, can_snap);
  }
  auto const num_parts = weighted ? ranks.size() + 1 : counts.own;
  auto const parts_here =
    _split_equal_keys ? num_parts
                      : std::min<std::size_t>(num_parts, std::max<cudf::size_type>(1, hi - lo));
  if (parts_here <= 1) { return {}; }
  if (!_split_equal_keys) {
    return {parts_here,
            sirius_physical_sort_sample::evenly_spaced(global, lo, hi - lo, parts_here, stream, mr),
            {}};
  }
  // With the split the range may start and end inside a row, of which only that part stands for
  // rows the exchange sends here. Each boundary fraction is relative to the equal keys
  // inside the receiver's interval. A weighted cut may split even a single sampled key.
  ranks.resize(parts_here - 1);
  // The rows of the global sample that are boundary keys, each once, and which of them every
  // boundary's key is. With more ranges than sample rows in this worker's range, several
  // boundaries cut one row's key at different fractions. The ranks rise, so those are neighbours.
  std::vector<int32_t> picked;
  std::vector<cudf::size_type> key_of(parts_here - 1);
  for (std::size_t j = 1; j < parts_here; ++j) {
    if (!weighted) { ranks[j - 1] = first + (past - first) * static_cast<double>(j) / parts_here; }
    auto const row = std::min(static_cast<int32_t>(ranks[j - 1]), total - 1);
    if (picked.empty() || picked.back() != row) { picked.push_back(row); }
    key_of[j - 1] = static_cast<cudf::size_type>(picked.size() - 1);
  }
  auto const rows = sirius_physical_sort_sample::index_column(picked, stream, mr);
  auto boundaries =
    cudf::gather(global, rows->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
  auto const runs = sirius_physical_sort_sample::equal_key_runs(
    global, boundaries->view(), column_order, null_precedence, stream, mr);
  bool const fine =
    can_snap && past - first >= static_cast<double>(fine_rows_per_range * parts_here);
  std::vector<double> fractions(parts_here - 1);
  for (std::size_t j = 1; j < parts_here; ++j) {
    fractions[j - 1] =
      place_cut(ranks[j - 1], runs[static_cast<std::size_t>(key_of[j - 1])], first, past, fine)
        .fraction;
  }
  // One row for each boundary needs no index.
  if (picked.size() == key_of.size()) { key_of.clear(); }
  return {parts_here, std::move(boundaries), std::move(fractions), std::move(key_of)};
}

}  // namespace sirius::op
