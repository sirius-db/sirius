// SPDX-License-Identifier: Apache-2.0
#include "api/simpatico_codegen.hpp"

#include "codegen/plan/plan_interpreter.hpp"
#include "codegen/plan/representation.hpp"
#include "codegen/plan/validity.hpp"
#include "codegen/selection/decompression_pushdown_policy.hpp"
#include "codegen/selection/selection.hpp"
#include "codegen/util/cuda_check.hpp"
#include "codegen/util/nvtx.hpp"
#include "codegen/util/stream_pool.hpp"
#include "decode/decode_session.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/utilities/stream_pool.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#ifndef SIMPATICO_USE_CUCASCADE_STREAM_POOL
#include <map>
#include <mutex>
#endif
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace simpatico {

namespace {

// ── Internal helpers for the public compress/decompress API ───────────────────
// (Formerly compress_internals.hpp; this TU is the only consumer.)

class plan_error : public std::runtime_error {
 public:
  explicit plan_error(std::string const& msg) : std::runtime_error(msg) {}
};

std::string trim_plan_block(std::string s)
{
  while (!s.empty() &&
         (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '\t'))
    s.pop_back();
  size_t start = 0;
  while (start < s.size() && (s[start] == ' ' || s[start] == '\t'))
    ++start;
  return s.substr(start);
}

// Split a multi-column DSL string on "---" separators, skipping blank lines
// and comment lines (beginning with '#'). Each returned block is trimmed.
std::vector<std::string> split_plan_dsl_impl(std::string_view plan_dsl)
{
  std::vector<std::string> plans;
  std::string current;
  size_t i = 0;
  while (i < plan_dsl.size()) {
    size_t line_end = plan_dsl.find('\n', i);
    if (line_end == std::string_view::npos) line_end = plan_dsl.size();
    std::string_view line = plan_dsl.substr(i, line_end - i);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);

    std::string_view trimmed = line;
    while (!trimmed.empty() && trimmed.front() == ' ')
      trimmed.remove_prefix(1);
    while (!trimmed.empty() && trimmed.back() == ' ')
      trimmed.remove_suffix(1);

    if (trimmed == "---") {
      auto block = trim_plan_block(current);
      if (!block.empty()) plans.push_back(std::move(block));
      current.clear();
    } else if (!trimmed.empty() && trimmed.front() != '#') {
      current.append(trimmed);
      current.push_back('\n');
    }
    i = (line_end == plan_dsl.size()) ? plan_dsl.size() : line_end + 1;
  }
  auto block = trim_plan_block(current);
  if (!block.empty()) plans.push_back(std::move(block));
  return plans;
}

void validate_plan_count(size_t plan_count, int table_columns)
{
  if (plan_count != static_cast<size_t>(table_columns)) {
    throw plan_error("plan count (" + std::to_string(plan_count) +
                     ") does not match table.num_columns() (" + std::to_string(table_columns) +
                     ")");
  }
}

void validate_column_names(std::vector<std::string> const& column_names, size_t num_columns)
{
  if (!column_names.empty() && column_names.size() != num_columns) {
    throw plan_error("column_names size (" + std::to_string(column_names.size()) +
                     ") does not match num_columns (" + std::to_string(num_columns) + ")");
  }
}

#ifndef SIMPATICO_USE_CUCASCADE_STREAM_POOL
// Process-lifetime cache of CUDA streams for the internal `int column_threads`
// overloads. These overloads have no caller-owned pool, yet the objects they
// return (a cudf::table, or a compressed_table whose leaf buffers live in cudf
// columns) record the stream they were built on for their eventual async free.
// If that stream were a per-call stream_pool destroyed on return, freeing the
// result later would deallocate on a dangling stream handle — a use-after-free
// with an async memory resource. Leasing from a cache that NEVER destroys its
// streams keeps every recorded handle valid for the process lifetime, so the
// result is safe to free by any stream (including the RMM default) with no
// external rebinding. Streams are recycled between calls, so this also avoids
// per-call stream create/destroy churn.
// CUDA streams are device-bound, so recycled streams are keyed by device.
class stream_cache {
 public:
  // The caller must have `device` current when new streams are created.
  std::vector<cudaStream_t> checkout(int device, size_t n)
  {
    std::vector<cudaStream_t> out;
    out.reserve(n);
    std::lock_guard<std::mutex> lock(mu_);
    auto& free_list = free_[device];
    while (out.size() < n && !free_list.empty()) {
      out.push_back(free_list.back());
      free_list.pop_back();
    }
    while (out.size() < n) {
      cudaStream_t s{};
      if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) break;
      out.push_back(s);
    }
    return out;
  }

  // Return streams to the same device list they were checked out from.
  void check_in(int device, std::vector<cudaStream_t>& streams)
  {
    std::lock_guard<std::mutex> lock(mu_);
    auto& free_list = free_[device];
    free_list.insert(free_list.end(), streams.begin(), streams.end());
    streams.clear();
  }

 private:
  std::mutex mu_;
  std::map<int, std::vector<cudaStream_t>> free_;
};

stream_cache& global_stream_cache()
{
  static stream_cache cache;
  return cache;
}

#endif

// RAII lease of max(1, column_threads) streams for an internal-parallel call.
// Both backends keep stream owners alive after the call so returned buffers
// can safely use their recorded allocation streams for asynchronous frees.
// Concurrent leases get disjoint streams, so sync_all only touches this call's
// streams. Capture the device for the standalone cache's checkout/check-in.
struct leased_pool {
  stream_pool pool;
  int device = 0;

  explicit leased_pool(int column_threads)
  {
    if (cudaGetDevice(&device) != cudaSuccess)
      throw plan_error("failed to query the current device for the internal stream lease");

#ifdef SIMPATICO_USE_CUCASCADE_STREAM_POOL
    if (!pool.init(static_cast<size_t>(std::max(1, column_threads))))
      throw plan_error("failed to lease internal streams");
#else
    pool.streams =
      global_stream_cache().checkout(device, static_cast<size_t>(std::max(1, column_threads)));

    if (pool.streams.empty()) throw plan_error("failed to lease internal streams");
#endif
  }

  ~leased_pool()
  {
    // Completed compression/decode scopes already surfaced asynchronous errors.
    // A lease destructor cannot throw.
#ifndef SIMPATICO_USE_CUCASCADE_STREAM_POOL
    (void)pool.sync_all();
    global_stream_cache().check_in(
      device, pool.streams);  // leaves pool.streams empty; ~stream_pool is a no-op
#endif
  }

  leased_pool(const leased_pool&)            = delete;
  leased_pool& operator=(const leased_pool&) = delete;
};

// Submit `body(i, stream)` for every index in [0, n_items) across the pool
// streams from the calling thread (round-robin), then synchronise all streams.
// No worker threads are spawned: CUDA stream submission is asynchronous, so
// the GPU can overlap column work across pool streams while the CPU submits
// serially. All allocations happen on the calling thread, keeping
// cuCascade's per-thread memory-reservation accounting correct.
template <typename Body>
void run_column_workers(size_t n_items, stream_pool& pool, Body&& body)
{
  size_t const n_streams = pool.streams.size();
  if (n_streams == 0) throw plan_error("stream_pool has no streams");
  std::exception_ptr first_exception;
  for (size_t i = 0; i < n_items; ++i) {
    ::cuda::stream_ref s{pool.streams[i % n_streams]};
    try {
      body(i, s);
    } catch (...) {
      if (!first_exception) first_exception = std::current_exception();
      break;
    }
  }
  cudaError_t sync_err = pool.sync_all();
  if (first_exception) std::rethrow_exception(first_exception);
  if (sync_err != cudaSuccess) {
    throw plan_error(std::string("column worker stream sync failed: ") +
                     cudaGetErrorString(sync_err));
  }
}

compressed_table compress_columns_parallel(cudf::table_view table,
                                           std::vector<std::string> const& plans,
                                           stream_pool& pool,
                                           ::cuda::mr::device_resource_ref mr,
                                           std::vector<std::string> const& column_names)
{
  compressed_table out;
  out.columns.resize(plans.size());
  run_column_workers(plans.size(), pool, [&](size_t i, ::cuda::stream_ref stream) {
    std::string err;
    auto plan_tree =
      compress_column(table.column(static_cast<cudf::size_type>(i)), plans[i], stream, mr, &err);
    if (!plan_tree) throw plan_error(err.empty() ? "compress failed" : err);
    compressed_column col;
    col.dtype     = table.column(static_cast<cudf::size_type>(i)).type();
    col.num_rows  = table.num_rows();
    col.plan_tree = std::move(plan_tree);
    if (!column_names.empty()) col.name = column_names[i];
    out.columns[i] = std::move(col);
  });
  return out;
}

// Every table facade submits the same typed requests to one session. Streams and the explicit
// allocator are borrowed by the session.
bool wants_dictionary_output(std::span<const std::optional<cudf::data_type>> output_types,
                             std::size_t slot)
{
  return slot < output_types.size() && output_types[slot].has_value() &&
         output_types[slot]->id() == cudf::type_id::DICTIONARY32;
}

std::unique_ptr<cudf::table> decode_table_columns(
  compressed_table const& table,
  std::span<std::size_t const> selected,
  std::span<decode_predicate const> predicates,
  std::span<const ::cuda::stream_ref> streams,
  ::cuda::mr::device_resource_ref mr,
  std::span<const std::optional<cudf::data_type>> output_types = {})
{
  for (auto index : selected) {
    if (index >= table.columns.size()) throw plan_error("selected column index out of range");
    if (!table.columns[index].plan_tree) throw plan_error("decompress: column missing plan tree");
  }
  decode_session session{streams, mr};
  for (std::size_t i = 0; i < selected.size(); ++i) {
    auto const& column = table.columns[selected[i]];
    column_decode_request request{
      std::cref(*column.plan_tree),
      value_result{column.dtype, wants_dictionary_output(output_types, i)},
      {}};
    if (!predicates.empty() && predicates[i].active()) {
      request.result = predicate_result{predicates[i], {}};
    }
    session.append(std::move(request));
  }
  return std::make_unique<cudf::table>(session.finish());
}

// decode_table_columns, except that a slot whose @p kept entry holds a column takes it instead of
// decoding. A kept column holds the walk's null-free values, owned by its lane in @p kept_lanes
// and completed; its validity is attached here.
std::unique_ptr<cudf::table> decode_table_columns_keeping(
  compressed_table const& table,
  std::span<std::size_t const> selected,
  std::span<decode_predicate const> predicates,
  std::vector<std::unique_ptr<cudf::column>>& kept,
  std::span<::cuda::stream_ref const> kept_lanes,
  std::span<const ::cuda::stream_ref> streams,
  ::cuda::mr::device_resource_ref mr,
  std::span<const std::optional<cudf::data_type>> output_types)
{
  auto const takes_kept = [&](std::size_t i) {
    return kept[i] != nullptr && (predicates.empty() || !predicates[i].active());
  };
  std::vector<std::size_t> rest;
  std::vector<decode_predicate> rest_predicates;
  std::vector<std::optional<cudf::data_type>> rest_types;
  for (std::size_t i = 0; i < selected.size(); ++i) {
    if (takes_kept(i)) continue;
    rest.push_back(selected[i]);
    if (!predicates.empty()) rest_predicates.push_back(predicates[i]);
    // The scan supplies types for its delivered prefix only; trailing filter-only columns have
    // none.
    if (!output_types.empty())
      rest_types.push_back(i < output_types.size() ? output_types[i] : std::nullopt);
  }
  std::vector<std::unique_ptr<cudf::column>> decoded;
  if (!rest.empty()) {
    decoded =
      decode_table_columns(table, rest, rest_predicates, streams, mr, rest_types)->release();
  }
  std::vector<std::unique_ptr<cudf::column>> columns(selected.size());
  std::vector<::cuda::stream_ref> lanes;
  std::size_t next = 0;
  for (std::size_t i = 0; i < selected.size(); ++i) {
    if (!takes_kept(i)) {
      columns[i] = std::move(decoded[next++]);
      continue;
    }
    attach_validity(*kept[i], table.columns[selected[i]].plan_tree->validity, kept_lanes[i], mr);
    columns[i] = std::move(kept[i]);
    lanes.push_back(kept_lanes[i]);
  }
  throw_if_cuda_error(synchronize_distinct(lanes), "decompress: kept key validity");
  return std::make_unique<cudf::table>(std::move(columns));
}

std::vector<std::size_t> all_columns(compressed_table const& table)
{
  std::vector<std::size_t> selected(table.num_columns());
  std::iota(selected.begin(), selected.end(), std::size_t{0});
  return selected;
}

// ── Filtering while decoding (query policy enable_fused_scan_filter) ────────
//
// Two waves inside one converter call:
//   wave 1: ballot the filter columns into mask words, round-robin on the pool
//           streams; stream 0 waits on the others (events, no host sync),
//           AND-combines, counts (per-chunk popcount + CUB scan -> chunk_offsets)
//           and D2H's the survivor count — the one added host sync, and it
//           gates wave-2 allocations. Membership probes run after the combine
//           and before the count, one at a time on stream 0, each given the
//           running combined mask as its prior; with no range, BOOL8, or
//           keep-mask source, the first probe is a wave-1 source instead.
//   wave 2: compactable columns decode straight to survivor width; the rest
//           decode full width and gather to survivor rows on their own
//           streams, in parallel, each waiting first for the gather map
//           (mask -> int32 row indices) built once on stream 0.
// Semantic preconditions and selectivity policy may decline to ordinary decode.
// Execution failures propagate after checked cleanup, preserving engine OOM recovery.
//
// Enable policy, in two stages:
//   Statically, before any device work: a column asking for a compacted route
//           must probe as that route; `full` is admitted for anything, with its
//           economics deferred below. Range-filter sources are exempt and
//           forced to bitpack_mask.
//   Dynamically, once the survivor count is known — both regimes report
//           declined_unselective, so the caller can remember it for the scan:
//           - any `full` output: proceed iff survivors/rows <= TIERB_MAX_SEL
//             (0.10), or <= MAX_SEL (0.35) when a dict_codes output is present;
//           - otherwise: give compaction up above MAX_SEL (0.35), unless a
//             dict_codes output is present (that gather wins at every
//             selectivity).
//           Giving up = masks dropped, ordinary decode, batch not row-filtered.

// The index walk is reachable from here (its launcher and the
// decode_selection.prefer_index_decode routing are both live). Effective kill
// switch: set fused_scan_index_walk_max_selectivity to a tiny value (the setting
// requires > 0).

// Both waves submit typed session requests through the same plan interpreter.
// probe_column describes row-route semantics, never asynchronous eligibility.

// A semantic precondition or completed selectivity decision may decline this
// optimization. Execution failures drain the phase and propagate unchanged;
// allocation, compilation, and device errors never become ordinary-decode retries.
// A decline after wave 1 leaves in @p kept_keys, by slot, the key columns wave 1 decoded for
// `full` outputs, with their lanes in @p kept_lanes, for decode_table_columns_keeping.
std::optional<std::vector<std::unique_ptr<cudf::column>>> try_decompress_fused(
  compressed_table const& table,
  std::span<const std::size_t> selected,
  sirius::codegen::scan_filter_request const& request,
  sirius::codegen::scan_filter_result& result,
  std::span<const ::cuda::stream_ref> streams,
  ::cuda::mr::device_resource_ref mr,
  std::vector<std::unique_ptr<cudf::column>>& kept_keys,
  std::vector<::cuda::stream_ref>& kept_lanes)
{
  namespace sc = sirius::codegen;

  // Preconditions — all checked before touching the device. A refusal is a
  // normal-path decision (the caller runs the unfiltered decode, byte-identical
  // to what it would have run anyway), not an error; the reason line only
  // appears when fused_scan_diagnostics is enabled.
  //
  // Most of these are structural — index bounds, arity, chunk geometry, the
  // source cap — and protect the kernels from a request that would fault or
  // address outside a packed region.
  //
  // The four that call probe_column are different in kind and worth keeping
  // deliberately. The caller narrows its request with the SAME probe before
  // sending it, so these cannot disagree with it; they are assertions on the
  // boundary, not a second opinion. They stay because the failure they catch is
  // a WRONG MASK rather than a crash — render a range ballot over a plan that
  // is not bitpack-rooted and it reads the wrong bits and silently drops the
  // wrong rows — and because the caller's guarantee holds only through a chain
  // of reasoning across several files (a request reaches us only via
  // decompression_pushdown_scan::for_chunk, whose narrowing is what makes the claim true).
  // They are host-side plan-tree walks, once per batch, against device work
  // measured in milliseconds.
  auto refuse = [&request](char const* why) {
    if (request.fused_scan.diagnostics)
      std::fprintf(stderr, "simpatico: filtered decode refused: %s\n", why);
    return std::nullopt;
  };
  size_t const k_range = request.filters.size();
  if (!request.enable_fused_scan_filter) return refuse("query policy disabled");
  size_t const k_bool8 = request.bool8_filters.size();
  // Membership cap (drop-tail, sound — see max_membership_sources).
  size_t const k_member =
    std::min(request.membership_filters.size(), request.fused_scan.max_membership_sources);
  size_t const k_total     = k_range + k_bool8 + k_member;
  result.source_generation = request.source_generation;  // echoed on every outcome
  if (k_member < request.membership_filters.size() && request.fused_scan.diagnostics) {
    std::fprintf(stderr,
                 "simpatico: filtered decode membership sources capped %zu -> %zu "
                 "(fused_scan_max_membership_sources)\n",
                 request.membership_filters.size(),
                 k_member);
  }
  if (k_total == 0) return refuse("no mask directives (no range/bool8/membership)");
  // The keep mask is a combine source, never a directive: with no real filter the
  // survivor rate is just the visible-row fraction, so compaction cannot pay off.
  bool const has_keep_mask = request.keep_mask_words != nullptr;
  if (k_total + (has_keep_mask ? 1 : 0) > 8) return refuse("more than 8 mask sources");
  if (request.routes.size() != selected.size())
    return refuse("request.routes not parallel to selected");
  std::size_t const delivered = request.delivered_prefix.value_or(selected.size());
  if (delivered == 0 || delivered > selected.size())
    return refuse("delivered_prefix outside [1, selected.size()]");
  if (streams.empty()) return refuse("no streams supplied");
  int64_t const num_rows = table.num_rows();
  if (num_rows <= 0) return refuse("num_rows <= 0");
  if (num_rows > std::numeric_limits<std::int32_t>::max())
    return refuse("num_rows > INT32_MAX (int32 row indices)");
  if (has_keep_mask && request.keep_mask_rows != num_rows)
    return refuse("keep mask row count != batch rows (positional mask misaligned)");
  for (auto const idx : selected) {
    if (idx >= table.columns.size()) return refuse("selected column index out of range");
    auto const& col = table.columns[idx];
    if (!col.plan_tree || col.num_rows != num_rows)
      return refuse("selected column missing plan_tree or row-count mismatch");
  }
  for (auto const& f : request.filters) {
    if (f.column >= selected.size()) return refuse("filter directive column out of range");
    if (f.pred.lo > f.pred.hi) return refuse("empty predicate range (lo > hi)");
    // can_produce_mask, not merely "decodes compacted": a dictionary column
    // decodes compacted but cannot ballot a numeric range, and one arriving as
    // a range source would be a latent wrong-mask gate.
    if (!probe_column(*table.columns[selected[f.column]].plan_tree).can_produce_mask())
      return refuse("filter column plan is not a bitpack-rooted range source");
  }
  for (auto const& b : request.bool8_filters) {
    if (b.column >= selected.size()) return refuse("bool8 directive column out of range");
    if (b.equals_any.empty()) return refuse("bool8 directive with empty equals_any");
    // The BOOL8 source rides the shipped dict-code pushdown: dictionary-rooted
    // plans only (the generic fallback would full-decode + compare — no win).
    if (!probe_column(*table.columns[selected[b.column]].plan_tree).can_answer_equality)
      return refuse("bool8 filter column plan not dictionary-rooted");
  }
  for (size_t mi = 0; mi < k_member; ++mi) {  // only the kept (capped) prefix
    auto const& m = request.membership_filters[mi];
    if (m.column >= selected.size()) return refuse("membership directive column out of range");
    if (!m.probe) return refuse("membership directive with an empty probe");
    // No plan-shape constraint: the key column decodes full width in wave 1
    // (any decodable plan) and takes its own tier in wave 2 like any output.
  }

  // A column answered off a dictionary delivers gather(bool8_fullwidth,
  // row_indices) — the compacted BOOL8 answer at the slot, no value decode, no
  // string re-compare downstream. These slots bypass the tier check below
  // (delivery is route-independent) and are EXCLUDED from the `full` selectivity
  // regime (a 1 B/row gather is cheap, not a full decode plus gather).
  std::vector<char> is_bool8_slot(selected.size(), 0);
  std::vector<int> bool8_of_slot(selected.size(), -1);
  for (size_t b = 0; b < k_bool8; ++b) {
    if (is_bool8_slot[request.bool8_filters[b].column])
      return refuse("duplicate bool8 directives on one column");
    is_bool8_slot[request.bool8_filters[b].column] = 1;
    bool8_of_slot[request.bool8_filters[b].column] = static_cast<int>(b);
  }

  // Delivered value outputs whose plan stores validity. Wave 2 decodes their null-free values and
  // the stored bitmask is compacted against the same mask. A BOOL8 answer needs neither: it is
  // gathered from a full-width result that already carries the column's validity.
  std::vector<std::size_t> nullable_outputs;
  for (std::size_t i = 0; i < delivered; ++i) {
    if (!is_bool8_slot[i] && !table.columns[selected[i]].plan_tree->validity.empty())
      nullable_outputs.push_back(i);
  }

  // Static check, zero-cost: a requested compacted route must match the plan's
  // own; `full` is admitted for anything and takes the wave-2 full-decode +
  // survivor-gather path, with its economics enforced once the survivor count
  // is known (a full-width decode plus gather costs about the unfiltered path,
  // so only low-selectivity batches pay off; measured losses at high
  // selectivity: q1 +43.5%, q5 +6.2%). Range-filter source columns are exempt
  // from the check (probed bitpack-rooted above) and forced to bitpack_mask;
  // dictionary-answered sources get no exemption — they carry their own
  // route.
  std::vector<sc::decode_route> routes(request.routes.begin(), request.routes.end());
  for (auto const& f : request.filters)
    routes[f.column] = sc::decode_route::bitpack_mask;
  for (size_t i = 0; i < selected.size(); ++i) {
    if (is_bool8_slot[i]) continue;  // the slot's output is the compacted BOOL8 answer
    // `full` is always available — every plan decodes full width. Any
    // other requested route must be the one this plan
    // supports; one probe answers that, so a route and a capability cannot
    // disagree.
    if (routes[i] == sc::decode_route::full) { continue; }
    if (routes[i] != probe_column(*table.columns[selected[i]].plan_tree).compact_route) {
      return refuse("requested decode route does not match the column's plan shape");
    }
  }

  // Wave 1 decodes a membership key column full width to probe it, the same walk a `full` output
  // runs. The first probe of a delivered `full` slot keeps that column: wave 2 gathers its
  // survivors instead of decoding it again, and a declined batch hands it to the plain decode.
  kept_keys.clear();
  kept_keys.resize(selected.size());
  kept_lanes.assign(selected.size(), streams.front());
  std::vector<char> keeps_keys(k_member, 0);
  {
    std::vector<char> claimed(selected.size(), 0);
    for (size_t m = 0; m < k_member; ++m) {
      auto const slot = request.membership_filters[m].column;
      if (slot >= delivered || is_bool8_slot[slot] || routes[slot] != sc::decode_route::full ||
          claimed[slot] || wants_dictionary_output(request.output_types, slot))
        continue;
      claimed[slot] = 1;
      keeps_keys[m] = 1;
    }
  }

  if (request.fused_scan.diagnostics) {
    std::string line = "simpatico: filtered decode wave-1 sources:";
    for (auto const& f : request.filters) {
      line += " range(col ";
      line += std::to_string(f.column) + " [" + std::to_string(f.pred.lo) + "," +
              std::to_string(f.pred.hi) + "])";
    }
    for (size_t mi = 0; mi < k_member; ++mi) {
      line += " member(col " + std::to_string(request.membership_filters[mi].column) + ")";
    }
    for (auto const& b : request.bool8_filters) {
      line += " bool8(col " + std::to_string(b.column) + " eq#" +
              std::to_string(b.equals_any.size()) + ")";
    }
    if (has_keep_mask) { line += " keep-mask"; }
    line += " rows=" + std::to_string(num_rows);
    std::fprintf(stderr, "%s\n", line.c_str());
  }

  // Declared before the try so the mid-flight catch can synchronize the streams BEFORE these
  // buffers unwind (their stream-ordered frees must not race the combine's cross-stream reads).
  std::vector<rmm::device_buffer> per_filter;
  rmm::device_buffer keep_mask_dev;
  // Full-width BOOL8 per bool8 source, retained for the wave-2 dual-delivery gather on the wave-1
  // lane that allocated it.
  std::vector<std::unique_ptr<cudf::column>> bool8_full(request.bool8_filters.size());
  std::vector<::cuda::stream_ref> bool8_lanes;
  // Probes that declined this chunk and were stood down to the AND identity.
  size_t declined_members = 0;
  auto reset_result       = [&](sc::scan_filter_status status) {
    result                   = sc::scan_filter_result{};
    result.status            = status;
    result.source_generation = request.source_generation;
  };
  try {
    int64_t const nc          = sc::selection_mask::ChunksFor(num_rows);
    int64_t const alloc_words = sc::selection_mask::AllocWordsFor(num_rows);
    auto const mask_bytes     = static_cast<std::size_t>(alloc_words) * sizeof(std::uint32_t);
    ::cuda::stream_ref s0     = streams.front();
    auto const same_stream    = [](::cuda::stream_ref stream) {
      return [stream](::cuda::stream_ref other) { return other.get() == stream.get(); };
    };

    result.num_rows   = num_rows;
    result.mask_words = rmm::device_buffer(mask_bytes, s0, mr);
    result.chunk_offsets =
      rmm::device_buffer(static_cast<std::size_t>(nc + 1) * sizeof(std::uint32_t), s0, mr);
    auto* combined = static_cast<std::uint32_t*>(result.mask_words.data());

    // ── Wave 1: one mask source per request, on the session's lanes in rotation. The first
    // request's lane is s0, so source 0 writes straight into the combined buffer (allocated on s0);
    // later sources write per-filter buffers allocated on the lane their request is assigned. Range
    // conjuncts run the range ballot; equality conjuncts run the BOOL8 pushdown and ballot it.
    per_filter.reserve(k_total > 1 ? k_total - 1 : 0);
    std::vector<std::uint32_t const*> mask_ptrs;
    mask_ptrs.reserve(k_total + 1);  // +1: the optional positional keep mask
    // Lanes other than s0 that produced a source, which the combine on s0 must wait for.
    std::vector<::cuda::stream_ref> producer_lanes;
    decode_session wave1{streams, mr};
    auto next_destination = [&] {
      auto const lane = wave1.next_stream();
      if (lane.get() != s0.get() &&
          std::none_of(producer_lanes.begin(), producer_lanes.end(), [&](::cuda::stream_ref other) {
            return other.get() == lane.get();
          }))
        producer_lanes.emplace_back(lane);
      auto* words =
        mask_ptrs.empty()
          ? combined
          : static_cast<std::uint32_t*>(per_filter.emplace_back(mask_bytes, lane, mr).data());
      mask_ptrs.push_back(words);
      return mask_destination{words, num_rows};
    };

    for (auto const& directive : request.filters) {
      auto const& column = table.columns[selected[directive.column]];
      if (wave1.append(mask_decode_request{
            *column.plan_tree, directive.pred, next_destination()}) != mask_source_status::ACCEPTED)
        throw plan_error("filtered decode: preflighted range source declined");
    }
    for (auto const& directive : request.bool8_filters) {
      auto const& column = table.columns[selected[directive.column]];
      bool8_lanes.push_back(wave1.next_stream());
      wave1.append(column_decode_request{
        std::cref(*column.plan_tree),
        predicate_result{decode_predicate{directive.equals_any}, next_destination()},
        {}});
    }
    // Membership probes run sequentially on s0 after the combine, each given the running mask as
    // its prior, so dead rows skip the set/Bloom lookup. With no static source to prime that prior
    // (a range/bool8 strip or the positional keep mask), the first probe runs here, prior-free, and
    // primes it: probing every row once per filter would cost more than the decode.
    bool const static_prior          = k_range + k_bool8 > 0 || has_keep_mask;
    std::size_t const first_cascaded = static_prior ? 0 : std::min<std::size_t>(k_member, 1);
    bool const sequential_membership = first_cascaded < k_member;
    // Which membership probes ran, by request position, for the measurement.
    std::vector<bool> member_ran(k_member, false);
    for (size_t m = 0; m < first_cascaded; ++m) {
      auto const& directive               = request.membership_filters[m];
      auto const& column                  = table.columns[selected[directive.column]];
      std::unique_ptr<cudf::column>* keys = nullptr;
      if (keeps_keys[m]) {
        keys                         = &kept_keys[directive.column];
        kept_lanes[directive.column] = wave1.next_stream();
      }
      auto const status = wave1.append(
        mask_decode_request{*column.plan_tree,
                            membership_source{directive.probe, column.dtype, nullptr, keys},
                            next_destination()});
      declined_members += status == mask_source_status::DECLINED;
      member_ran[m] = status != mask_source_status::DECLINED;
    }

    // Order the combine on s0 after every other lane that produced a source.
    if (!producer_lanes.empty()) cudf::detail::join_streams(producer_lanes, s0);

    // ── Keep mask, uploaded before the combine so it primes the cascade's prior. No ballot
    // producer zeroes its tail (selection.hpp:52), so the gap between the host words and
    // alloc_words is memset here. Upload on s0 keeps the combine ordered behind it. When no source
    // has written `combined` yet, the keep mask lands there directly.
    if (has_keep_mask) {
      auto const host_words   = static_cast<std::size_t>((num_rows + 31) / 32);
      std::uint32_t* keep_dst = combined;
      if (!mask_ptrs.empty()) {
        keep_mask_dev =
          rmm::device_buffer(static_cast<std::size_t>(alloc_words) * sizeof(std::uint32_t), s0, mr);
        keep_dst = static_cast<std::uint32_t*>(keep_mask_dev.data());
      }
      if (static_cast<int64_t>(host_words) < alloc_words &&
          cudaMemsetAsync(
            keep_dst + host_words,
            0,
            (static_cast<std::size_t>(alloc_words) - host_words) * sizeof(std::uint32_t),
            s0.get()) != cudaSuccess) {
        throw plan_error("fused scan-filter: keep-mask padding memset failed");
      }
      if (cudaMemcpyAsync(keep_dst,
                          request.keep_mask_words,
                          host_words * sizeof(std::uint32_t),
                          cudaMemcpyHostToDevice,
                          s0.get()) != cudaSuccess) {
        throw plan_error("fused scan-filter: keep-mask upload failed");
      }
      mask_ptrs.push_back(keep_dst);
    }

    // ── Counters on s0, copied back by the CNT wave's host sync. With the membership measurement,
    // counter m holds the rows that pass every probe up to m when the first probe primes the
    // cascade, or, behind a static prior, counter 0 holds the cascade's input and counter m + 1
    // the rows that pass every probe up to m. After those, one counter per nullable output holds
    // its valid survivors, which gives its null count.
    bool const measure_members   = request.measure_membership && k_member > 0;
    std::size_t const valid_base = measure_members ? k_member + 1 : 0;
    rmm::device_buffer member_counters;
    std::vector<std::uint32_t> member_counts;
    auto member_counter = [&](std::size_t index) {
      return static_cast<std::uint32_t*>(member_counters.data()) + index;
    };
    if (valid_base + nullable_outputs.size() > 0) {
      member_counts.resize(valid_base + nullable_outputs.size());
      member_counters = rmm::device_buffer(member_counts.size() * sizeof(std::uint32_t), s0, mr);
      throw_if_cuda_error(
        cudaMemsetAsync(member_counters.data(), 0, member_counters.size(), s0.get()),
        "filtered decode: counter reset");
    }
    if (measure_members) {
      for (size_t m = 0; m < first_cascaded; ++m) {
        if (!member_ran[m]) continue;
        sc::count_masked_rows(&mask_ptrs[m], 1, alloc_words, member_counter(m), s0);
      }
    }

    // ── Combine on stream 0.
    if (mask_ptrs.size() > 1) {
      sc::combine_masks_and(
        combined, mask_ptrs.data(), static_cast<int>(mask_ptrs.size()), alloc_words, s0);
    }

    // ── Sequential membership cascade, a single-lane session on s0 behind the combine. Each probe
    // takes `combined` as its prior and its result is ANDed back in, so the next probe sees the
    // tightened mask. A declining probe leaves `combined` untouched, the AND identity. The scratch
    // strip is written and read only on s0, so its stream-ordered free cannot race a reader.
    std::optional<decode_session> cascade;
    if (sequential_membership) {
      std::array<std::uint32_t const*, 1> const cascade_input{combined};
      if (measure_members && static_prior) {
        sc::count_masked_rows(cascade_input.data(), 1, alloc_words, member_counter(0), s0);
      }
      cascade.emplace(std::span{&s0, 1}, mr);
      rmm::device_buffer membership_scratch(mask_bytes, s0, mr);
      auto* member_words = static_cast<std::uint32_t*>(membership_scratch.data());
      std::array<std::uint32_t const*, 2> const and_sources{combined, member_words};
      for (size_t m = first_cascaded; m < k_member; ++m) {
        auto const& directive = request.membership_filters[m];
        auto const& column    = table.columns[selected[directive.column]];
        auto* const keys      = keeps_keys[m] ? &kept_keys[directive.column] : nullptr;
        if (keys != nullptr) kept_lanes[directive.column] = s0;
        if (cascade->append(
              mask_decode_request{*column.plan_tree,
                                  membership_source{directive.probe, column.dtype, combined, keys},
                                  {member_words, num_rows}}) == mask_source_status::DECLINED) {
          ++declined_members;
          continue;
        }
        member_ran[m] = true;
        sc::combine_masks_and(combined, and_sources.data(), 2, alloc_words, s0);
        if (measure_members) {
          sc::count_masked_rows(
            cascade_input.data(), 1, alloc_words, member_counter(static_prior ? m + 1 : m), s0);
        }
      }
    }

    // An all-ones source is the AND identity only while a real source still
    // zeroes the tail bits past num_rows, which CNT and the gather require. If
    // every source declined there is nothing left to filter by anyway, so take
    // the plain decode instead of counting a mask that is all ones. On a cascade
    // primed only by the keep mask, the survivor rate is just the visible-row
    // fraction, which the caller applies itself on the plain path.
    if (declined_members == k_total) {
      // Never count the padded all-ones masks: there is no real source to clear
      // the tail. This is an explicit policy decline after completed work.
      (void)wave1.finish();
      if (cascade) (void)cascade->finish();
      reset_result(sc::scan_filter_status::refused);
      return refuse("every membership source declined");
    }

    if (declined_members > 0 && request.fused_scan.diagnostics) {
      std::fprintf(stderr,
                   "simpatico: %zu of %zu membership probe(s) declined this chunk (rows=%lld); the "
                   "decode carries the rest and the join filters the remainder\n",
                   declined_members,
                   k_member,
                   static_cast<long long>(num_rows));
    }

    // ── CNT on stream 0. run_selection_cnt host-syncs s0 once (the survivor
    // count gates wave-2 allocations); after it returns, every wave-1 kernel,
    // the combine and the cascade have completed, so per_filter teardown is safe.
    sc::selection_mask sel{
      combined, num_rows, -1, static_cast<std::uint32_t*>(result.chunk_offsets.data())};
    for (std::size_t j = 0; j < nullable_outputs.size(); ++j) {
      auto const& validity = table.columns[selected[nullable_outputs[j]]].plan_tree->validity;
      sc::count_valid_survivors(sel, validity.words(), member_counter(valid_base + j), s0);
    }
    sc::run_selection_cnt(sel, s0, mr, {member_counter(0), member_counts});
    // CNT is the genuine host observation. finish also checks external phase work after request
    // submission before publishing the dual-delivery BOOL8 owners.
    bool8_full = wave1.finish();
    if (cascade) (void)cascade->finish();
    result.survivor_count            = sel.survivor_count;
    result.membership_probes_applied = k_member - declined_members;
    if (measure_members && declined_members < k_member) {
      // Each probe saw the rows every earlier probe that ran kept.
      int64_t rows_in           = static_prior ? member_counts[0] : num_rows;
      result.membership_rows_in = rows_in;
      result.membership_probe_rows.resize(request.membership_filters.size());
      for (size_t m = 0; m < k_member; ++m) {
        if (!member_ran[m]) continue;
        int64_t const rows_out          = member_counts[static_prior ? m + 1 : m];
        result.membership_probe_rows[m] = {rows_in, rows_out};
        rows_in                         = rows_out;
      }
      result.membership_rows_out = sel.survivor_count;
    }
    per_filter.clear();
    keep_mask_dev = rmm::device_buffer{};  // combine consumed it; CNT synced s0

    // Selectivity guard, now that the survivor count is known; two regimes:
    //  * `full` outputs present: proceed only at sel <= the full-route threshold
    //    (default 0.10) — a full decode plus gather costs about the unfiltered
    //    path, so only a near-empty survivor set pays for the compacted batch.
    //    A dict_codes output raises that to the 0.35 write-skip threshold: its
    //    survivor-count-independent savings outweigh the full columns' gather,
    //    which giving up would not avoid either, since the scan's filter then
    //    gathers the plain batch (TPC-H q12 at SF1000, 15% surviving, a full
    //    l_orderkey beside a dictionary l_shipmode: 0.49 s -> 0.20 s).
    //  * no `full`: the 0.35 write-skip threshold (the mask walk costs about
    //    the plain decode at sel .5) covering bitpack_mask / delta_mask AND
    //    str_split (whose char-gather savings are dictionary-like in shape but
    //    weak at ~1-char widths — deliberately NOT exempt until measurements
    //    say otherwise), with only a dict_codes output
    //    exempting the batch (it wins 2.1-2.6x at ALL selectivities — the
    //    string-materialization savings are survivor-count-independent).
    // Both regimes explicitly decline after completed wave-1 work, reporting
    // declined_unselective for the rest of this scan/filter generation.
    bool any_dict_gather = false;
    bool any_full        = false;
    for (size_t i = 0; i < routes.size(); ++i) {
      if (is_bool8_slot[i])
        continue;  // dictionary-answered slots: a 1 B/row gather, excluded
                   // from the full-route regime
      any_dict_gather |= routes[i] == sc::decode_route::dict_codes;
      any_full |= routes[i] == sc::decode_route::full;
    }
    double const sel_frac = static_cast<double>(sel.survivor_count) / static_cast<double>(num_rows);
    bool const full_threshold_binds =
      any_full && (!any_dict_gather || request.fused_scan.full_route_max_selectivity >=
                                         request.fused_scan.max_selectivity);
    double const threshold = full_threshold_binds ? request.fused_scan.full_route_max_selectivity
                                                  : request.fused_scan.max_selectivity;
    bool const give_up     = sel_frac > threshold && (any_full || !any_dict_gather);
    if (give_up) {
      char const* setting_name = full_threshold_binds ? "fused_scan_full_route_max_selectivity"
                                                      : "fused_scan_max_selectivity";
      if (request.fused_scan.diagnostics) {
        std::fprintf(stderr,
                     "simpatico: filtered decode gave compaction up: sel=%.4f > %.4f (%s, "
                     "survivors=%lld/%lld)\n",
                     sel_frac,
                     threshold,
                     setting_name,
                     static_cast<long long>(sel.survivor_count),
                     static_cast<long long>(num_rows));
      }
      // The membership measurement stays valid: the probes ran on every row before the decode gave
      // compaction up.
      auto measured = std::move(result);
      reset_result(sc::scan_filter_status::declined_unselective);
      result.membership_probes_applied = measured.membership_probes_applied;
      result.membership_rows_in        = measured.membership_rows_in;
      result.membership_rows_out       = measured.membership_rows_out;
      result.membership_probe_rows     = std::move(measured.membership_probe_rows);
      return std::nullopt;
    }

    // Per-batch enumeration pick for bitpack_mask outputs: walk the survivor
    // index list below the crossover, walk the mask bits above it. delta_mask
    // always walks the mask (the index walk rejects delta roots at render); the
    // dictionary route is unchanged.
    bool any_bitpack_mask = false;
    for (auto const t : routes)
      any_bitpack_mask |= t == sc::decode_route::bitpack_mask;
    bool const index_walk_pick =
      any_bitpack_mask && sel_frac <= request.fused_scan.index_walk_max_selectivity;
    if (request.fused_scan.diagnostics) {
      std::fprintf(stderr,
                   "simpatico: filtered decode row enumeration: %s (sel=%.4f, max=%.4f)\n",
                   index_walk_pick ? "index list" : "mask bits",
                   sel_frac,
                   request.fused_scan.index_walk_max_selectivity);
    }

    // Survivor indices are built on s0 and shared by the delivered columns that consume them.
    result.routes.assign(routes.begin(), routes.begin() + static_cast<std::ptrdiff_t>(delivered));
    bool const needs_survivor_indices =
      std::ranges::any_of(std::views::iota(std::size_t{0}, delivered), [&](std::size_t i) {
        return is_bool8_slot[i] || routes[i] == sc::decode_route::full ||
               (index_walk_pick && routes[i] == sc::decode_route::bitpack_mask);
      });
    bool const indices_needed = needs_survivor_indices && sel.survivor_count > 0;
    cudf::column_view survivor_indices{
      cudf::data_type{cudf::type_id::INT32}, 0, nullptr, nullptr, 0};
    if (indices_needed) {
      result.row_indices = rmm::device_buffer(
        static_cast<std::size_t>(sel.survivor_count) * sizeof(std::int32_t), s0, mr);
      sc::mask_to_row_indices(sel, static_cast<std::int32_t*>(result.row_indices.data()), s0);
      survivor_indices = cudf::column_view{cudf::data_type{cudf::type_id::INT32},
                                           static_cast<cudf::size_type>(sel.survivor_count),
                                           result.row_indices.data(),
                                           nullptr,
                                           0};
    }
    // Order a consuming lane after the indices kernel with one device-side wait; streams are FIFO,
    // so it covers every later launch on that lane.
    std::vector<::cuda::stream_ref> index_lanes{s0};
    auto const wait_for_indices = [&](::cuda::stream_ref lane) {
      if (!indices_needed || std::any_of(index_lanes.begin(), index_lanes.end(), same_stream(lane)))
        return;
      ::cuda::stream_ref const producer{s0};
      cudf::detail::join_streams({&producer, 1}, lane);
      index_lanes.push_back(lane);
    };

    // The survivors' validity of each nullable output, on s0 beside the indices. The decodes below
    // leave their outputs null-free, and these masks are attached once they complete.
    std::vector<::cuda::device_buffer<cudf::bitmask_type>> output_masks;
    std::vector<cudf::size_type> output_null_counts;
    if (sel.survivor_count > 0) {
      auto const survivors = static_cast<cudf::size_type>(sel.survivor_count);
      for (std::size_t j = 0; j < nullable_outputs.size(); ++j) {
        auto const& validity = table.columns[selected[nullable_outputs[j]]].plan_tree->validity;
        auto& mask           = output_masks.emplace_back(
          cudf::create_null_mask(survivors, cudf::mask_state::ALL_NULL, s0, mr));
        sc::compact_validity(sel, validity.words(), mask.data(), s0);
        output_null_counts.push_back(survivors -
                                     static_cast<cudf::size_type>(member_counts[valid_base + j]));
      }
    }

    // Wave 2 decodes only the delivered prefix to survivor rows. Columns past it may have supplied
    // wave-1 filters but need no value decode or gather. Compacted routes decode compacted in the
    // kernel; `full` routes decode full width and gather in the same request, releasing the
    // full-width column on its lane once the gather is queued. A dictionary answer gathers its
    // wave-1 BOOL8 on the lane that allocated it.
    std::vector<std::unique_ptr<cudf::column>> columns(delivered);
    std::vector<std::size_t> decoded_positions;
    decoded_positions.reserve(delivered);
    decode_session wave2{streams, mr};
    for (std::size_t i = 0; i < delivered; ++i) {
      if (is_bool8_slot[i]) {
        auto const slot = static_cast<std::size_t>(bool8_of_slot[i]);
        auto const lane = bool8_lanes[slot];
        wait_for_indices(lane);
        columns[i] = std::move(cudf::gather(cudf::table_view{{bool8_full[slot]->view()}},
                                            survivor_indices,
                                            cudf::out_of_bounds_policy::DONT_CHECK,
                                            lane,
                                            mr)
                                 ->release()
                                 .front());
        if (std::none_of(index_lanes.begin(), index_lanes.end(), same_stream(lane)))
          index_lanes.push_back(lane);
        // BOOL8 was excluded from full-value selectivity policy above; it is survivor-sized.
        result.routes[i] = sc::decode_route::full;
        continue;
      }
      if (kept_keys[i]) {
        auto const lane = kept_lanes[i];
        wait_for_indices(lane);
        columns[i] = std::move(cudf::gather(cudf::table_view{{kept_keys[i]->view()}},
                                            survivor_indices,
                                            cudf::out_of_bounds_policy::DONT_CHECK,
                                            lane,
                                            mr)
                                 ->release()
                                 .front());
        kept_keys[i].reset();
        if (std::none_of(index_lanes.begin(), index_lanes.end(), same_stream(lane)))
          index_lanes.push_back(lane);
        continue;
      }
      auto const& column = table.columns[selected[i]];
      decode_selection selection;
      selection.diagnostics        = request.fused_scan.diagnostics;
      selection.mask               = &sel;
      selection.survivor_count     = sel.survivor_count;
      selection.survivor_indices   = survivor_indices;
      selection.route              = result.routes[i];
      selection.enumerate_by_index = index_walk_pick &&
                                     selection.route == sc::decode_route::bitpack_mask &&
                                     sel.survivor_count > 0;
      selection.caller_reattaches_validity = !column.plan_tree->validity.empty();
      // Forward the caller's restore type only for a lossless widening of the stored type: same
      // DECIMAL scale, a wider signed integer, or TIMESTAMP_DAYS for a narrowed DATE.
      // Unsigned storage is excluded: the JIT decoder has no unsigned element types.
      if (i < request.output_types.size() && request.output_types[i].has_value()) {
        auto const stored = column.dtype;
        auto const target = *request.output_types[i];
        bool const decimal_widening =
          cudf::is_fixed_point(stored) && cudf::is_fixed_point(target) &&
          stored.scale() == target.scale() && cudf::size_of(target) > cudf::size_of(stored);
        bool const integer_widening =
          cudf::is_integral_not_bool(stored) && !cudf::is_unsigned(stored) &&
          ((cudf::is_integral_not_bool(target) && !cudf::is_unsigned(target)) ||
           target.id() == cudf::type_id::TIMESTAMP_DAYS) &&
          cudf::size_of(target) > cudf::size_of(stored);
        if (decimal_widening || integer_widening) { selection.output_type = target; }
      }
      if (selection.route == sc::decode_route::full || selection.enumerate_by_index)
        wait_for_indices(wave2.next_stream());
      decoded_positions.push_back(i);
      wave2.append(column_decode_request{
        std::cref(*column.plan_tree),
        value_result{column.dtype, wants_dictionary_output(request.output_types, i)},
        validated_selection(*column.plan_tree, selection)});
    }
    auto decoded = wave2.finish();
    for (std::size_t i = 0; i < decoded.size(); ++i)
      columns[decoded_positions[i]] = std::move(decoded[i]);
    for (std::size_t j = 0; j < output_masks.size(); ++j)
      columns[nullable_outputs[j]]->set_null_mask(std::move(output_masks[j]),
                                                  output_null_counts[j]);
    // The session completed its own lanes; the indices kernel and the BOOL8 gathers are this
    // phase's work on s0 and the lanes in index_lanes.
    throw_if_cuda_error(synchronize_distinct(index_lanes), "filtered decode: gather completion");

    result.applied           = true;
    result.status            = sc::scan_filter_status::applied;
    result.keep_mask_applied = has_keep_mask;
    return columns;
  } catch (unsupported_nullable_selection const&) {
    // A selection the decoder cannot align with a stored bitmask requires a clean drain before
    // declining row selection. A failed drain is a failure.
    if (auto const status = synchronize_distinct(streams); status != cudaSuccess) {
      reset_result(sc::scan_filter_status::failed);
      throw_if_cuda_error(status, "simpatico: filtered decode cleanup");
    }
    kept_keys.clear();
    reset_result(sc::scan_filter_status::refused);
    return refuse("row selection on a null-masked column is not supported");
  } catch (...) {
    // Phase-owned masks outlive this drain, including work queued after session-owned decode
    // work. Preserve the original exception and OOM subtype.
    synchronize_distinct_or_log(streams, "simpatico: filtered decode cleanup failed");
    reset_result(sc::scan_filter_status::failed);
    throw;
  }
}

}  // namespace

// ── compressed_table ─────────────────────────────────────────────────────────

std::int64_t compressed_table::num_rows() const
{
  return columns.empty() ? 0 : columns.front().num_rows;
}

std::unique_ptr<cudf::table> compressed_table::decompress(::cuda::stream_ref stream,
                                                          ::cuda::mr::device_resource_ref mr) const
{
  return simpatico::decompress(*this, stream, mr);
}

// ── split_plan_dsl ────────────────────────────────────────────────────────────

std::vector<std::string> split_plan_dsl(std::string_view plan_dsl)
{
  return split_plan_dsl_impl(plan_dsl);
}

// ── compress_with_plan ────────────────────────────────────────────────────────

namespace {
// Split the per-column plan DSL and validate it against the table + names.
// Shared preamble of all three compress_with_plan overloads.
std::vector<std::string> split_and_validate_plans(std::string_view plan_dsl,
                                                  cudf::table_view table,
                                                  std::vector<std::string> const& column_names)
{
  auto plans = split_plan_dsl_impl(plan_dsl);
  validate_plan_count(plans.size(), table.num_columns());
  validate_column_names(column_names, plans.size());
  // Sliced column views (offset != 0) are supported: every encode kernel reads
  // data<T>() (= head<T>() + offset) rather than head<T>() so the correct
  // elements are compressed regardless of the view's allocation base.
  return plans;
}
}  // namespace

compressed_table compress_with_plan(cudf::table_view table,
                                    std::string_view plan_dsl,
                                    ::cuda::stream_ref stream,
                                    ::cuda::mr::device_resource_ref mr,
                                    std::vector<std::string> column_names)
{
  nvtx_scoped_range nvtx_range{"simpatico::compress_table[serial]"};
  auto plans = split_and_validate_plans(plan_dsl, table, column_names);

  compressed_table out;
  out.columns.reserve(plans.size());
  for (size_t i = 0; i < plans.size(); ++i) {
    std::string err;
    auto plan_tree =
      compress_column(table.column(static_cast<cudf::size_type>(i)), plans[i], stream, mr, &err);
    if (!plan_tree) throw plan_error(err.empty() ? "compress failed" : err);
    compressed_column col;
    col.dtype     = table.column(static_cast<cudf::size_type>(i)).type();
    col.num_rows  = table.num_rows();
    col.plan_tree = std::move(plan_tree);
    if (!column_names.empty()) col.name = column_names[i];
    out.columns.push_back(std::move(col));
  }
  return out;
}

compressed_table compress_with_plan(cudf::table_view table,
                                    std::string_view plan_dsl,
                                    int column_threads,
                                    ::cuda::mr::device_resource_ref mr,
                                    std::vector<std::string> column_names)
{
  nvtx_scoped_range nvtx_range{"simpatico::compress_table[threads]"};
  auto plans = split_and_validate_plans(plan_dsl, table, column_names);
  leased_pool lp(column_threads);
  return compress_columns_parallel(table, plans, lp.pool, mr, column_names);
}

compressed_table compress_with_plan(cudf::table_view table,
                                    std::string_view plan_dsl,
                                    simpatico::stream_pool& pool,
                                    ::cuda::mr::device_resource_ref mr,
                                    std::vector<std::string> column_names)
{
  nvtx_scoped_range nvtx_range{"simpatico::compress_table[pool]"};
  auto plans = split_and_validate_plans(plan_dsl, table, column_names);
  return compress_columns_parallel(table, plans, pool, mr, column_names);
}

compressed_column store_column(std::unique_ptr<cudf::column>& column,
                               ::cuda::stream_ref stream,
                               ::cuda::mr::device_resource_ref mr)
{
  if (!column) throw plan_error("store: no column");
  compressed_column out;
  out.dtype    = column->type();
  out.num_rows = column->size();
  std::string err;
  out.plan_tree = store_owned_column(column, stream, mr, &err);
  if (!out.plan_tree) throw plan_error(err.empty() ? "store failed" : err);
  return out;
}

// ── decompress ────────────────────────────────────────────────────────────────

std::unique_ptr<cudf::table> decompress(const compressed_table& table,
                                        ::cuda::stream_ref stream,
                                        ::cuda::mr::device_resource_ref mr)
{
  nvtx_scoped_range nvtx_range{"simpatico::decompress_table[serial]"};
  return decode_table_columns(table, all_columns(table), {}, {&stream, 1}, mr);
}

std::unique_ptr<cudf::table> decompress(const compressed_table& table,
                                        int column_threads,
                                        ::cuda::mr::device_resource_ref mr)
{
  nvtx_scoped_range nvtx_range{"simpatico::decompress_table[threads]"};
  leased_pool lp(column_threads);
  return decode_table_columns(table, all_columns(table), {}, lp.pool.refs(), mr);
}

std::unique_ptr<cudf::table> decompress(const compressed_table& table,
                                        simpatico::stream_pool& pool,
                                        ::cuda::mr::device_resource_ref mr)
{
  nvtx_scoped_range nvtx_range{"simpatico::decompress_table[pool]"};
  return decode_table_columns(table, all_columns(table), {}, pool.refs(), mr);
}

std::unique_ptr<cudf::table> decompress(const compressed_table& table,
                                        std::span<const std::size_t> selected_columns,
                                        ::cuda::stream_ref stream,
                                        ::cuda::mr::device_resource_ref mr)
{
  nvtx_scoped_range nvtx_range{"simpatico::decompress_table[selected,serial]"};
  return decode_table_columns(table, selected_columns, {}, {&stream, 1}, mr);
}

namespace {

// The plan tree of one column, or nullptr with `error_out` set.
PlanTree const* column_plan(const compressed_table& table,
                            std::size_t column_index,
                            std::string* error_out,
                            char const* what)
{
  if (column_index >= table.columns.size()) {
    if (error_out) { *error_out = std::string(what) + ": column index out of range"; }
    return nullptr;
  }
  auto const& col = table.columns[column_index];
  if (!col.plan_tree) {
    if (error_out) { *error_out = std::string(what) + ": column has no plan tree"; }
    return nullptr;
  }
  return col.plan_tree.get();
}

std::unique_ptr<cudf::column> decode_complete_column(PlanTree const& plan,
                                                     cudf::data_type stored_type,
                                                     ::cuda::stream_ref stream,
                                                     ::cuda::mr::device_resource_ref mr,
                                                     decode_selection const* selection,
                                                     std::string* error_out)
{
  column_decode_request request{std::cref(plan), value_result{stored_type}, {}};
  if (selection) {
    try {
      request.selection.emplace(plan, *selection);
    } catch (std::invalid_argument const& error) {
      if (error_out) *error_out = error.what();
      return nullptr;
    }
  }
  return decode_one(request, stream, mr);
}

}  // namespace

validity_sidecar const* column_validity(const compressed_table& table, std::size_t column_index)
{
  auto const* tree = column_plan(table, column_index, nullptr, "column_validity");
  return tree == nullptr ? nullptr : &tree->validity;
}

std::optional<std::int64_t> column_null_count(const compressed_table& table,
                                              std::size_t column_index)
{
  auto const* v = column_validity(table, column_index);
  if (v == nullptr) { return std::nullopt; }
  switch (v->kind) {
    case validity_kind::all_valid: return std::int64_t{0};
    case validity_kind::all_null:
    case validity_kind::mask:
      // A negative count is a record the writer never produces; reading it as
      // "no nulls" would admit a column on a corrupted header.
      if (v->null_count < 0) { return std::nullopt; }
      return v->null_count;
  }
  return std::nullopt;
}

std::unique_ptr<cudf::column> decompress_column_rows(const compressed_table& table,
                                                     std::size_t column_index,
                                                     sirius::codegen::chunk_row_set const& rows,
                                                     ::cuda::stream_ref stream,
                                                     ::cuda::mr::device_resource_ref mr,
                                                     std::string* error_out,
                                                     validity_sidecar const** stripped_validity)
{
  auto const* tree = column_plan(table, column_index, error_out, "decompress_column_rows");
  if (tree == nullptr) { return nullptr; }
  if (!tree->validity.empty() && stripped_validity == nullptr) {
    if (error_out) {
      *error_out = "decompress_column_rows: a nullable column needs stripped_validity";
    }
    return nullptr;
  }
  if (rows.num_rows < 0 || rows.num_rows > std::numeric_limits<cudf::size_type>::max() ||
      !rows.valid()) {
    if (error_out) { *error_out = "decompress_column_rows: the row set is not valid"; }
    return nullptr;
  }
  // Only the bitpack compacted decode reads a row set, and discovering that
  // costs no device work.
  if (probe_column(*tree).compact_route != sirius::codegen::decode_route::bitpack_mask) {
    if (error_out) {
      *error_out = "decompress_column_rows: this plan has no random-access decode for a row set";
    }
    return nullptr;
  }

  decode_selection sel;
  sel.rows                       = &rows;
  sel.survivor_count             = rows.num_survivors;
  sel.route                      = sirius::codegen::decode_route::bitpack_mask;
  sel.caller_reattaches_validity = stripped_validity != nullptr;

  auto col =
    decode_complete_column(*tree, table.columns[column_index].dtype, stream, mr, &sel, error_out);
  if (col && stripped_validity != nullptr) { *stripped_validity = &tree->validity; }
  return col;
}

std::unique_ptr<cudf::column> decompress_column_compacted(
  const compressed_table& table,
  std::size_t column_index,
  sirius::codegen::selection_mask const& mask,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr,
  std::string* error_out,
  validity_sidecar const** stripped_validity)
{
  auto const* tree = column_plan(table, column_index, error_out, "decompress_column_compacted");
  if (tree == nullptr) { return nullptr; }
  if (!tree->validity.empty() && stripped_validity == nullptr) {
    if (error_out) {
      *error_out = "decompress_column_compacted: a nullable column needs stripped_validity";
    }
    return nullptr;
  }
  if (mask.words == nullptr || mask.chunk_offsets == nullptr || mask.survivor_count < 0) {
    if (error_out) {
      *error_out = "decompress_column_compacted: the mask has not been counted (no chunk_offsets)";
    }
    return nullptr;
  }
  auto const route = probe_column(*tree).compact_route;
  if (route == sirius::codegen::decode_route::full) {
    if (error_out) { *error_out = "decompress_column_compacted: this plan has no compacted route"; }
    return nullptr;
  }

  decode_selection sel;
  sel.mask                       = &mask;
  sel.survivor_count             = mask.survivor_count;
  sel.route                      = route;
  sel.caller_reattaches_validity = stripped_validity != nullptr;

  auto col =
    decode_complete_column(*tree, table.columns[column_index].dtype, stream, mr, &sel, error_out);
  if (col && stripped_validity != nullptr) { *stripped_validity = &tree->validity; }
  return col;
}

std::unique_ptr<cudf::column> decompress_column_full(const compressed_table& table,
                                                     std::size_t column_index,
                                                     ::cuda::stream_ref stream,
                                                     ::cuda::mr::device_resource_ref mr,
                                                     std::string* error_out)
{
  auto const* tree = column_plan(table, column_index, error_out, "decompress_column_full");
  if (tree == nullptr) { return nullptr; }
  return decode_complete_column(
    *tree, table.columns[column_index].dtype, stream, mr, nullptr, error_out);
}

std::unique_ptr<cudf::table> decompress(const compressed_table& table,
                                        std::span<const std::size_t> selected_columns,
                                        int column_threads,
                                        ::cuda::mr::device_resource_ref mr)
{
  nvtx_scoped_range nvtx_range{"simpatico::decompress_table[selected,threads]"};
  leased_pool lp(column_threads);
  return decode_table_columns(table, selected_columns, {}, lp.pool.refs(), mr);
}

std::unique_ptr<cudf::table> decompress(const compressed_table& table,
                                        std::span<const std::size_t> selected_columns,
                                        simpatico::stream_pool& pool,
                                        ::cuda::mr::device_resource_ref mr)
{
  return decompress(table, selected_columns, pool.refs(), mr);
}

std::unique_ptr<cudf::table> decompress(const compressed_table& table,
                                        std::span<const std::size_t> selected_columns,
                                        std::span<const decode_predicate> predicates,
                                        simpatico::stream_pool& pool,
                                        ::cuda::mr::device_resource_ref mr)
{
  return decompress(table, selected_columns, predicates, pool.refs(), mr);
}

std::unique_ptr<cudf::table> decompress(const compressed_table& table,
                                        std::span<const std::size_t> selected_columns,
                                        std::span<const ::cuda::stream_ref> streams,
                                        ::cuda::mr::device_resource_ref mr)
{
  nvtx_scoped_range nvtx_range{"simpatico::decompress_table[selected,streams]"};
  return decode_table_columns(table, selected_columns, {}, streams, mr);
}

std::unique_ptr<cudf::table> decompress(const compressed_table& table,
                                        std::span<const std::size_t> selected_columns,
                                        std::span<const decode_predicate> predicates,
                                        std::span<const ::cuda::stream_ref> streams,
                                        ::cuda::mr::device_resource_ref mr)
{
  nvtx_scoped_range nvtx_range{"simpatico::decompress_table[selected,predicated,streams]"};
  if (predicates.size() != selected_columns.size()) {
    throw plan_error("decompress: predicates and selected_columns must be the same length");
  }
  return decode_table_columns(table, selected_columns, predicates, streams, mr);
}

std::unique_ptr<cudf::table> decompress(
  const compressed_table& table,
  std::span<const std::size_t> selected_columns,
  std::span<const decode_predicate> predicates,
  std::span<const std::optional<cudf::data_type>> output_types,
  std::span<const ::cuda::stream_ref> streams,
  ::cuda::mr::device_resource_ref mr)
{
  nvtx_scoped_range nvtx_range{"simpatico::decompress_table[selected,typed,streams]"};
  if ((!predicates.empty() && predicates.size() != selected_columns.size()) ||
      (!output_types.empty() && output_types.size() != selected_columns.size())) {
    throw plan_error(
      "decompress: predicates and output_types must be empty or match selected_columns");
  }
  return decode_table_columns(table, selected_columns, predicates, streams, mr, output_types);
}

std::unique_ptr<cudf::table> decompress_scan_filter(
  const compressed_table& table,
  std::span<const std::size_t> selected_columns,
  sirius::codegen::scan_filter_request const& request,
  sirius::codegen::scan_filter_result& result,
  std::span<const ::cuda::stream_ref> streams,
  ::cuda::stream_ref /*stream*/,
  ::cuda::mr::device_resource_ref mr)
{
  nvtx_scoped_range nvtx_range{"simpatico::decompress_table[scan_filter,streams]"};
  result = sirius::codegen::scan_filter_result{};
  std::vector<std::unique_ptr<cudf::column>> kept_keys;
  std::vector<::cuda::stream_ref> kept_lanes;
  if (auto cols = try_decompress_fused(
        table, selected_columns, request, result, streams, mr, kept_keys, kept_lanes)) {
    if (request.fused_scan.diagnostics) {
      int n_a = 0, n_delta = 0, n_dict = 0, n_str_split = 0, n_b = 0;
      for (auto const t : result.routes) {
        n_a += t == sirius::codegen::decode_route::bitpack_mask;
        n_delta += t == sirius::codegen::decode_route::delta_mask;
        n_dict += t == sirius::codegen::decode_route::dict_codes;
        n_str_split += t == sirius::codegen::decode_route::str_split;
        n_b += t == sirius::codegen::decode_route::full;
      }
      std::fprintf(stderr,
                   "simpatico: filtered decode applied: survivors=%lld/%lld "
                   "routes bitpack=%d delta=%d dict=%d str_split=%d full=%d sources=%zu "
                   "delivered=%zu/%zu\n",
                   static_cast<long long>(result.survivor_count),
                   static_cast<long long>(result.num_rows),
                   n_a,
                   n_delta,
                   n_dict,
                   n_str_split,
                   n_b,
                   request.filters.size() + request.bool8_filters.size(),
                   result.routes.size(),
                   selected_columns.size());
    }
    // Every route, including `full` and the dictionary-answered BOOL8 slots, came back
    // survivor-sized and completed.
    return std::make_unique<cudf::table>(std::move(*cols));
  }
  // Gate off / nothing requested / explicit completed policy refusal:
  // exactly the unfiltered path — with one obligation: when the request routed
  // dictionary-answered equalities (bool8_filters) into the mask, the fallback
  // must NOT be a plain decode, or every declined batch would silently lose the
  // BOOL8-substitution win (q19 -21.4%). Re-express them as ordinary
  // decode_predicates so the fallback degrades to the substitution behaviour,
  // never below it. Key columns a declined wave 1 already decoded are not decoded again.
  std::vector<decode_predicate> predicates;
  if (!request.bool8_filters.empty()) {
    predicates.resize(selected_columns.size());
    for (auto const& b : request.bool8_filters) {
      if (b.column < predicates.size()) predicates[b.column].equals_any = b.equals_any;
    }
  }
  if (std::ranges::any_of(kept_keys, [](auto const& keys) { return keys != nullptr; })) {
    return decode_table_columns_keeping(table,
                                        selected_columns,
                                        predicates,
                                        kept_keys,
                                        kept_lanes,
                                        streams,
                                        mr,
                                        request.output_types);
  }
  return decode_table_columns(
    table, selected_columns, predicates, streams, mr, request.output_types);
}

std::unique_ptr<cudf::table> decompress_scan_filter(
  const compressed_table& table,
  std::span<const std::size_t> selected_columns,
  sirius::codegen::scan_filter_request const& request,
  sirius::codegen::scan_filter_result& result,
  simpatico::stream_pool& pool,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr,
  std::string* /*error_out*/)
{
  return decompress_scan_filter(table, selected_columns, request, result, pool.refs(), stream, mr);
}

}  // namespace simpatico
