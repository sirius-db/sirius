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

#include "spill_compression.hpp"

#include "compressed_disk_representation.hpp"
#include "compressed_representation.hpp"
#include "exec/thread_pool.hpp"
#include "sirius_config.hpp"
#include "spill_io.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/reduction/distinct_count.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/attributes.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>

#include <cuda/memory_resource>

#include <absl/cleanup/cleanup.h>
#include <api/compressed_table_io.hpp>
#include <api/simpatico_codegen.hpp>
#include <codegen/util/stream_pool.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/error.hpp>
#include <cucascade/memory/disk_table.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <log/logging.hpp>
#include <memory/sirius_memory_reservation_manager.hpp>
#include <operators/dictionary_keys_cache.hpp>
#include <operators/onpair_representation.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <latch>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::compression {

namespace {

std::mutex g_settings_mutex;
spill_compression_settings g_settings;
// Read on every spill; the struct behind it changes only on (re)configuration.
std::atomic<bool> g_enabled{false};

thread_local std::optional<spill_source> t_spill_source;

/// Batches whose column plans may reuse one chosen on an earlier batch's sample.
constexpr std::size_t kPlanReuseBatches = 16;
/// A reused plan whose column compresses to more than this times the bytes per input byte
/// of the column it was chosen on, plus kPlanReuseRatioSlack, is chosen afresh next batch.
/// A column's OnPair dictionary is dropped, and trained anew, on the same terms against the
/// first batch it encoded.
constexpr double kMaxPlanReuseRatioGrowth = 1.25;
constexpr double kPlanReuseRatioSlack     = 0.01;
/// A column keeps its OnPair dictionary only if the first batch the dictionary encodes compresses
/// to at most this fraction of the ratio its ans plan reached. High-entropy strings (addresses,
/// phone numbers, hashes) compress worse with OnPair than with ans, and its encode is several
/// times slower.
constexpr double kMinOnPairGain = 0.9;
/// The stage of a string plan that codes its characters with ans.
constexpr std::string_view kAnsCharsStage = "str_split.chars -> ans\n";
/// Columns whose plans the cache holds before it starts over.
constexpr std::size_t kMaxCachedPlans = 4096;

/// The state spilled columns keep across batches, by their batch's query-graph edge when it is
/// known and otherwise by its column types, and by their position in it.
struct column_key {
  std::uint32_t query{0};
  void const* repository{nullptr};
  std::string schema;
  std::size_t column{0};

  friend bool operator<(column_key const& a, column_key const& b)
  {
    return std::tie(a.query, a.repository, a.schema, a.column) <
           std::tie(b.query, b.repository, b.schema, b.column);
  }
};

/**
 * @brief What spilled columns carry from one batch to the next.
 *
 * The batches an operator spills share a schema and, mostly, their columns' value
 * distributions, so the plan chosen on a sample of one batch's column serves the same column
 * of the next kPlanReuseBatches batches, which skip the sampling, unless one compresses much
 * worse than the column the plan was chosen on.
 *
 * A string column of a batch with a known edge that takes the ans plan also hands a sample of
 * its characters to a training thread; once its OnPair dictionary is trained, the column's
 * later batches encode with it, unless its plan is a dictionary of few keys. A first OnPair
 * batch that compresses no better than kMinOnPairGain of the column's ans ratio drops the
 * dictionary for good. A later batch that compresses much worse than that first one drops it,
 * so the next trains anew. A query's columns are dropped when it ends (erase_query()).
 */
class spill_column_cache {
 public:
  ~spill_column_cache()
  {
    {
      std::lock_guard lock(_mutex);
      _stop = true;
    }
    _wake.notify_all();
    if (_worker.joinable()) { _worker.join(); }
  }

  struct lookup_result {
    std::optional<std::string> plan;
    std::uint64_t onpair{0};
  };

  /// What @p key reuses: a cached dictionary plan, a leased OnPair dictionary token (when
  /// @p allow_onpair), or another cached plan. A nonzero onpair token must be returned via
  /// onpair_encoded() or release_onpair_token().
  lookup_result lookup(column_key const& key, bool allow_onpair)
  {
    std::lock_guard lock(_mutex);
    auto const plan_it  = _plans.find(key);
    bool const has_plan = plan_it != _plans.end() && plan_it->second.uses < kPlanReuseBatches;
    // A dictionary of few keys beats OnPair on both ratio and speed.
    if (has_plan && plan_it->second.plan.starts_with("input -> dictionary")) {
      ++plan_it->second.uses;
      return {plan_it->second.plan, 0};
    }
    if (allow_onpair) {
      if (auto const onpair_it = _onpair.find(key);
          onpair_it != _onpair.end() && onpair_it->second.token != 0) {
        auto const token = onpair_it->second.token;
        ++_in_flight_tokens[token];
        return {std::nullopt, token};
      }
    }
    if (has_plan) {
      ++plan_it->second.uses;
      return {plan_it->second.plan, 0};
    }
    return {};
  }

  /// @p plan, chosen on a sample of the column, compressed it to @p ratio of its bytes.
  void chosen(column_key const& key, std::string plan, double ratio)
  {
    std::lock_guard lock(_mutex);
    bool const is_ans = plan.find(kAnsCharsStage) != std::string::npos;
    if (_plans.size() >= kMaxCachedPlans) { _plans.clear(); }
    _plans.insert_or_assign(key, plan_entry{std::move(plan), ratio, 0});
    if (is_ans) {
      if (auto const it = _onpair.find(key); it != _onpair.end() && !it->second.ans_ratio) {
        it->second.ans_ratio = ratio;
      }
    }
  }

  /// The cached plan compressed the column to @p ratio of its bytes, or failed without one.
  void reused(column_key const& key, std::optional<double> ratio)
  {
    std::lock_guard lock(_mutex);
    auto const it = _plans.find(key);
    if (it == _plans.end()) { return; }
    if (ratio.has_value() && it->second.plan.find(kAnsCharsStage) != std::string::npos) {
      if (auto const oit = _onpair.find(key); oit != _onpair.end() && !oit->second.ans_ratio) {
        oit->second.ans_ratio = ratio;
      }
    }
    if (!ratio.has_value() || worse(*ratio, it->second.ratio)) { _plans.erase(it); }
  }

  /// Whether @p key has no OnPair dictionary and none is training.
  bool needs_onpair_training(column_key const& key)
  {
    std::lock_guard lock(_mutex);
    return !_stop && !_onpair.contains(key);
  }

  /// Train an OnPair dictionary for @p key on @p sample in the background, unless it has one.
  void train_onpair(column_key const& key, simpatico::onpair_training_sample sample)
  {
    {
      std::lock_guard lock(_mutex);
      if (_stop || _onpair.contains(key)) { return; }
      std::optional<double> ans_ratio;
      if (auto const plan = _plans.find(key);
          plan != _plans.end() && plan->second.plan.find(kAnsCharsStage) != std::string::npos) {
        ans_ratio = plan->second.ratio;
      }
      auto const generation = _next_generation++;
      _onpair.emplace(key, onpair_entry{.generation = generation, .ans_ratio = ans_ratio});
      _jobs.push_back(training_job{key, generation, std::move(sample)});
      if (!_worker.joinable()) {
        _worker = std::thread([this] { train(); });
      }
    }
    _wake.notify_one();
  }

  /// Release a token lease acquired by lookup() without recording an encode outcome.
  void release_onpair_token(std::uint64_t token)
  {
    if (token == 0) { return; }
    std::lock_guard lock(_mutex);
    release_token_locked(token);
  }

  /// The dictionary under @p token compressed @p key's column to @p ratio of its bytes, or
  /// failed to. Releases the caller's lease on @p token.
  void onpair_encoded(column_key const& key, std::uint64_t token, std::optional<double> ratio)
  {
    std::lock_guard lock(_mutex);
    absl::Cleanup const release = [&] { release_token_locked(token); };
    auto const it               = _onpair.find(key);
    if (it == _onpair.end() || it->second.token != token) { return; }
    if (ratio.has_value() && !it->second.baseline.has_value()) {
      std::optional<double> ans_ratio = it->second.ans_ratio;
      if (auto const plan = _plans.find(key);
          plan != _plans.end() && plan->second.plan.find(kAnsCharsStage) != std::string::npos) {
        ans_ratio = plan->second.ratio;
      }
      if (ans_ratio.has_value() && *ratio > kMinOnPairGain * *ans_ratio) {
        SIRIUS_LOG_DEBUG(
          "[spill_compression] column {} compresses to {:.3f} with OnPair, {:.3f} with ans; "
          "keeping ans",
          key.column,
          *ratio,
          *ans_ratio);
        retire_token_locked(token);
        // A token of 0 and no training queued: the column takes its plan and trains no more.
        it->second.token = 0;
        return;
      }
      it->second.baseline = ratio;
      return;
    }
    if (ratio.has_value() && !worse(*ratio, *it->second.baseline)) { return; }
    SIRIUS_LOG_DEBUG("[spill_compression] column {} outgrew its OnPair dictionary; retraining",
                     key.column);
    retire_token_locked(token);
    _onpair.erase(it);
  }

  /// Drop every column of @p query, including training still queued for it.
  void erase_query(std::uint32_t query)
  {
    std::lock_guard lock(_mutex);
    auto const of_query = [&](column_key const& key) {
      return key.repository != nullptr && key.query == query;
    };
    std::erase_if(_plans, [&](auto const& kv) { return of_query(kv.first); });
    std::erase_if(_onpair, [&](auto const& kv) {
      if (!of_query(kv.first)) { return false; }
      retire_token_locked(kv.second.token);
      return true;
    });
    std::erase_if(_jobs, [&](training_job const& job) { return of_query(job.key); });
    if (_jobs.empty() && !_training) { _idle.notify_all(); }
  }

  void clear()
  {
    std::lock_guard lock(_mutex);
    _plans.clear();
    for (auto const& [key, entry] : _onpair) {
      retire_token_locked(entry.token);
    }
    _onpair.clear();
    _jobs.clear();
    if (!_training) { _idle.notify_all(); }
  }

  /// Block until no training is queued or running.
  void wait_idle()
  {
    std::unique_lock lock(_mutex);
    _idle.wait(lock, [&] { return _jobs.empty() && !_training; });
  }

  /// OnPair dictionaries trained and still held.
  std::size_t onpair_dictionaries()
  {
    std::lock_guard lock(_mutex);
    return static_cast<std::size_t>(std::count_if(
      _onpair.begin(), _onpair.end(), [](auto const& kv) { return kv.second.token != 0; }));
  }

 private:
  struct plan_entry {
    std::string plan;
    double ratio;
    std::size_t uses;
  };
  struct onpair_entry {
    std::uint64_t generation{0};
    std::uint64_t token{0};  ///< 0 while training, and after training failed.
    std::optional<double> baseline;
    std::optional<double> ans_ratio;
  };
  struct training_job {
    column_key key;
    std::uint64_t generation;
    simpatico::onpair_training_sample sample;
  };

  static bool worse(double ratio, double baseline)
  {
    return ratio > baseline * kMaxPlanReuseRatioGrowth + kPlanReuseRatioSlack;
  }

  void retire_token_locked(std::uint64_t token)
  {
    if (token == 0) { return; }
    if (_in_flight_tokens.contains(token)) {
      _retired_tokens.insert(token);
    } else {
      simpatico::erase_onpair_dictionary(token);
    }
  }

  void release_token_locked(std::uint64_t token)
  {
    auto const it = _in_flight_tokens.find(token);
    if (it == _in_flight_tokens.end()) { return; }
    if (--it->second > 0) { return; }
    _in_flight_tokens.erase(it);
    if (_retired_tokens.erase(token) > 0) { simpatico::erase_onpair_dictionary(token); }
  }

  void train()
  {
    std::unique_lock lock(_mutex);
    while (true) {
      _wake.wait(lock, [&] { return _stop || !_jobs.empty(); });
      if (_stop) { return; }
      auto job = std::move(_jobs.front());
      _jobs.pop_front();
      _training = true;
      lock.unlock();

      std::shared_ptr<simpatico::onpair_dictionary const> dict;
      try {
        nvtx_scoped_range nvtx_range{"sirius::compression::train_onpair_dictionary"};
        dict = simpatico::train_onpair_dictionary(job.sample, simpatico::onpair_encoder_config{});
      } catch (std::exception const& e) {
        SIRIUS_LOG_DEBUG("[spill_compression] training an OnPair dictionary failed: {}", e.what());
      }

      lock.lock();
      _training = false;
      // The column may have been dropped, or dropped and queued again, while this trained.
      if (auto const it = _onpair.find(job.key);
          dict && it != _onpair.end() && it->second.generation == job.generation) {
        it->second.token = _next_generation++;
        simpatico::cache_onpair_dictionary(it->second.token, std::move(dict));
      }
      if (_jobs.empty()) { _idle.notify_all(); }
    }
  }

  std::mutex _mutex;
  std::condition_variable _wake;
  std::condition_variable _idle;
  std::map<column_key, plan_entry> _plans;
  std::map<column_key, onpair_entry> _onpair;
  std::unordered_map<std::uint64_t, std::size_t> _in_flight_tokens;
  std::unordered_set<std::uint64_t> _retired_tokens;
  std::deque<training_job> _jobs;
  bool _training{false};
  bool _stop{false};
  /// Training generations and dictionary tokens, both unique.
  std::uint64_t _next_generation{1};
  std::thread _worker;
};

spill_column_cache& column_cache()
{
  static spill_column_cache cache;
  return cache;
}

/// A spilled batch, as the column cache keys its columns.
struct column_scope {
  std::string schema;  ///< Its column types.
  std::optional<spill_source> source;
  bool onpair{false};  ///< Whether its string columns may encode with OnPair dictionaries.

  [[nodiscard]] column_key key(std::size_t column) const
  {
    if (!source) { return {0, nullptr, schema, column}; }
    return {value_of(source->query), source->repository, schema, column};
  }
};

/// @p view, spilled from @p source, as the column cache keys its columns.
column_scope make_column_scope(cudf::table_view const& view,
                               std::optional<spill_source> source,
                               bool onpair_strings)
{
  column_scope scope{.source = source, .onpair = onpair_strings && source.has_value()};
  for (auto const& column : view) {
    scope.schema += std::to_string(static_cast<int>(column.type().id())) + ':' +
                    std::to_string(column.type().scale()) + ',';
  }
  return scope;
}

}  // namespace

std::optional<spill_source> current_spill_source() noexcept { return t_spill_source; }

scoped_spill_source::scoped_spill_source(std::optional<spill_source> source) noexcept
  : _previous(t_spill_source)
{
  t_spill_source = source;
}

scoped_spill_source::~scoped_spill_source() { t_spill_source = _previous; }

void erase_spill_query_state(query_id_t query) { column_cache().erase_query(value_of(query)); }

void detail::wait_for_spill_onpair_training() { column_cache().wait_idle(); }

std::size_t detail::spill_onpair_dictionaries() { return column_cache().onpair_dictionaries(); }

void set_spill_compression_settings(spill_compression_settings const& settings)
{
  column_cache().clear();
  std::lock_guard lock(g_settings_mutex);
  g_settings = settings;
  g_enabled.store(settings.enabled, std::memory_order_release);
}

void apply_spill_compression_config(compression_config const& config)
{
  set_spill_compression_settings({
    .enabled                 = config.enable_spill_compression,
    .min_batch_bytes         = config.spill_min_batch_bytes,
    .max_compressed_fraction = config.spill_max_compressed_fraction,
    .encode_reserve_fraction = config.spill_encode_reserve_fraction,
    .onpair_strings          = config.spill_onpair_strings,
  });
}

spill_compression_settings get_spill_compression_settings()
{
  std::lock_guard lock(g_settings_mutex);
  return g_settings;
}

bool spill_compression_applies(std::size_t bytes)
{
  if (!g_enabled.load(std::memory_order_acquire)) { return false; }
  return bytes >= get_spill_compression_settings().min_batch_bytes;
}

namespace {

constexpr char const* kBitpackPlan =
  "input -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";
constexpr char const* kDictionaryPlan =
  "input -> dictionary -> keys_offsets, keys_chars, indices\n"
  "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";
/// kDictionaryPlan for a column known to hold few distinct values, whose encode skips the
/// distinct-count check that guards a dictionary against high-cardinality input.
constexpr char const* kDictionaryLowcardPlan =
  "input -> dictionary_lowcard -> keys_offsets, keys_chars, indices\n"
  "dictionary.indices -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";
constexpr char const* kStringSplitPlan =
  "input -> str_split -> offsets, chars\n"
  "str_split.chars -> ans\n"
  "str_split.offsets -> delta -> differences\n"
  "str_split.offsets.differences -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";
/// kStringSplitPlan with OnPair chars, each string parsed on its own; see with_onpair_dictionary.
constexpr char const* kOnPairStringPlan =
  "input -> str_split -> offsets, chars\n"
  "str_split.chars -> onpair_strings\n"
  "str_split.offsets -> delta -> differences\n"
  "str_split.offsets.differences -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";
constexpr char const* kStringSplitRawCharsPlan =
  "input -> str_split -> offsets, chars\n"
  "str_split.offsets -> delta -> differences\n"
  "str_split.offsets.differences -> bitpack -> chunk_min, chunk_count, chunk_bits, packed\n";
constexpr char const* kStoredPlan = "input -> identity\n";

/// Rows a string column needs before a dictionary can pay for its key table.
constexpr cudf::size_type kMinDictionaryRows = 4096;
/// Rows sampled to estimate a string column's cardinality.
constexpr cudf::size_type kDictionarySampleRows = 64 * 1024;
/// Dictionary-encode when at most this fraction of the sampled values are distinct.
constexpr double kMaxDictionaryDistinctFraction = 0.1;
/// Strings averaging at most this many bytes skip the dictionary: its encode needs about
/// 20 bytes of scratch per row, 4x a 1-byte column, and ans compresses them as well.
constexpr double kMaxAnsOnlyAverageBytes = 1.0;
/// Largest fixed-width column bitpack accepts. Its encode scratch holds the column at
/// full width as 32-bit words in a cudf column, which caps it at 2^31 words.
constexpr std::size_t kMaxBitpackColumnBytes = std::size_t{1} << 33;  // 8 GiB
/// Rows sampled to choose an integer column's plan.
constexpr cudf::size_type kIntegerSampleRows = 64 * 1024;
/// Values per bitpack chunk; each chunk is packed at the bit width of its own range.
constexpr std::size_t kBitpackChunk = 1024;
/// A delta plan replaces plain bitpack only when it is estimated this much smaller.
constexpr double kMinDeltaSaving = 0.9;
/// A pinned column takes delta -> rle -> bitpack over the best plan a filtered scan can decode
/// in place only when rle saves at least this fraction of the column's uncompressed size more.
/// rle decodes in full on every scan, so a gain that is large as a ratio but small in bytes (a
/// sorted key whose differences already pack to almost nothing) does not pay for it.
constexpr double kMinPinRleSavingOfColumn = 0.25;

enum class plan_use { spill, pin };
/// Detecting the divisor slows the encode by about a tenth, so a bitpack takes it only
/// when it is estimated to shrink the stream by at least this much.
constexpr double kMinGcdSaving = 0.95;
/// Largest power of 5 the encoder folds into a chunk's divisor.
constexpr int kMaxDivisorPow5 = 27;

/// A plan line bitpacking @p input, with divisor detection when @p gcd.
std::string bitpack_line(std::string const& input, bool gcd)
{
  return input + (gcd ? " -> bitpack_gcd" : " -> bitpack") +
         " -> chunk_min, chunk_count, chunk_bits, packed\n";
}

/// Estimated bytes of a bitpacked stream, without and with its per-chunk divisor.
struct bitpack_estimate {
  double plain;
  double gcd;

  [[nodiscard]] bool use_gcd() const { return gcd < kMinGcdSaving * plain; }
  [[nodiscard]] double bytes() const { return use_gcd() ? gcd : plain; }
};

/// Estimated bitpack size of a stream of values pushed one at a time: each chunk at the
/// bit width of its range, plus its min/count/width header. Alongside, the size with the
/// divisor bitpack_gcd would fold into each chunk: the 2^a * 5^b dividing every v - v0,
/// for the chunk's first value v0, which is exactly the one dividing every v - min.
/// Like the encoder, it caps the divisor to fit the stream's signed lane, whose width is
/// also that of each stored divisor.
class bitpack_size_estimate {
 public:
  explicit bitpack_size_estimate(std::size_t lane_bytes)
    : lane_bytes_{lane_bytes},
      max_divisor_{(static_cast<unsigned __int128>(1) << (8 * lane_bytes - 1)) - 1}
  {
  }

  void push(__int128 value)
  {
    if (count_ == 0) {
      lo_ = hi_ = first_ = value;
      diff_or_           = 0;
      pow5_              = kMaxDivisorPow5;
    } else {
      lo_       = std::min(lo_, value);
      hi_       = std::max(hi_, value);
      auto diff = static_cast<unsigned __int128>(value > first_ ? value - first_ : first_ - value);
      diff_or_ |= diff;
      for (int e = 0; diff != 0 && e < pow5_; ++e, diff /= 5) {
        if (diff % 5 != 0) { pow5_ = e; }
      }
    }
    if (++count_ == kBitpackChunk) { close_chunk(); }
  }

  /// The estimates, counting a partial last chunk.
  bitpack_estimate finish()
  {
    close_chunk();
    // The divisor channel is stored, one lane-wide slot per chunk, once any chunk has one.
    return {plain_, any_divisor_ ? gcd_ + static_cast<double>(lane_bytes_ * chunks_) : plain_};
  }

 private:
  static int bit_width(unsigned __int128 v)
  {
    int bits = 0;
    for (; v != 0; v >>= 1) {
      ++bits;
    }
    return bits;
  }

  void close_chunk()
  {
    if (count_ == 0) { return; }
    auto const range = static_cast<unsigned __int128>(hi_ - lo_);
    auto const rows  = static_cast<double>(count_);
    plain_ += rows * bit_width(range) / 8 + 16;
    // The encoder's order: the powers of 5, then of 2, each while the product still fits.
    unsigned __int128 divisor = 1;
    if (diff_or_ != 0) {
      for (int e = 0; e < pow5_ && divisor <= max_divisor_ / 5; ++e) {
        divisor *= 5;
      }
      for (auto v = diff_or_; (v & 1) == 0 && divisor <= max_divisor_ / 2; v >>= 1) {
        divisor <<= 1;
      }
    }
    any_divisor_ = any_divisor_ || divisor != 1;
    gcd_ += rows * bit_width(range / divisor) / 8 + 16;
    ++chunks_;
    count_ = 0;
  }

  std::size_t lane_bytes_;
  unsigned __int128 max_divisor_;
  __int128 lo_{0};
  __int128 hi_{0};
  __int128 first_{0};
  unsigned __int128 diff_or_{0};
  int pow5_{0};
  std::size_t count_{0};
  std::size_t chunks_{0};
  bool any_divisor_{false};
  double plain_{0};
  double gcd_{0};
};

/// Integer-valued columns (integers, decimals up to 64 bits, dates and times) choose
/// between bitpack, delta -> bitpack and delta -> rle -> bitpack by estimating each one's
/// size on a prefix sample. Sorted keys, which often reach a spill still in order, pack
/// far smaller as differences, and runs of equal keys smaller still as runs. The sample
/// is bounded (kIntegerSampleRows), so estimating it on the host costs little next to
/// the GPU encode that follows. Each bitpack of the chosen plan detects its per-chunk
/// divisor only where the sample says that pays.
std::string integer_plan(cudf::column_view const& column, ::cuda::stream_ref stream, plan_use use)
{
  auto const width = cudf::size_of(column.type());
  auto const rows  = static_cast<std::size_t>(std::min(column.size(), kIntegerSampleRows));
  std::vector<std::uint8_t> raw(rows * width);
  CUDF_CUDA_TRY(cudaMemcpyAsync(raw.data(),
                                column.head<std::uint8_t>() + column.offset() * width,
                                raw.size(),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();

  bool const is_unsigned = cudf::is_unsigned(column.type());
  auto const shift       = 64 - 8 * static_cast<int>(width);
  bitpack_size_estimate values{width};
  bitpack_size_estimate deltas{width};
  bitpack_size_estimate run_lengths{sizeof(std::int32_t)};  // rle stores its run counts as int32
  bitpack_size_estimate run_values{width};
  __int128 previous      = 0;
  __int128 run_value     = 0;
  std::size_t run_length = 0;
  for (std::size_t i = 0; i < rows; ++i) {
    // Widened to 128 bits so differences cannot overflow.
    std::uint64_t bits = 0;
    std::memcpy(&bits, raw.data() + i * width, width);
    __int128 const value =
      is_unsigned ? static_cast<__int128>(bits) : static_cast<std::int64_t>(bits << shift) >> shift;
    // The first value is its own difference, as delta stores it.
    __int128 const delta = i == 0 ? value : value - previous;
    previous             = value;
    values.push(value);
    deltas.push(delta);
    if (run_length > 0 && delta == run_value) {
      ++run_length;
      continue;
    }
    if (run_length > 0) {
      run_lengths.push(static_cast<__int128>(run_length));
      run_values.push(run_value);
    }
    run_value  = delta;
    run_length = 1;
  }
  run_lengths.push(static_cast<__int128>(run_length));
  run_values.push(run_value);

  auto const bitpack  = values.finish();
  auto const delta    = deltas.finish();
  auto const runs     = run_lengths.finish();
  auto const run_vals = run_values.finish();
  auto const rle      = runs.bytes() + run_vals.bytes();
  auto const rle_plan = [&] {
    return "input -> delta -> differences\n"
           "delta.differences -> rle -> runs, values\n" +
           bitpack_line("delta.differences.runs", runs.use_gcd()) +
           bitpack_line("delta.differences.values", run_vals.use_gcd());
  };
  auto const delta_plan = [&] {
    return "input -> delta -> differences\n" + bitpack_line("delta.differences", delta.use_gcd());
  };
  if (use == plan_use::pin) {
    bool const take_delta = delta.bytes() < kMinDeltaSaving * bitpack.bytes();
    auto const filterable = take_delta ? delta.bytes() : bitpack.bytes();
    auto const sample     = static_cast<double>(rows * width);
    if (filterable - rle >= kMinPinRleSavingOfColumn * sample) { return rle_plan(); }
    return take_delta ? delta_plan() : bitpack_line("input", bitpack.use_gcd());
  }
  if (rle < kMinDeltaSaving * std::min(bitpack.bytes(), delta.bytes())) { return rle_plan(); }
  if (delta.bytes() < kMinDeltaSaving * bitpack.bytes()) { return delta_plan(); }
  return bitpack_line("input", bitpack.use_gcd());
}

/// Bytes of characters strings @p column spans. Synchronizes @p stream.
/// Where @p column's rows' characters start in its chars, and how many there are.
/// Synchronizes @p stream.
std::pair<std::int64_t, std::int64_t> string_char_range(cudf::column_view const& column,
                                                        ::cuda::stream_ref stream)
{
  cudf::strings_column_view const strings(column);
  if (strings.size() == 0) { return {0, 0}; }
  auto const offsets = strings.offsets();
  auto const first   = static_cast<std::size_t>(strings.offset());
  auto const last    = first + static_cast<std::size_t>(strings.size());
  auto span          = [&](auto const* data) {
    using offset_type = std::remove_cv_t<std::remove_pointer_t<decltype(data)>>;
    offset_type ends[2];
    try {
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        &ends[0], data + first, sizeof(offset_type), cudaMemcpyDeviceToHost, stream.get()));
      CUDF_CUDA_TRY(cudaMemcpyAsync(
        &ends[1], data + last, sizeof(offset_type), cudaMemcpyDeviceToHost, stream.get()));
    } catch (...) {
      // A copy already queued still writes to `ends`.
      (void)cudaStreamSynchronize(stream.get());
      throw;
    }
    stream.sync();
    return std::pair{static_cast<std::int64_t>(ends[0]),
                     static_cast<std::int64_t>(ends[1] - ends[0])};
  };
  return offsets.type().id() == cudf::type_id::INT64 ? span(offsets.data<std::int64_t>())
                                                     : span(offsets.data<std::int32_t>());
}

std::int64_t string_bytes(cudf::column_view const& column, ::cuda::stream_ref stream)
{
  return string_char_range(column, stream).second;
}

/// Whether @p column is dictionary-encoded strings, which a dictionary plan takes as they are.
bool is_string_dictionary(cudf::column_view const& column)
{
  return column.type().id() == cudf::type_id::DICTIONARY32 &&
         cudf::dictionary_column_view(column).keys().type().id() == cudf::type_id::STRING;
}

/// Whether default_plan stores @p column as is, which its type and size alone decide.
bool always_stored(cudf::column_view const& column)
{
  if (column.type().id() == cudf::type_id::STRING) { return column.size() < kMinDictionaryRows; }
  if (is_string_dictionary(column)) { return false; }
  return !cudf::is_fixed_width(column.type()) ||
         static_cast<std::size_t>(column.size()) * cudf::size_of(column.type()) >
           kMaxBitpackColumnBytes;
}

/// The prefix of string column @p column that default_plan samples. A prefix is a cheap and, for
/// batches built from scans and joins, representative sample; a wrong guess costs ratio, never
/// correctness.
cudf::column_view string_sample(cudf::column_view const& column, ::cuda::stream_ref stream)
{
  auto const sample_rows = std::min(column.size(), kDictionarySampleRows);
  return cudf::slice(column, {0, sample_rows}, stream).front();
}

/// Whether the sample of string column @p column has values short enough to go to ans alone
/// when it spills. Synchronizes @p stream.
bool short_strings(cudf::column_view const& column, ::cuda::stream_ref stream)
{
  auto const sample     = string_sample(column, stream);
  auto const valid_rows = sample.size() - sample.null_count();
  if (valid_rows == 0) { return false; }
  // A null row spans no characters, so the sample's bytes are its offsets' span.
  auto const bytes = string_bytes(sample, stream);
  return static_cast<double>(bytes) <= kMaxAnsOnlyAverageBytes * valid_rows;
}

std::string default_plan(cudf::column_view const& column, ::cuda::stream_ref stream, plan_use use)
{
  if (always_stored(column)) { return kStoredPlan; }
  if (is_string_dictionary(column)) { return kDictionaryPlan; }
  if (column.type().id() == cudf::type_id::STRING) {
    // The dictionary encode's scratch is a spill's concern; a pinned column keeps the
    // dictionary that equality filters read the keys of.
    if (use == plan_use::spill && short_strings(column, stream)) { return kStringSplitPlan; }
    auto const sample      = string_sample(column, stream);
    auto const sample_rows = sample.size();
    auto const distinct    = cudf::distinct_count(
      sample, cudf::null_policy::INCLUDE, cudf::nan_policy::NAN_IS_VALID, stream);
    return static_cast<double>(distinct) <= kMaxDictionaryDistinctFraction * sample_rows
             ? kDictionaryPlan
           : use == plan_use::pin ? kStringSplitRawCharsPlan
                                  : kStringSplitPlan;
  }
  auto const type = column.type();
  bool const integer_valued =
    cudf::is_integral_not_bool(type) || cudf::is_chrono(type) || cudf::is_fixed_point(type);
  if (integer_valued && cudf::size_of(type) <= sizeof(std::int64_t) && column.size() > 0) {
    return integer_plan(column, stream, use);
  }
  return kBitpackPlan;
}

/// A token naming the dictionary keys simpatico caches for one entry of the plan cache.
std::uint64_t next_dictionary_keys_token()
{
  static std::atomic<std::uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

/// Dictionary plan @p plan keyed by @p token: its encode caches the keys it encodes with under
/// the token, and later encodes of the same plan start from them.
std::string with_dictionary_keys(std::string plan, std::uint64_t token)
{
  plan.insert(plan.find(" -> keys_offsets"), "(keys=" + std::to_string(token) + ")");
  return plan;
}

/// kOnPairStringPlan encoding with the OnPair dictionary simpatico caches under @p token.
std::string with_onpair_dictionary(std::uint64_t token)
{
  std::string plan = kOnPairStringPlan;
  plan.insert(plan.find("onpair_strings") + std::string_view("onpair_strings").size(),
              "(dict=" + std::to_string(token) + ")");
  return plan;
}

/// Whether @p column could encode with an OnPair dictionary instead of @p plan: its plan is
/// ans and its strings average more than a byte. Synchronizes @p stream.
bool onpair_candidate(cudf::column_view const& column,
                      std::string const& plan,
                      ::cuda::stream_ref stream)
{
  if (plan != kStringSplitPlan || column.type().id() != cudf::type_id::STRING) { return false; }
  auto const rows = column.size() - column.null_count();
  if (rows == 0) { return false; }
  return static_cast<double>(string_bytes(column, stream)) > kMaxAnsOnlyAverageBytes * rows;
}

/// A host sample of @p column's characters to train an OnPair dictionary on. Synchronizes
/// @p stream.
simpatico::onpair_training_sample onpair_training_sample(cudf::column_view const& column,
                                                         ::cuda::stream_ref stream)
{
  auto const [first, bytes] = string_char_range(column, stream);
  auto const* chars =
    reinterpret_cast<std::uint8_t const*>(cudf::strings_column_view(column).chars_begin(stream));
  return simpatico::sample_onpair_training_data(
    chars + first, static_cast<std::size_t>(bytes), simpatico::onpair_encoder_config{}, stream);
}

/// The plan the cache keeps for a column @p plan, keyed by @p keys when nonzero, encoded to
/// @p encoded.
std::string plan_to_reuse(std::string const& plan,
                          std::uint64_t keys,
                          simpatico::compressed_column const& encoded)
{
  if (plan != kDictionaryPlan || encoded.plan_tree == nullptr) { return plan; }
  // The keys are exact where the plan's sample was not, so they decide whether the same
  // column of the next batches may skip the dictionary's distinct-count check.
  auto const count = simpatico::probe_column(*encoded.plan_tree).dictionary_key_count;
  if (!count.has_value() || static_cast<double>(*count) > kMaxDictionaryDistinctFraction *
                                                            static_cast<double>(encoded.num_rows)) {
    return plan;
  }
  return keys != 0 && simpatico::find_cached_dictionary_keys(keys) != nullptr
           ? with_dictionary_keys(kDictionaryLowcardPlan, keys)
           : kDictionaryLowcardPlan;
}
}  // namespace

namespace {
thread_local scoped_spill_release* t_spill_release = nullptr;
}  // namespace

scoped_spill_release::scoped_spill_release(cucascade::mutable_data_batch&& batch) noexcept
  : _batch(std::move(batch)),
    _source(_batch.get_data()),
    _previous(std::exchange(t_spill_release, this))
{
}

scoped_spill_release::~scoped_spill_release() { t_spill_release = _previous; }

scoped_spill_release* scoped_spill_release::current() noexcept { return t_spill_release; }

std::string default_spill_plan(cudf::column_view const& column, ::cuda::stream_ref stream)
{
  return default_plan(column, stream, plan_use::spill);
}

std::string default_pin_plan(cudf::column_view const& column, ::cuda::stream_ref stream)
{
  return default_plan(column, stream, plan_use::pin);
}

// A column that encodes larger than it is stored as is, in at most four buffers (null mask,
// keys offsets, keys chars and indices for DICTIONARY32) that each start at a multiple of the
// payload alignment; narrow DICTIONARY32 indices widen to INT32 when stored.
std::size_t spill_staging_bytes(std::vector<std::size_t> const& column_bytes)
{
  constexpr std::size_t kStoredPadding = 4 * (simpatico::payload_buffer_alignment - 1);
  std::size_t total                    = 0;
  for (std::size_t const bytes : column_bytes) {
    total += bytes + kStoredPadding;
  }
  return total;
}

std::size_t spill_staging_bytes(cudf::table_view const& view,
                                std::vector<std::size_t> const& column_bytes)
{
  std::size_t total = spill_staging_bytes(column_bytes);
  for (std::size_t i = 0; i < column_bytes.size(); ++i) {
    auto const col = view.column(static_cast<cudf::size_type>(i));
    if (col.type().id() == cudf::type_id::DICTIONARY32 && col.size() > 0) {
      auto const index_bytes = cudf::size_of(cudf::dictionary_column_view(col).indices().type());
      if (index_bytes < sizeof(std::int32_t)) {
        total += static_cast<std::size_t>(col.size()) * (sizeof(std::int32_t) - index_bytes);
      }
    }
  }
  return total;
}

}  // namespace sirius::compression

namespace sirius {

namespace {

using compression::spill_compression_declined;

std::string join_plans(std::vector<std::string> const& plans)
{
  std::string joined;
  for (std::size_t i = 0; i < plans.size(); ++i) {
    if (i > 0) { joined += "---\n"; }
    joined += plans[i];
  }
  return joined;
}

/// A batch encoded on the device, ready to be staged to host memory or a file. The
/// payload buffers belong to @c table and stay valid while it lives.
struct encoded_batch {
  simpatico::compressed_table table;
  std::vector<std::uint8_t> header;
  std::vector<simpatico::payload_buffer_ref> buffers;
  std::uint64_t payload_bytes{0};
  std::size_t uncompressed_bytes{0};
  std::int64_t num_rows{0};
  std::size_t num_columns{0};
  /// Whether each column went to a column_stager as it encoded, leaving @c table and
  /// @c buffers empty.
  bool staged{false};
  /// Whether the batch's table was taken from its representation, which no longer holds it.
  bool released{false};
};

/**
 * @brief Takes a released batch's columns off the device as they encode.
 *
 * reserve() claims, before the batch is released, room for payloads of the given bytes in
 * all, and throws when it cannot. stage() enqueues on its stream copies of a column's buffers,
 * described by its record, which are freed after them in stream order, and sets where the
 * column's payload starts in @c offsets. restore() decodes a staged column back to the device.
 */
struct column_stager {
  std::function<void(std::size_t payload_bytes)> reserve;
  std::function<void(std::size_t column,
                     simpatico::compressed_column_record const& record,
                     ::cuda::stream_ref stream)>
    stage;
  std::function<std::unique_ptr<cudf::column>(std::size_t column,
                                              simpatico::compressed_column_record const& record,
                                              ::cuda::stream_ref stream)>
    restore;
  std::vector<std::uint64_t> const* offsets{nullptr};
};

/// Workers a spilled batch's columns encode on, shared by every downgrade thread. A column's
/// encode waits on its stream whenever it reads a device value, so columns overlap only on
/// threads of their own; past 8, they contend more than they overlap.
constexpr std::size_t kColumnEncodeWorkers = 8;

exec::static_thread_pool& column_encode_pool()
{
  static exec::static_thread_pool pool(kColumnEncodeWorkers, "spill_encode");
  return pool;
}

/// The calling encode worker's stream on the current device.
::cuda::stream_ref encode_worker_stream()
{
  return ::cuda::stream_ref{simpatico::thread_device_stream_pool(1).streams.front()};
}

/// @p fraction of @p bytes, or nothing when that is more than a reservation can ask for.
std::optional<std::size_t> scaled_bytes(double fraction, std::size_t bytes)
{
  auto const scaled = fraction * static_cast<double>(bytes);
  // The size_t maximum rounds up to 2^64, the first value past its range.
  if (!(scaled < static_cast<double>(std::numeric_limits<std::size_t>::max()))) {
    return std::nullopt;
  }
  return static_cast<std::size_t>(scaled);
}

/// Device bytes @p column holds. Synchronizes @p stream for a column of strings.
std::size_t column_device_bytes(cudf::column_view const& column, ::cuda::stream_ref stream)
{
  auto const rows = static_cast<std::size_t>(column.size());
  std::size_t bytes =
    column.nullable() ? cudf::bitmask_allocation_size_bytes(column.size()) : std::size_t{0};
  if (column.type().id() == cudf::type_id::STRING) {
    cudf::strings_column_view const strings(column);
    if (rows == 0) { return bytes; }
    return bytes + (rows + 1) * cudf::size_of(strings.offsets().type()) +
           static_cast<std::size_t>(compression::string_bytes(column, stream));
  }
  if (cudf::is_fixed_width(column.type())) { return bytes + rows * cudf::size_of(column.type()); }
  if (column.type().id() == cudf::type_id::DICTIONARY32) {
    cudf::dictionary_column_view const dictionary(column);
    return bytes + rows * cudf::size_of(dictionary.indices().type()) +
           column_device_bytes(dictionary.keys(), stream);
  }
  return bytes;
}

/// Bytes of the largest of a batch's columns, which a released batch encodes only if it could
/// reserve the headroom of: a released column's memory returns as it encodes, so the largest
/// one encodes once the others are gone.
std::size_t largest_column_bytes(std::vector<std::size_t> const& column_bytes)
{
  if (column_bytes.empty()) { return 0; }
  return std::max<std::size_t>(1, *std::max_element(column_bytes.begin(), column_bytes.end()));
}

/// What encode_columns_on_workers left of each column.
struct column_encodes {
  std::vector<simpatico::compressed_column> encoded;
  /// Whether each column went to the column_stager, leaving its entry in @c encoded empty.
  std::vector<char> staged;
  /// The first column's failure, or null.
  std::exception_ptr error;
};

/// The columns of released batches encoding under a reservation, across every spill, per device.
/// Their reservations return to the pool within milliseconds, so a spill short of headroom for
/// its largest column waits for one of them rather than spilling uncompressed.
class encoding_columns {
 public:
  static encoding_columns& get()
  {
    static encoding_columns columns;
    return columns;
  }

  void started(int device)
  {
    std::lock_guard lock(mutex_);
    ++encoding_[device];
  }

  void finished(int device)
  {
    {
      std::lock_guard lock(mutex_);
      --encoding_[device];
      ++finished_;
    }
    changed_.notify_all();
  }

  /// Calls @p try_reserve until it returns a reservation, waiting between attempts for a column
  /// on @p device to finish, while one is encoding and until @p timeout has passed.
  template <typename Fn>
  std::unique_ptr<cucascade::memory::reservation> reserve(int device,
                                                          std::chrono::milliseconds timeout,
                                                          Fn&& try_reserve)
  {
    auto const deadline = std::chrono::steady_clock::now() + timeout;
    auto reservation    = try_reserve();
    std::unique_lock lock(mutex_);
    while (reservation == nullptr && encoding_[device] > 0) {
      auto const seen = finished_;
      if (!changed_.wait_until(lock, deadline, [&] { return finished_ != seen; })) { break; }
      lock.unlock();
      reservation = try_reserve();
      lock.lock();
    }
    return reservation;
  }

 private:
  std::mutex mutex_;
  std::condition_variable changed_;
  std::map<int, std::size_t> encoding_;
  std::uint64_t finished_ = 0;
};

/// How long a released batch waits for other spills' columns to return the headroom its largest
/// column needs, before it spills uncompressed.
constexpr std::chrono::milliseconds kHeadroomWait{20};

/// The reservation a released batch's column @p i starts under, or null when none can be made.
using column_reserve_fn =
  std::function<std::unique_ptr<cucascade::memory::reservation>(std::size_t column)>;

/// Encodes each column of @p view with its plan on the encode workers, on GPU @p device, in
/// @p order, column i under @p reservations[i] when it holds one. A worker chooses the default
/// spill plan of a column whose entry in @p plans is empty or, with @p scope, the plan or
/// OnPair dictionary the column cache holds for it (see spill_column_cache). With @p release,
/// column i is freed as soon as it encodes, a column whose encode fails is stored as is, and the
/// first failure is returned, leaving a column that did not encode in @p release; otherwise it is
/// rethrown once every column has finished. With @p reserve, column i starts under the
/// reservation it makes for it, once it can make one or no other column is encoding, and a
/// column that gets none is stored as is. With a nonzero @p budget, a column starts only once the
/// @p column_bytes of those still encoding leave room for its own, or none is. Column i's
/// header record goes to @p records[i]. With @p stage, the column goes to @p stage too, and
/// the encoded column is dropped, leaving its entry empty.
column_encodes encode_columns_on_workers(
  cudf::table_view const& view,
  int device,
  std::vector<std::string>& plans,
  std::vector<std::size_t> const& order,
  std::vector<std::size_t> const& column_bytes,
  std::size_t budget,
  column_reserve_fn const& reserve,
  std::vector<std::unique_ptr<cucascade::memory::reservation>>& reservations,
  cucascade::memory::reservation_aware_resource_adaptor& gpu_mr,
  std::vector<std::unique_ptr<cudf::column>>* release,
  std::vector<simpatico::compressed_column_record>& records,
  compression::column_scope const* scope,
  column_stager const* stage)
{
  auto const n = static_cast<std::size_t>(view.num_columns());
  column_encodes out{std::vector<simpatico::compressed_column>(n), std::vector<char>(n, 0), {}};
  auto& encoded = out.encoded;
  std::vector<std::exception_ptr> errors(n);
  std::latch done(static_cast<std::ptrdiff_t>(n));
  std::mutex in_flight_mutex;
  std::condition_variable column_finished;
  std::size_t in_flight_bytes = 0;
  std::size_t encoding        = 0;
  auto const mr               = ::cuda::mr::device_resource_ref{gpu_mr};
  auto const finish           = [&](std::size_t i) {
    if (budget > 0 || reserve) {
      {
        std::lock_guard lock(in_flight_mutex);
        if (budget > 0) { in_flight_bytes -= column_bytes[i]; }
        if (reserve) { --encoding; }
      }
      column_finished.notify_one();
    }
    if (reserve) { encoding_columns::get().finished(device); }
    done.count_down();
  };
  auto const store = [&](std::size_t i, ::cuda::stream_ref stream) {
    auto& column = (*release)[i];
    encoded[i]   = simpatico::store_column(column, stream, mr);
    column.reset();
  };
  auto const encode_column = [&](std::size_t i) {
    absl::Cleanup const finished = [&] { finish(i); };
    std::optional<::cuda::stream_ref> lane;
    try {
      rmm::cuda_set_device_raii const on_device{rmm::cuda_device_id{device}};
      lane                       = encode_worker_stream();
      auto const stream          = *lane;
      bool const no_headroom     = reserve && reservations[i] == nullptr;
      bool attached              = false;
      std::size_t reserved_bytes = 0;
      auto const detach_now      = [&] {
        if (!attached) { return; }
        attached = false;
        // cuCascade updates the peak before allocation. A rejected request still contributes.
        spill::io_stats::get().record_encode(reserved_bytes,
                                             gpu_mr.get_peak_allocated_bytes(stream));
        gpu_mr.reset_stream_reservation(stream);
      };
      absl::Cleanup const detach = [&] { detach_now(); };
      auto const column          = cudf::table_view{{view.column(static_cast<cudf::size_type>(i))}};
      // Whether the column's plan came from the cache, or was chosen here and may go to it.
      bool reused = false, chosen = false;
      // The token of the keys a chosen dictionary plan caches for the batches that reuse it.
      std::uint64_t keys = 0;
      // The token of the OnPair dictionary the column encodes with (leased from cache).
      std::uint64_t onpair            = 0;
      auto& cache                     = compression::column_cache();
      absl::Cleanup const drop_onpair = [&] {
        if (onpair != 0) { cache.release_onpair_token(onpair); }
      };
      std::optional<compression::column_key> key;
      if (scope != nullptr) { key = scope->key(i); }
      try {
        if (reservations[i] != nullptr) {
          reserved_bytes = reservations[i]->size();
          attached       = gpu_mr.attach_reservation_to_tracker(stream, std::move(reservations[i]));
          if (!attached) {
            throw compression::spill_compression_declined(
              "the allocation tracker already holds a reservation",
              spill::encode_outcome::tracker_busy);
          }
        }
        if (no_headroom) {
          throw compression::spill_compression_declined("no GPU headroom for the encode",
                                                        spill::encode_outcome::no_headroom);
        }
        if (plans[i].empty()) {
          nvtx_scoped_range plan_range{"spill_encode::plan"};
          auto const& values = column.column(0);
          // Short strings take ans alone, whatever plan a batch of longer ones left.
          bool const short_values = values.type().id() == cudf::type_id::STRING &&
                                    !compression::always_stored(values) &&
                                    compression::short_strings(values, stream);
          if (key && !short_values && !compression::always_stored(values)) {
            auto [plan, token] = cache.lookup(*key, scope->onpair);
            if (token != 0) {
              onpair   = token;
              plans[i] = compression::with_onpair_dictionary(onpair);
            } else if (plan) {
              plans[i] = std::move(*plan);
              reused   = true;
            }
          }
          if (plans[i].empty()) {
            plans[i] = compression::default_spill_plan(values, stream);
            chosen   = key && !short_values && plans[i] != compression::kStoredPlan;
            if (chosen && plans[i] == compression::kDictionaryPlan &&
                values.type().id() == cudf::type_id::STRING) {
              keys = compression::next_dictionary_keys_token();
            }
          }
          if (onpair == 0 && key && scope->onpair && cache.needs_onpair_training(*key) &&
              compression::onpair_candidate(values, plans[i], stream)) {
            cache.train_onpair(*key, compression::onpair_training_sample(values, stream));
          }
        }
        encoded[i] =
          std::move(simpatico::compress_with_plan(
                      column,
                      keys != 0 ? compression::with_dictionary_keys(plans[i], keys) : plans[i],
                      stream,
                      mr,
                      {})
                      .columns.front());
      } catch (std::exception const& e) {
        if (reused) { cache.reused(*key, std::nullopt); }
        if (onpair != 0) { cache.onpair_encoded(*key, std::exchange(onpair, 0), std::nullopt); }
        reused = chosen = false;
        if (release == nullptr) { throw; }
        SIRIUS_LOG_DEBUG("[spill_compression] storing column {} as is: {}", i, e.what());
        store(i, stream);
      }
      detach_now();
      nvtx_scoped_range stage_range{"spill_encode::stage"};
      auto const record = [&] {
        auto const error =
          simpatico::build_compressed_column_record(encoded[i], records[i], stream);
        if (!error.empty()) {
          throw std::runtime_error("build_compressed_column_record: " + error);
        }
      };
      record();
      if (reused || chosen || onpair != 0) {
        auto const ratio = static_cast<double>(records[i].payload_bytes) /
                           static_cast<double>(std::max<std::size_t>(1, column_bytes[i]));
        if (onpair != 0) {
          cache.onpair_encoded(*key, std::exchange(onpair, 0), ratio);
        } else if (reused) {
          cache.reused(*key, ratio);
        } else {
          cache.chosen(*key, compression::plan_to_reuse(plans[i], keys, encoded[i]), ratio);
        }
      }
      if (release != nullptr && (*release)[i] && records[i].payload_bytes > column_bytes[i]) {
        // A released batch spills at most its own bytes, which the staging holds.
        store(i, stream);
        record();
      }
      // With no reservation attached, the free is not credited to this column's.
      if (release != nullptr) { (*release)[i].reset(); }
      if (stage != nullptr) {
        stage->stage(i, records[i], stream);
        stream.sync();
        out.staged[i] = 1;
        encoded[i]    = {};
      }
    } catch (...) {
      errors[i] = std::current_exception();
      // Copies of the encoded column may still be queued.
      if (lane) { (void)cudaStreamSynchronize(lane->get()); }
    }
  };
  for (std::size_t k = 0; k < order.size(); ++k) {
    auto const i = order[k];
    // What column i acquired before it reached a worker, which owns it from then on.
    bool budgeted = false, counted = false;
    try {
      {
        std::unique_lock lock(in_flight_mutex);
        if (budget > 0) {
          column_finished.wait(lock, [&] {
            return in_flight_bytes == 0 || in_flight_bytes + column_bytes[i] <= budget;
          });
          in_flight_bytes += column_bytes[i];
          budgeted = true;
        }
        if (reserve) {
          // A finished column returns its memory and its reservation.
          while ((reservations[i] = reserve(i)) == nullptr && encoding > 0) {
            column_finished.wait(lock);
          }
          ++encoding;
          counted = true;
          encoding_columns::get().started(device);
        }
      }
      column_encode_pool().schedule([&encode_column, i] { encode_column(i); });
    } catch (...) {
      // Column i and the rest fail here; the accepted ones finish before the state they share
      // goes.
      auto const error = std::current_exception();
      {
        std::lock_guard lock(in_flight_mutex);
        if (budgeted) { in_flight_bytes -= column_bytes[i]; }
        if (counted) { --encoding; }
      }
      if (counted) { encoding_columns::get().finished(device); }
      for (std::size_t rest = k; rest < order.size(); ++rest) {
        errors[order[rest]] = error;
        done.count_down();
      }
      break;
    }
  }
  done.wait();
  for (auto const& error : errors) {
    if (error) {
      out.error = error;
      break;
    }
  }
  if (out.error && release == nullptr) { std::rethrow_exception(out.error); }
  return out;
}

std::string describe(std::exception_ptr const& error)
{
  try {
    std::rethrow_exception(error);
  } catch (std::exception const& e) {
    return e.what();
  } catch (...) {
    return "unknown error";
  }
}

/// Rebuild a released batch's table: column i from @p columns[i] when it was not freed, from
/// where @p stage staged it, or from its encoded form on the device. Synchronizes @p stream.
std::unique_ptr<cudf::table> restore_released(
  std::vector<std::unique_ptr<cudf::column>>& columns,
  column_encodes& encodes,
  std::vector<simpatico::compressed_column_record> const& records,
  column_stager const* stage,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  nvtx_scoped_range nvtx_range{"sirius::compression::spill_restore"};
  std::vector<std::unique_ptr<cudf::column>> restored(columns.size());
  for (std::size_t i = 0; i < columns.size(); ++i) {
    if (columns[i]) {
      restored[i] = std::move(columns[i]);
    } else if (i < encodes.staged.size() && encodes.staged[i]) {
      restored[i] = stage->restore(i, records[i], stream);
    } else if (i < encodes.encoded.size() && encodes.encoded[i].plan_tree) {
      simpatico::compressed_table one;
      one.columns.push_back(std::move(encodes.encoded[i]));
      restored[i] = std::move(simpatico::decompress(one, stream, mr)->release().front());
    } else {
      throw std::runtime_error("column " + std::to_string(i) + " was lost");
    }
  }
  stream.sync();
  return std::make_unique<cudf::table>(std::move(restored));
}

/// Leave in @p grant the table @p restore rebuilds, and throw spill_source_released for the
/// failure @p what.
[[noreturn]] void fail_released(compression::scoped_spill_release& grant,
                                std::string what,
                                std::function<std::unique_ptr<cudf::table>()> const& restore)
{
  try {
    grant.set_restored(restore());
  } catch (std::exception const& e) {
    what += "; restoring the batch failed: ";
    what += e.what();
  }
  throw compression::spill_source_released("spill failed after the batch was released: " + what);
}

std::vector<std::string> column_names(std::size_t num_columns)
{
  std::vector<std::string> names;
  names.reserve(num_columns);
  for (std::size_t i = 0; i < num_columns; ++i) {
    names.push_back("c" + std::to_string(i));
  }
  return names;
}

/// Encode @p source with its default plans. Throws spill_compression_declined when the
/// encode cannot get its headroom or does not save enough; any other exception is a
/// failure the caller treats the same way. With @p grant, under per-thread tracking, a batch
/// that owns its table gives it up to free each column as soon as it encodes, which @p grant
/// records, and the columns go to @p stage, when set, as they encode; a failure after that
/// throws spill_source_released, with the table rebuilt from what was encoded and what was not
/// yet freed left in @p grant when it could be.
encoded_batch encode_for_spill(cucascade::gpu_table_representation& source,
                               ::cuda::stream_ref stream,
                               compression::scoped_spill_release* grant,
                               column_stager const* stage = nullptr)
{
  nvtx_scoped_range nvtx_range{"sirius::compression::spill_encode"};
  source.wait_for_writer(stream);
  auto const settings = compression::get_spill_compression_settings();
  auto const view     = source.get_table_view();

  encoded_batch out;
  out.uncompressed_bytes = source.get_size_in_bytes();
  out.num_rows           = view.num_rows();
  out.num_columns        = static_cast<std::size_t>(view.num_columns());

  auto& space        = source.get_memory_space();
  auto* const gpu_mr = space.get_memory_resource_of<cucascade::memory::Tier::GPU>();
  if (gpu_mr == nullptr) { throw std::logic_error("spill encode: GPU space has no allocator"); }
  // A reservation covers the allocations of the stream it is attached to, or of the
  // calling thread under per-thread tracking. Only in the latter case does it also
  // cover the stream pool the column-parallel encode runs on, so per-stream tracking
  // encodes on `stream` alone.
  auto const per_thread =
    memory::sirius_memory_reservation_manager::gpu_allocation_tracking_scope(space) ==
    cucascade::memory::reservation_aware_resource_adaptor::AllocationTrackingScope::PER_THREAD;

  for (cudf::size_type i = 0; i < view.num_columns(); ++i) {
    auto const type = view.column(i).type();
    auto const col  = view.column(i);
    bool const unsupported_dict =
      type.id() == cudf::type_id::DICTIONARY32 &&
      (!compression::is_string_dictionary(col) ||
       cudf::dictionary_column_view(col).keys().null_count() > 0 ||
       (col.size() > 0 && cudf::dictionary_column_view(col).keys().size() == 0));
    if (!simpatico::has_serialization_tag(type) || unsupported_dict) {
      throw spill_compression_declined("column " + std::to_string(i) + " has type " +
                                         std::to_string(static_cast<int>(type.id())) +
                                         ", which the spill format cannot record",
                                       spill::encode_outcome::small_saving);
    }
  }

  // The encoder allocates from the same GPU pool the batch is being evicted from, so
  // it runs only under a reservation of its headroom, which keeps it from taking
  // memory that other tasks are about to reserve. Under per-thread tracking each column
  // encodes on a worker under its own share of it, taken below.
  bool reserved              = false;
  std::size_t reserved_bytes = 0;
  auto const reserve_bytes = scaled_bytes(settings.encode_reserve_fraction, out.uncompressed_bytes);
  if (settings.encode_reserve_fraction > 0.0 && !per_thread) {
    if (!reserve_bytes) {
      throw spill_compression_declined("no GPU headroom for the encode",
                                       spill::encode_outcome::no_headroom);
    }
    auto reservation = space.make_reservation_or_null(*reserve_bytes);
    if (!reservation) {
      throw spill_compression_declined(
        "no GPU headroom for a " + std::to_string(*reserve_bytes) + " byte encode",
        spill::encode_outcome::no_headroom);
    }
    if (!gpu_mr->attach_reservation_to_tracker(stream, std::move(reservation))) {
      throw spill_compression_declined("the allocation tracker already holds a reservation",
                                       spill::encode_outcome::tracker_busy);
    }
    reserved       = true;
    reserved_bytes = *reserve_bytes;
  }
  absl::Cleanup detach = [&] {
    if (!reserved) { return; }
    // cuCascade updates the peak before allocation. A rejected request still contributes to it.
    spill::io_stats::get().record_encode(reserved_bytes, gpu_mr->get_peak_allocated_bytes(stream));
    gpu_mr->reset_stream_reservation(stream);
  };

  auto const num_columns = static_cast<std::size_t>(view.num_columns());
  // Under per-thread tracking each column's plan is chosen on its encode worker, so the
  // columns' sampling overlaps.
  std::vector<std::string> plans(num_columns);
  bool all_stored = true;
  for (cudf::size_type i = 0; i < view.num_columns(); ++i) {
    all_stored = all_stored && compression::always_stored(view.column(i));
  }
  // Storing every column as is saves nothing, and the encode would still copy the batch.
  if (all_stored) {
    throw spill_compression_declined("no column of the batch compresses",
                                     spill::encode_outcome::small_saving);
  }

  auto const mr = ::cuda::mr::device_resource_ref{*gpu_mr};
  // Under per-thread tracking, filled in by the encode workers.
  std::vector<simpatico::compressed_column_record> records(num_columns);
  auto const scope = compression::make_column_scope(
    view, compression::current_spill_source(), settings.onpair_strings);

  std::vector<std::unique_ptr<cucascade::memory::reservation>> reservations(num_columns);
  std::vector<std::size_t> column_bytes(num_columns);
  {
    nvtx_scoped_range bytes_range{"spill_encode::column_bytes"};
    for (std::size_t i = 0; i < num_columns; ++i) {
      column_bytes[i] = column_device_bytes(view.column(static_cast<cudf::size_type>(i)), stream);
    }
  }

  auto const device = space.get_device_id();
  // Freeing each column as soon as it is encoded keeps the encode's peak to the working sets
  // of the columns encoding at once instead of the batch's compressed form, but leaves nothing
  // to spill uncompressed, so it runs only once nothing is left to decline. A batch viewing
  // memory it does not own would be copied by release_table.
  bool const release_early = grant != nullptr && per_thread && source.owns_table();
  if (per_thread && !release_early && settings.encode_reserve_fraction > 0.0) {
    nvtx_scoped_range reserve_range{"spill_encode::reserve"};
    for (std::size_t i = 0; i < num_columns; ++i) {
      auto const bytes = scaled_bytes(settings.encode_reserve_fraction, column_bytes[i]);
      if (bytes) { reservations[i] = space.make_reservation_or_null(*bytes); }
      if (!reservations[i]) {
        throw spill_compression_declined(
          "no GPU headroom for column " + std::to_string(i) + "'s encode",
          spill::encode_outcome::no_headroom);
      }
    }
  }
  if (release_early) {
    // Each column takes its share of the headroom as it starts, from what the columns
    // encoded before it returned, and one that gets none is stored as is.
    column_reserve_fn reserve;
    if (settings.encode_reserve_fraction > 0.0) {
      auto const largest =
        scaled_bytes(settings.encode_reserve_fraction, largest_column_bytes(column_bytes));
      if (!largest || encoding_columns::get().reserve(device, kHeadroomWait, [&] {
            return space.make_reservation_or_null(*largest);
          }) == nullptr) {
        throw spill_compression_declined("no GPU headroom for the encode of a " +
                                           std::to_string(largest_column_bytes(column_bytes)) +
                                           " byte column",
                                         spill::encode_outcome::no_headroom);
      }
      reserve = [&](std::size_t i) -> std::unique_ptr<cucascade::memory::reservation> {
        auto const bytes = scaled_bytes(settings.encode_reserve_fraction, column_bytes[i]);
        return bytes ? space.make_reservation_or_null(*bytes) : nullptr;
      };
    }
    if (stage != nullptr) { stage->reserve(compression::spill_staging_bytes(view, column_bytes)); }
    // The workers' streams are not ordered after `stream`, which the batch and the plan
    // sampling ran on.
    {
      nvtx_scoped_range sync_range{"spill_encode::sync"};
      stream.sync();
    }
    std::unique_ptr<cudf::table> table;
    try {
      table = source.release_table(stream);
    } catch (...) {
      // Rebinding takes the columns out before it allocates their new table, so a throw there
      // loses them: the batch then has nothing to spill or rebuild.
      if (source.get_table_view().num_columns() != static_cast<cudf::size_type>(num_columns)) {
        out.released = true;
        grant->set_released();
      }
      throw;
    }
    out.released = true;
    grant->set_released();
    auto columns = table->release();
    // Smallest first: a column's encode scratch scales with it, so the largest columns
    // encode once the rest of the batch is gone.
    std::vector<std::size_t> order(num_columns);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return columns[a]->alloc_size() < columns[b]->alloc_size();
    });
    column_encodes encodes;
    try {
      encodes = encode_columns_on_workers(view,
                                          device,
                                          plans,
                                          order,
                                          column_bytes,
                                          reserve ? 0 : largest_column_bytes(column_bytes),
                                          reserve,
                                          reservations,
                                          *gpu_mr,
                                          &columns,
                                          records,
                                          &scope,
                                          stage);
    } catch (...) {
      encodes.error = std::current_exception();
    }
    if (encodes.error) {
      // The rebuild draws on the headroom no column is left to use.
      reservations.clear();
      fail_released(*grant, describe(encodes.error), [&] {
        return restore_released(columns, encodes, records, stage, stream, mr);
      });
    }
    out.table.columns = std::move(encodes.encoded);
    if (stage != nullptr) {
      out.staged = true;
      out.table.columns.clear();
    }
  } else if (per_thread) {
    stream.sync();
    // Largest first, so the longest encodes start before the short ones fill the workers.
    std::vector<std::size_t> order(num_columns);
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
      return column_bytes[a] > column_bytes[b];
    });
    out.table.columns = encode_columns_on_workers(view,
                                                  device,
                                                  plans,
                                                  order,
                                                  column_bytes,
                                                  0,
                                                  {},
                                                  reservations,
                                                  *gpu_mr,
                                                  nullptr,
                                                  records,
                                                  &scope,
                                                  nullptr)
                          .encoded;
  } else {
    for (cudf::size_type i = 0; i < view.num_columns(); ++i) {
      plans[i] = compression::default_spill_plan(view.column(i), stream);
    }
    out.table = simpatico::compress_with_plan(view, join_plans(plans), stream, mr, {});
  }
  // The tracker counts from the attach, so this is the encode's own peak.
  std::size_t const encode_peak = reserved ? gpu_mr->get_peak_allocated_bytes(stream) : 0;

  if (per_thread) {
    std::span<std::uint64_t const> offsets;
    if (out.staged) { offsets = *stage->offsets; }
    out.header =
      simpatico::assemble_compressed_table_header(records, out.buffers, out.payload_bytes, offsets);
    // A staged column's device buffers are gone.
    if (out.staged) { out.buffers.clear(); }
  } else {
    auto const error = simpatico::build_compressed_table_header(
      out.table, out.header, out.buffers, out.payload_bytes, stream);
    if (!error.empty()) { throw std::runtime_error("build_compressed_table_header: " + error); }
  }

  auto const compressed_bytes = out.header.size() + out.payload_bytes;
  if (!release_early &&
      static_cast<double>(compressed_bytes) >
        settings.max_compressed_fraction * static_cast<double>(out.uncompressed_bytes)) {
    throw spill_compression_declined("compressed " + std::to_string(compressed_bytes) +
                                       " bytes of " + std::to_string(out.uncompressed_bytes),
                                     spill::encode_outcome::small_saving);
  }
  SIRIUS_LOG_DEBUG(
    "[spill_compression] compressed {} bytes to {} ({} rows, {} columns); encode peak {} bytes "
    "against a {} byte reservation",
    out.uncompressed_bytes,
    compressed_bytes,
    out.num_rows,
    view.num_columns(),
    encode_peak,
    reserve_bytes.value_or(0));
  return out;
}

/// Runs @p encode, the part of a conversion up to the encoded batch, and counts a throw of it as
/// a failure of the encoder. A decline is not one: whoever falls back counts it, with its reason.
template <typename Encode>
encoded_batch counting_encode_failure(Encode&& encode)
{
  try {
    return std::forward<Encode>(encode)();
  } catch (spill_compression_declined const&) {
    throw;
  } catch (...) {
    spill::io_stats::get().record_encode_failure();
    throw;
  }
}

/// Counts a failed store of an encoded batch. Constructed once the batch is encoded, it records
/// the failure when its scope is left by an exception.
class store_failure_scope {
 public:
  store_failure_scope() = default;
  ~store_failure_scope()
  {
    if (std::uncaught_exceptions() > _exceptions) {
      spill::io_stats::get().record_compressed_store_failure();
    }
  }
  store_failure_scope(const store_failure_scope&)            = delete;
  store_failure_scope& operator=(const store_failure_scope&) = delete;

 private:
  int _exceptions{std::uncaught_exceptions()};
};

/// The grant the calling thread holds for @p source, or null.
compression::scoped_spill_release* release_grant(cucascade::idata_representation const& source)
{
  auto* const grant = compression::scoped_spill_release::current();
  return grant != nullptr && grant->grants(source) ? grant : nullptr;
}

/// Makes @p gpu's device current while it lives; @p stream must be on that device.
class source_device {
 public:
  source_device(cucascade::gpu_table_representation const& gpu, ::cuda::stream_ref stream)
    : _guard{rmm::cuda_device_id{gpu.get_memory_space().get_device_id()}}
  {
    int stream_device = -1;
    CUCASCADE_CUDA_TRY(cudaStreamGetDevice(stream.get(), &stream_device));
    if (stream_device != gpu.get_memory_space().get_device_id()) {
      throw std::invalid_argument("compressed spill: stream belongs to a different GPU");
    }
  }

 private:
  rmm::cuda_set_device_raii _guard;
};

/// A file under the disk space's mount directory, deleted unless released.
class spill_file {
 public:
  explicit spill_file(cucascade::memory::memory_space const& disk_space)
    : _path(cucascade::memory::generate_disk_file_path(disk_space.get_disk_mount_path()))
  {
  }
  ~spill_file()
  {
    if (!_path.empty()) {
      std::error_code ec;
      std::filesystem::remove(_path, ec);
    }
  }
  spill_file(const spill_file&)            = delete;
  spill_file& operator=(const spill_file&) = delete;

  [[nodiscard]] std::string const& path() const noexcept { return _path; }
  [[nodiscard]] std::string release() noexcept { return std::exchange(_path, {}); }

 private:
  std::string _path;
};

/// gpu_table to compressed_host: encode on the device, stage the payload in pinned
/// blocks of the target host space.
std::unique_ptr<cucascade::idata_representation> compress_gpu_to_host(
  const cucascade::idata_representation& source,
  const cucascade::memory::memory_space* target_memory_space,
  ::cuda::stream_ref stream,
  cucascade::memory::reservation* reservation)
{
  nvtx_scoped_range nvtx_range{"sirius::compression::gpu_to_compressed_host"};
  auto* const grant = release_grant(source);
  // Only a granted spill changes the source, which its grantor holds exclusively.
  auto& gpu = const_cast<cucascade::gpu_table_representation&>(
    source.cast<cucascade::gpu_table_representation>());
  source_device const on_source_device{gpu, stream};
  auto* host_space = const_cast<cucascade::memory::memory_space*>(target_memory_space);
  auto* host_mr    = host_space->get_memory_resource_of<cucascade::memory::Tier::HOST>();
  if (host_mr == nullptr) {
    throw std::runtime_error("host space has no fixed_size_host_memory_resource");
  }

  // A released batch's columns are staged as they encode, so each one's device buffers go
  // before the rest of the batch encodes, packed one after another in one pinned allocation
  // claimed before the batch is released.
  auto const num_columns = static_cast<std::size_t>(gpu.get_table_view().num_columns());
  cucascade::memory::fixed_size_host_memory_resource::fixed_multiple_blocks_allocation staging;
  std::mutex staging_mutex;
  std::uint64_t staged_bytes = 0;
  std::vector<std::uint64_t> offsets(num_columns, 0);
  column_stager const stage{
    .reserve =
      [&](std::size_t bytes) {
        try {
          staging = host_mr->allocate_multiple_blocks(bytes, reservation);
        } catch (std::bad_alloc const& e) {
          throw spill_compression_declined(
            std::string("no pinned memory to stage the batch: ") + e.what(),
            spill::encode_outcome::no_headroom);
        }
      },
    .stage =
      [&](std::size_t column,
          simpatico::compressed_column_record const& record,
          ::cuda::stream_ref column_stream) {
        cuda::device_copy_batch copies;
        {
          std::lock_guard lock(staging_mutex);
          auto const offset = staged_bytes;
          auto const end    = offset + record.payload_bytes;
          if (end > staging->size_bytes() && !staging->grow_by(end - staging->size_bytes())) {
            throw std::runtime_error("no pinned memory to stage column " + std::to_string(column));
          }
          staged_bytes    = end;
          offsets[column] = offset;
          for (auto const& buffer : record.buffers) {
            if (buffer.size_bytes > 0 && buffer.device_ptr != nullptr) {
              add_device_to_pinned_blocks(copies,
                                          buffer.device_ptr,
                                          *staging,
                                          offset + buffer.offset,
                                          static_cast<std::size_t>(buffer.size_bytes));
            }
          }
          zero_pinned_payload_gaps(*staging, offset, record.buffers, record.payload_bytes);
        }
        CUDF_CUDA_TRY(copies.enqueue(column_stream));
      },
    .restore =
      [&](std::size_t column,
          simpatico::compressed_column_record const& record,
          ::cuda::stream_ref restore_stream) {
        std::vector<simpatico::payload_buffer_ref> buffers;
        std::uint64_t payload_bytes = 0;
        auto const header           = simpatico::assemble_compressed_table_header(
          std::span{&record, 1}, buffers, payload_bytes, std::span{&offsets[column], 1});
        auto const mr = ::cuda::mr::device_resource_ref{
          *gpu.get_memory_space().get_memory_resource_of<cucascade::memory::Tier::GPU>()};
        std::string error;
        auto const table = simpatico::read_compressed_table_from_memory(
          header,
          [&](std::uint64_t offset, std::size_t size, void* dst, ::cuda::stream_ref s) {
            copy_pinned_blocks_to_device(*staging, offset, dst, size, s);
          },
          restore_stream,
          mr,
          &error);
        if (!error.empty()) { throw std::runtime_error("restore: " + error); }
        return std::move(simpatico::decompress(table, restore_stream, mr)->release().front());
      },
    .offsets = &offsets};
  auto encoded =
    counting_encode_failure([&] { return encode_for_spill(gpu, stream, grant, &stage); });
  store_failure_scope const store_failure;

  auto blob           = std::make_shared<pinned_compressed_blob>();
  blob->payload_bytes = encoded.payload_bytes;
  if (encoded.staged) {
    staging->trim_to(staged_bytes);
    blob->payload = std::move(staging);
  } else {
    blob->payload = host_mr->allocate_multiple_blocks(encoded.payload_bytes, reservation);
    cuda::device_copy_batch copies;
    for (auto const& buffer : encoded.buffers) {
      if (buffer.size_bytes > 0 && buffer.device_ptr != nullptr) {
        add_device_to_pinned_blocks(copies,
                                    buffer.device_ptr,
                                    *blob->payload,
                                    buffer.offset,
                                    static_cast<std::size_t>(buffer.size_bytes));
      }
    }
    zero_pinned_payload_gaps(*blob->payload, 0, encoded.buffers, encoded.payload_bytes);
    CUDF_CUDA_TRY(copies.enqueue(stream));
    // The device buffers go with `encoded` at return.
    stream.sync();
  }
  blob->header = std::move(encoded.header);

  return std::make_unique<compressed_host_representation>(
    *host_space,
    std::move(blob),
    column_names(num_columns),
    static_cast<std::size_t>(encoded.payload_bytes),
    encoded.uncompressed_bytes,
    encoded.num_rows);
}

/// gpu_table to compressed_disk: encode on the device, write the .hpln file through the
/// disk space's I/O context.
std::unique_ptr<cucascade::idata_representation> compress_gpu_to_disk(
  const cucascade::idata_representation& source,
  const cucascade::memory::memory_space* target_memory_space,
  ::cuda::stream_ref stream,
  [[maybe_unused]] cucascade::memory::reservation* reservation)
{
  nvtx_scoped_range nvtx_range{"sirius::compression::gpu_to_compressed_disk"};
  auto* const grant = release_grant(source);
  // Only a granted spill changes the source, which its grantor holds exclusively.
  auto& gpu = const_cast<cucascade::gpu_table_representation&>(
    source.cast<cucascade::gpu_table_representation>());
  source_device const on_source_device{gpu, stream};
  // Checked, and the file created, before encoding, which may free the source's columns.
  auto ctx = compression::detail::spill_context(*target_memory_space);
  if (!ctx->supports_write() || !ctx->supports_device_write()) {
    throw std::logic_error("compressed spill: DISK context cannot write host and device memory");
  }
  spill_file file(*target_memory_space);
  auto encoded = counting_encode_failure([&] { return encode_for_spill(gpu, stream, grant); });
  store_failure_scope const store_failure;
  auto const header = encoded.header.size();
  auto const bytes  = header + static_cast<std::size_t>(encoded.payload_bytes);
  try {
    std::vector<cucascade::io::write_slice> host_slices{{0, header, encoded.header.data()}};
    std::vector<cucascade::io::write_slice> device_slices;
    device_slices.reserve(encoded.buffers.size());
    // The payload aligns its buffers, so the gaps between them are never written, and the file
    // reaches its full size only through the zeros written after the last buffer.
    std::size_t written = header;
    std::size_t end     = header;
    for (auto const& buffer : encoded.buffers) {
      if (buffer.size_bytes > 0 && buffer.device_ptr != nullptr) {
        auto const offset = header + static_cast<std::size_t>(buffer.offset);
        auto const size   = static_cast<std::size_t>(buffer.size_bytes);
        device_slices.emplace_back(
          offset, size, static_cast<std::uint8_t const*>(buffer.device_ptr));
        written += size;
        end = std::max(end, offset + size);
      }
    }
    std::vector<std::uint8_t> const tail(bytes > end ? bytes - end : 0, 0);
    if (!tail.empty()) {
      host_slices.emplace_back(end, tail.size(), tail.data());
      written += tail.size();
    }
    auto object =
      ctx->open_io_object_for_write(file.path(), compression::detail::spill_open_options(bytes));
    compression::detail::spill_request request{
      ctx->mixed_writev_async(*object, host_slices, device_slices, stream)};
    compression::detail::check_spill_bytes(request.get(), written);
    // Completion is host-observed and drains device transfers before encoded buffers die.
  } catch (std::exception const& e) {
    if (!encoded.released) { throw; }
    // The write drained as the request went, so the encoded columns are the batch's.
    fail_released(*grant, e.what(), [&] {
      std::vector<std::unique_ptr<cudf::column>> none(encoded.num_columns);
      column_encodes encodes{std::move(encoded.table.columns), {}, {}};
      return restore_released(
        none,
        encodes,
        {},
        nullptr,
        stream,
        ::cuda::mr::device_resource_ref{
          *gpu.get_memory_space().get_memory_resource_of<cucascade::memory::Tier::GPU>()});
    });
  }

  auto result = std::make_unique<compressed_disk_representation>(
    *const_cast<cucascade::memory::memory_space*>(target_memory_space),
    file.path(),
    header,
    bytes,
    encoded.uncompressed_bytes,
    encoded.num_rows);
  (void)file.release();
  return result;
}

/// compressed_host to compressed_disk: write the header and pinned payload as an .hpln
/// file through the disk space's I/O context, with no decode and no device work.
std::unique_ptr<cucascade::idata_representation> flush_host_to_disk(
  const cucascade::idata_representation& source,
  const cucascade::memory::memory_space* target_memory_space,
  [[maybe_unused]] ::cuda::stream_ref stream,
  [[maybe_unused]] cucascade::memory::reservation* reservation)
{
  nvtx_scoped_range nvtx_range{"sirius::compression::compressed_host_to_disk"};
  auto const& host = source.cast<compressed_host_representation>();
  if (host.selected_indices().has_value()) {
    // A projection is a view of a pinned table, never a spilled batch.
    throw std::runtime_error("cannot flush a column projection to disk");
  }

  auto const header        = host.header();
  auto const payload_bytes = host.get_size_in_bytes();
  auto ctx                 = compression::detail::spill_context(*target_memory_space);
  if (!ctx->supports_write()) {
    throw std::logic_error("compressed spill: DISK context cannot write host memory");
  }
  std::vector<cucascade::io::write_slice> slices{{0, header.size(), header.data()}};
  std::size_t written = 0;
  for_each_pinned_payload_span(host.blob(), [&](std::byte const* data, std::size_t n) {
    slices.emplace_back(header.size() + written, n, reinterpret_cast<std::uint8_t const*>(data));
    written += n;
  });
  spill_file file(*target_memory_space);
  auto object = ctx->open_io_object_for_write(
    file.path(), compression::detail::spill_open_options(header.size() + payload_bytes));
  compression::detail::spill_request request{ctx->host_writev_async(*object, slices)};
  compression::detail::check_spill_bytes(request.get(), header.size() + payload_bytes);

  auto result = std::make_unique<compressed_disk_representation>(
    *const_cast<cucascade::memory::memory_space*>(target_memory_space),
    file.path(),
    header.size(),
    header.size() + payload_bytes,
    host.get_uncompressed_data_size_in_bytes(),
    host.num_rows());
  (void)file.release();
  return result;
}

}  // namespace

void register_spill_compression_converters(cucascade::representation_converter_registry& registry)
{
  if (!registry
         .has_converter<cucascade::gpu_table_representation, compressed_host_representation>()) {
    registry
      .register_converter<cucascade::gpu_table_representation, compressed_host_representation>(
        compress_gpu_to_host);
  }
  if (!registry
         .has_converter<cucascade::gpu_table_representation, compressed_disk_representation>()) {
    registry
      .register_converter<cucascade::gpu_table_representation, compressed_disk_representation>(
        compress_gpu_to_disk);
  }
  if (!registry.has_converter<compressed_host_representation, compressed_disk_representation>()) {
    registry.register_converter<compressed_host_representation, compressed_disk_representation>(
      flush_host_to_disk);
  }
}

}  // namespace sirius
