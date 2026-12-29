// SPDX-License-Identifier: Apache-2.0
// Dictionary keys cached across the batches of a column, and the encode seeded by them.

#include "codegen/plan/representation.hpp"
#include "codegen/util/cuda_check.hpp"
#include "codegen/util/nvtx.hpp"
#include "operators/dictionary_keys_cache.hpp"
#include "util/host_observation.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/detail/offsets_iterator_factory.cuh>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <list>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace simpatico {

namespace {

/// Bytes of keys the cache holds before it drops the least recently used.
constexpr std::size_t kMaxCacheBytes = std::size_t{64} << 20;

constexpr std::uint64_t kEmptySlot = ~std::uint64_t{0};
/// Set in a slot's low word when it holds a row of the column, not a key: a string the keys lack.
constexpr std::uint32_t kRowSlot     = 0x80000000u;
constexpr std::size_t kSlotMask      = cached_dictionary_keys::kSlots - 1;
constexpr int kLookupThreads         = 256;
constexpr std::size_t kTableBytes    = (cached_dictionary_keys::kSlots + 1) * sizeof(std::uint64_t);
constexpr std::size_t kMissCountWord = 0;
constexpr std::size_t kOverflowWord  = 1;
constexpr std::size_t kCounterWordsAt = cached_dictionary_keys::kSlots * 2;

static_assert((cached_dictionary_keys::kSlots & kSlotMask) == 0);

/// FNV-1a with a murmur finalizer, the same on the host and the device.
__host__ __device__ std::uint32_t hash_key(char const* data, std::int64_t size)
{
  std::uint32_t h = 2166136261u;
  for (std::int64_t i = 0; i < size; ++i) {
    h = (h ^ static_cast<unsigned char>(data[i])) * 16777619u;
  }
  h ^= h >> 16;
  h *= 0x85ebca6bu;
  h ^= h >> 13;
  h *= 0xc2b2ae35u;
  h ^= h >> 16;
  return h;
}

__device__ bool same_bytes(char const* a, char const* b, std::int64_t size)
{
  for (std::int64_t i = 0; i < size; ++i) {
    if (a[i] != b[i]) return false;
  }
  return true;
}

/// Each row's code into the keys, or -1 for a string they lack, which goes to the table once: the
/// first row to insert it is counted and appended to @p new_rows. Sets the overflow word when more
/// than @p max_new strings are missing.
__global__ void __launch_bounds__(kLookupThreads)
  lookup_or_insert(cudf::detail::input_offsetalator offsets,
                   char const* __restrict__ chars,
                   cudf::size_type rows,
                   std::int32_t const* __restrict__ key_offsets,
                   char const* __restrict__ key_chars,
                   unsigned long long* table,
                   std::uint32_t max_new,
                   std::int32_t* __restrict__ new_rows,
                   std::int32_t* __restrict__ codes)
{
  auto* const counters       = reinterpret_cast<std::uint32_t*>(table) + kCounterWordsAt;
  auto const* volatile_table = static_cast<unsigned long long volatile*>(table);
  auto const* volatile_count = static_cast<std::uint32_t volatile*>(counters + kMissCountWord);
  auto const stride          = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
  for (std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < rows;
       row += stride) {
    auto const begin   = offsets[row];
    auto const size    = offsets[row + 1] - begin;
    char const* string = chars + begin;
    auto const hash    = hash_key(string, size);
    std::int32_t code  = -1;
    bool placed        = false;
    auto slot_at       = static_cast<std::size_t>(hash) & kSlotMask;
    for (std::size_t probe = 0; probe < cached_dictionary_keys::kSlots && !placed; ++probe) {
      auto slot = volatile_table[slot_at];
      if (slot == kEmptySlot) {
        if (*volatile_count >= max_new) break;
        auto const mine =
          (static_cast<std::uint64_t>(hash) << 32) | kRowSlot | static_cast<std::uint32_t>(row);
        slot = atomicCAS(table + slot_at, kEmptySlot, mine);
        if (slot == kEmptySlot) {
          auto const at = atomicAdd(counters + kMissCountWord, 1u);
          if (at < max_new) { new_rows[at] = static_cast<std::int32_t>(row); }
          placed = at < max_new;
          break;
        }
      }
      if (static_cast<std::uint32_t>(slot >> 32) == hash) {
        auto const low = static_cast<std::uint32_t>(slot);
        if ((low & kRowSlot) != 0) {
          auto const other       = static_cast<cudf::size_type>(low & ~kRowSlot);
          auto const other_begin = offsets[other];
          placed                 = offsets[other + 1] - other_begin == size &&
                   same_bytes(chars + other_begin, string, size);
        } else {
          auto const key_begin = key_offsets[low];
          if (key_offsets[low + 1] - key_begin == size &&
              same_bytes(key_chars + key_begin, string, size)) {
            code   = static_cast<std::int32_t>(low);
            placed = true;
          }
        }
      }
      slot_at = (slot_at + 1) & kSlotMask;
    }
    if (!placed) { counters[kOverflowWord] = 1; }
    codes[row] = code;
  }
}

/// Pinned storage one thread stages its uploads in. Each use waits for the stream before the next
/// use rewrites it. Thread-exit destruction may run after the CUDA context is gone, so the
/// cudaFreeHost result is ignored.
class pinned_upload_slab {
 public:
  pinned_upload_slab() = default;
  ~pinned_upload_slab()
  {
    if (data_) (void)cudaFreeHost(data_);
  }
  pinned_upload_slab(pinned_upload_slab const&)            = delete;
  pinned_upload_slab& operator=(pinned_upload_slab const&) = delete;

  std::byte* reserve(std::size_t bytes)
  {
    if (data_ && bytes <= capacity_) return data_;
    auto const grown = std::max(bytes, 2 * capacity_);
    void* fresh      = nullptr;
    throw_if_cuda_error(cudaHostAlloc(&fresh, grown, cudaHostAllocPortable),
                        "dictionary keys: pinned upload allocation");
    if (data_) (void)cudaFreeHost(data_);
    data_     = static_cast<std::byte*>(fresh);
    capacity_ = grown;
    return data_;
  }

 private:
  std::byte* data_      = nullptr;
  std::size_t capacity_ = 0;
};

class dictionary_keys_cache {
 public:
  std::shared_ptr<cached_dictionary_keys const> find(std::uint64_t token)
  {
    std::lock_guard lock(mutex_);
    auto const it = index_.find(token);
    if (it == index_.end()) return nullptr;
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->second;
  }

  void store(std::uint64_t token, std::shared_ptr<cached_dictionary_keys const> keys)
  {
    std::lock_guard lock(mutex_);
    erase_locked(token);
    bytes_ += keys->bytes();
    lru_.emplace_front(token, std::move(keys));
    index_.emplace(token, lru_.begin());
    while (bytes_ > kMaxCacheBytes && lru_.size() > 1) {
      erase_locked(lru_.back().first);
    }
  }

  void erase(std::uint64_t token)
  {
    std::lock_guard lock(mutex_);
    erase_locked(token);
  }

 private:
  using entry = std::pair<std::uint64_t, std::shared_ptr<cached_dictionary_keys const>>;

  void erase_locked(std::uint64_t token)
  {
    auto const it = index_.find(token);
    if (it == index_.end()) return;
    bytes_ -= it->second->second->bytes();
    lru_.erase(it->second);
    index_.erase(it);
  }

  std::mutex mutex_;
  std::list<entry> lru_;
  std::unordered_map<std::uint64_t, std::list<entry>::iterator> index_;
  std::size_t bytes_ = 0;
};

std::int32_t longest_key(std::vector<std::int32_t> const& offsets)
{
  std::int32_t longest = 0;
  for (std::size_t k = 1; k < offsets.size(); ++k) {
    longest = std::max(longest, offsets[k] - offsets[k - 1]);
  }
  return longest;
}

dictionary_keys_cache& keys_cache()
{
  static dictionary_keys_cache cache;
  return cache;
}

using host_strings = std::pair<std::vector<std::int32_t>, std::vector<char>>;

/// The strings of @p strings, offsets from 0, on the host, or nullopt when they span more than
/// kMaxCachedDictionaryKeyBytes or have INT64 offsets. Synchronizes @p stream.
std::optional<host_strings> copy_to_host(cudf::strings_column_view const& strings,
                                         ::cuda::stream_ref stream)
{
  if (strings.offsets().type().id() != cudf::type_id::INT32) return std::nullopt;
  std::vector<std::int32_t> offsets(static_cast<std::size_t>(strings.size()) + 1);
  read_device_bytes_completed(offsets.data(),
                              strings.offsets().data<std::int32_t>() + strings.offset(),
                              offsets.size() * sizeof(std::int32_t),
                              stream);
  auto const base  = offsets.front();
  auto const bytes = static_cast<std::size_t>(offsets.back() - base);
  if (bytes > kMaxCachedDictionaryKeyBytes) return std::nullopt;
  std::vector<char> chars(bytes);
  if (!chars.empty()) {
    read_device_bytes_completed(
      chars.data(), strings.chars_begin(stream) + base, chars.size(), stream);
  }
  for (auto& offset : offsets) {
    offset -= base;
  }
  return host_strings{std::move(offsets), std::move(chars)};
}

/// The keys of @p seed, if any, and the distinct strings @p fresh it lacks, sorted byte-wise, or
/// nullptr past @p max_keys keys or kMaxCachedDictionaryKeyBytes bytes.
std::shared_ptr<cached_dictionary_keys const> merge_keys(cached_dictionary_keys const* seed,
                                                         host_strings const& fresh,
                                                         std::size_t max_keys)
{
  auto const& [fresh_offsets, fresh_chars] = fresh;
  auto const fresh_keys                    = fresh_offsets.size() - 1;
  auto const seed_keys                     = seed ? seed->size() : 0;
  auto const seed_bytes                    = seed ? seed->chars().size() : 0;
  if (seed_keys + fresh_keys > max_keys ||
      seed_bytes + fresh_chars.size() > kMaxCachedDictionaryKeyBytes) {
    return nullptr;
  }
  std::vector<std::string_view> keys(seed_keys + fresh_keys);
  for (std::size_t k = 0; k < seed_keys; ++k) {
    keys[k] = seed->key(k);
  }
  for (std::size_t k = 0; k < fresh_keys; ++k) {
    keys[seed_keys + k] = {fresh_chars.data() + fresh_offsets[k],
                           static_cast<std::size_t>(fresh_offsets[k + 1] - fresh_offsets[k])};
  }
  std::sort(keys.begin() + static_cast<std::ptrdiff_t>(seed_keys), keys.end());
  std::inplace_merge(
    keys.begin(), keys.begin() + static_cast<std::ptrdiff_t>(seed_keys), keys.end());
  std::vector<std::int32_t> offsets{0};
  std::vector<char> chars;
  chars.reserve(seed_bytes + fresh_chars.size());
  for (auto const key : keys) {
    chars.insert(chars.end(), key.begin(), key.end());
    offsets.push_back(static_cast<std::int32_t>(chars.size()));
  }
  return std::make_shared<cached_dictionary_keys const>(std::move(offsets), std::move(chars));
}

}  // namespace

std::size_t max_cached_dictionary_keys(std::size_t rows)
{
  return std::min(kMaxCachedDictionaryKeys, rows / 10);
}

cached_dictionary_keys::cached_dictionary_keys(std::vector<std::int32_t> offsets,
                                               std::vector<char> chars)
  : offsets_(std::move(offsets)), chars_(std::move(chars)), table_(kSlots + 1, kEmptySlot)
{
  if (offsets_.empty() || size() > kMaxCachedDictionaryKeys) {
    throw std::invalid_argument("cached dictionary keys: bad key count");
  }
  table_.back() = 0;
  for (std::size_t k = 0; k < size(); ++k) {
    auto const key  = this->key(k);
    auto const hash = hash_key(key.data(), static_cast<std::int64_t>(key.size()));
    auto slot_at    = static_cast<std::size_t>(hash) & kSlotMask;
    while (table_[slot_at] != kEmptySlot) {
      slot_at = (slot_at + 1) & kSlotMask;
    }
    table_[slot_at] = (static_cast<std::uint64_t>(hash) << 32) | static_cast<std::uint32_t>(k);
  }
  auto const width = size() > 0 ? offsets_[1] - offsets_[0] : 0;
  bool uniform     = width > 0;
  for (std::size_t k = 1; uniform && k < size(); ++k) {
    uniform = offsets_[k + 1] - offsets_[k] == width;
  }
  constant_width_ = uniform ? width : 0;
}

std::size_t cached_dictionary_keys::bytes() const
{
  return sizeof(*this) + offsets_.size() * sizeof(std::int32_t) + chars_.size() +
         table_.size() * sizeof(std::uint64_t);
}

std::shared_ptr<cached_dictionary_keys const> find_cached_dictionary_keys(std::uint64_t token)
{
  return keys_cache().find(token);
}

void cache_dictionary_keys(std::uint64_t token, std::shared_ptr<cached_dictionary_keys const> keys)
{
  keys_cache().store(token, std::move(keys));
}

void erase_cached_dictionary_keys(std::uint64_t token) { keys_cache().erase(token); }

std::unique_ptr<dictionary_compressed_representation> encode_with_cached_dictionary_keys(
  cudf::column_view const& column,
  std::uint64_t token,
  cached_dictionary_keys const& seed,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  nvtx_scoped_range r{"dictionary_encode_cached_keys"};
  auto const rows = column.size();
  if (rows == 0) {
    auto empty_dict = cudf::make_empty_column(cudf::data_type(cudf::type_id::DICTIONARY32));
    return dictionary_compressed_representation::from_encoded_column(
      std::move(empty_dict), stream, mr);
  }
  auto const max_keys = max_cached_dictionary_keys(static_cast<std::size_t>(rows));
  if (seed.size() > max_keys) {
    throw std::invalid_argument("dictionary keys: the seed exceeds the column's key cap");
  }
  cudf::strings_column_view const strings(column);
  auto const offsets =
    cudf::detail::offsetalator_factory::make_input_iterator(strings.offsets(), strings.offset());
  auto const* const chars = strings.chars_begin(stream);
  auto codes              = cudf::make_fixed_width_column(
    cudf::data_type{cudf::type_id::INT32}, rows, cudf::mask_state::UNALLOCATED, stream, mr);
  rmm::device_buffer scratch(kTableBytes + max_keys * sizeof(std::int32_t), stream, mr);
  auto* const table = static_cast<unsigned long long*>(scratch.data());
  auto* const new_rows =
    reinterpret_cast<std::int32_t*>(static_cast<std::byte*>(scratch.data()) + kTableBytes);
  thread_local pinned_upload_slab slab;

  std::shared_ptr<cached_dictionary_keys const> merged;
  cached_dictionary_keys const* keys = &seed;
  try {
    for (int pass = 0; pass < 2; ++pass) {
      auto const& key_offsets  = keys->offsets();
      auto const& key_chars    = keys->chars();
      auto const offsets_bytes = key_offsets.size() * sizeof(std::int32_t);
      auto* const staging      = slab.reserve(kTableBytes + offsets_bytes + key_chars.size());
      std::memcpy(staging, keys->table().data(), kTableBytes);
      std::memcpy(staging + kTableBytes, key_offsets.data(), offsets_bytes);
      if (!key_chars.empty()) {
        std::memcpy(staging + kTableBytes + offsets_bytes, key_chars.data(), key_chars.size());
      }
      auto const num_keys = static_cast<cudf::size_type>(keys->size());
      auto keys_offsets   = cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT32},
                                                        num_keys + 1,
                                                        cudf::mask_state::UNALLOCATED,
                                                        stream,
                                                        mr);
      rmm::device_buffer keys_chars(key_chars.size(), stream, mr);
      auto keys_chars_copy =
        cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::UINT8},
                                      static_cast<cudf::size_type>(key_chars.size()),
                                      cudf::mask_state::UNALLOCATED,
                                      stream,
                                      mr);
      auto upload = [&](void* destination, std::size_t at, std::size_t bytes) {
        if (bytes == 0) return;
        throw_if_cuda_error(
          cudaMemcpyAsync(destination, staging + at, bytes, cudaMemcpyHostToDevice, stream.get()),
          "dictionary keys: upload");
      };
      upload(table, 0, kTableBytes);
      upload(keys_offsets->mutable_view().head(), kTableBytes, offsets_bytes);
      upload(keys_chars.data(), kTableBytes + offsets_bytes, key_chars.size());
      upload(keys_chars_copy->mutable_view().head(), kTableBytes + offsets_bytes, key_chars.size());
      if (rows > 0) {
        auto const blocks = (static_cast<std::int64_t>(rows) + kLookupThreads - 1) / kLookupThreads;
        lookup_or_insert<<<static_cast<unsigned>(blocks), kLookupThreads, 0, stream.get()>>>(
          offsets,
          chars,
          rows,
          keys_offsets->view().data<std::int32_t>(),
          static_cast<char const*>(keys_chars.data()),
          table,
          static_cast<std::uint32_t>(max_keys - keys->size()),
          new_rows,
          codes->mutable_view().data<std::int32_t>());
        throw_if_cuda_error(cudaGetLastError(), "dictionary keys: lookup");
      }
      // The column's first and last offsets give its chars, which every hit decodes back to. An
      // INT32 offset fills the low bytes of its zeroed little-endian slot; offsets are never
      // negative.
      std::array<std::uint32_t, 2> counters{};
      std::array<std::int64_t, 2> chars_span{};
      auto const offset_bytes = cudf::size_of(strings.offsets().type());
      auto const* const first_offset =
        strings.offsets().head<char>() +
        static_cast<std::size_t>(strings.offsets().offset() + strings.offset()) * offset_bytes;
      std::array<device_read, 3> const reads{
        device_read{counters.data(),
                    reinterpret_cast<std::uint32_t const*>(table) + kCounterWordsAt,
                    sizeof counters},
        device_read{&chars_span[0], first_offset, offset_bytes},
        device_read{&chars_span[1],
                    first_offset + static_cast<std::size_t>(rows) * offset_bytes,
                    offset_bytes}};
      read_device_bytes_completed(reads, stream);
      if (counters[kOverflowWord] != 0) return nullptr;
      auto const misses = counters[kMissCountWord];
      if (misses == 0) {
        auto keys_column = cudf::make_strings_column(
          num_keys,
          std::move(keys_offsets),
          std::move(keys_chars),
          0,
          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr));
        auto dictionary = cudf::make_dictionary_column(
          std::move(keys_column),
          std::move(codes),
          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
          0);
        auto result = std::make_unique<dictionary_compressed_representation>(std::move(dictionary));
        result->constant_key_width = keys->constant_width();
        result->max_key_bytes      = longest_key(key_offsets);
        result->decoded_chars      = chars_span[1] - chars_span[0];
        result->keys_chars_copy    = std::move(keys_chars_copy);
        return result;
      }
      if (pass > 0) return nullptr;
      cudf::column_view const missing_rows(cudf::data_type{cudf::type_id::INT32},
                                           static_cast<cudf::size_type>(misses),
                                           new_rows,
                                           nullptr,
                                           0);
      auto const missing = cudf::gather(cudf::table_view{{column}},
                                        missing_rows,
                                        cudf::out_of_bounds_policy::DONT_CHECK,
                                        stream,
                                        mr);
      auto const fresh =
        copy_to_host(cudf::strings_column_view(missing->get_column(0).view()), stream);
      if (!fresh) return nullptr;
      merged = merge_keys(keys, *fresh, max_keys);
      if (!merged) return nullptr;
      cache_dictionary_keys(token, merged);
      keys = merged.get();
    }
  } catch (...) {
    // An upload may still be reading the staging slab, or a kernel the scratch.
    (void)cudaStreamSynchronize(stream.get());
    throw;
  }
  return nullptr;
}

void cache_dictionary_keys_of(std::uint64_t token,
                              cudf::column const& encoded,
                              ::cuda::stream_ref stream)
{
  if (encoded.num_children() == 0) return;
  cudf::dictionary_column_view const dictionary(encoded.view());
  auto const keys = dictionary.keys();
  if (keys.size() == 0 || static_cast<std::size_t>(keys.size()) >
                            max_cached_dictionary_keys(static_cast<std::size_t>(encoded.size()))) {
    return;
  }
  auto const host = copy_to_host(cudf::strings_column_view(keys), stream);
  if (!host) return;
  // cudf::dictionary::encode leaves its keys in hash order.
  if (auto sorted = merge_keys(nullptr, *host, kMaxCachedDictionaryKeys)) {
    cache_dictionary_keys(token, std::move(sorted));
  }
}

}  // namespace simpatico
