// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace simpatico {

struct dictionary_compressed_representation;

/// Most keys, and most bytes of them, a cached dictionary holds.
inline constexpr std::size_t kMaxCachedDictionaryKeys     = 4096;
inline constexpr std::size_t kMaxCachedDictionaryKeyBytes = std::size_t{64} << 10;

/// Keys a dictionary over @p rows rows may encode against or cache: at most a tenth of them.
std::size_t max_cached_dictionary_keys(std::size_t rows);

/// The sorted, distinct STRING keys a dictionary was encoded with, together with the
/// open-addressing table a seeded encode probes. Immutable.
class cached_dictionary_keys {
 public:
  /// Slots of the table, which holds at most kMaxCachedDictionaryKeys keys at half load.
  static constexpr std::size_t kSlots = 2 * kMaxCachedDictionaryKeys;

  /// @p offsets holds size() + 1 ascending offsets from 0 into @p chars, whose keys are sorted
  /// byte-wise and distinct.
  cached_dictionary_keys(std::vector<std::int32_t> offsets, std::vector<char> chars);

  [[nodiscard]] std::size_t size() const { return offsets_.size() - 1; }
  [[nodiscard]] std::string_view key(std::size_t k) const
  {
    return {chars_.data() + offsets_[k], static_cast<std::size_t>(offsets_[k + 1] - offsets_[k])};
  }
  [[nodiscard]] std::vector<std::int32_t> const& offsets() const { return offsets_; }
  [[nodiscard]] std::vector<char> const& chars() const { return chars_; }
  /// kSlots slots, each the key's 32-bit hash over its index or ~0 when empty, then a zero word.
  [[nodiscard]] std::vector<std::uint64_t> const& table() const { return table_; }
  /// The positive width every key has, or 0 for variable-width or no keys.
  [[nodiscard]] std::int64_t constant_width() const { return constant_width_; }
  [[nodiscard]] std::size_t bytes() const;

 private:
  std::vector<std::int32_t> offsets_;
  std::vector<char> chars_;
  std::vector<std::uint64_t> table_;
  std::int64_t constant_width_ = 0;
};

/// Process-wide, thread-safe cache of dictionary keys by the token of their plan's dictionary,
/// least recently used first out once its entries exceed a byte bound.
std::shared_ptr<cached_dictionary_keys const> find_cached_dictionary_keys(std::uint64_t token);
void cache_dictionary_keys(std::uint64_t token, std::shared_ptr<cached_dictionary_keys const> keys);
void erase_cached_dictionary_keys(std::uint64_t token);

/**
 * @brief Dictionary-encode the null-free STRING @p column against the keys @p seed.
 *
 * One kernel looks every row up in @p seed's table and inserts the strings it lacks. When there are
 * some, they are merged with @p seed's keys, which are cached under @p token, and the column is
 * looked up again. The result is a dictionary over the merged keys, sorted byte-wise, in the form
 * cudf::dictionary::encode's takes, so decoding is unchanged. @p seed must hold at most
 * max_cached_dictionary_keys(column.size()) keys.
 *
 * @return nullptr when the column's keys and @p seed's exceed the caps together
 */
std::unique_ptr<dictionary_compressed_representation> encode_with_cached_dictionary_keys(
  cudf::column_view const& column,
  std::uint64_t token,
  cached_dictionary_keys const& seed,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr);

/// Cache under @p token the keys of the dictionary column @p encoded, sorted, when they are within
/// the caps. Synchronizes @p stream.
void cache_dictionary_keys_of(std::uint64_t token,
                              cudf::column const& encoded,
                              ::cuda::stream_ref stream);

}  // namespace simpatico
