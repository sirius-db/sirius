// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <paimon/result.h>
#include <paimon/status.h>
// The supported SDK-on packages export this declaration from Zstandard
// 1.5.7, including the tested shared and static package configurations.
#ifndef ZSTD_STATIC_LINKING_ONLY
#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>
#undef ZSTD_STATIC_LINKING_ONLY
#else
#include <zstd.h>
#endif

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace sirius::op::scan::detail {
struct manifest_frame_counts {
  uint64_t rows                = 0;
  uint64_t largest_block       = 0;
  bool unsupported_compression = false;
};

// Inspect only the Avro object container framing, without allocating or decoding records.
class avro_manifest_frames {
 public:
  explicit avro_manifest_frames(std::string_view bytes) : bytes_(bytes) {}

  template <class CheckStop>
  paimon::Result<manifest_frame_counts> inspect(CheckStop&& check_stop)
  {
    if (!bytes_.starts_with("Obj\x01")) return invalid("header");
    bytes_.remove_prefix(4);
    bool has_schema = false;
    std::optional<std::string_view> codec;
    while (true) {
      PAIMON_RETURN_NOT_OK(check_stop());
      auto count = read_long();
      if (!count) return invalid("metadata count");
      if (*count == 0) break;
      if (*count == std::numeric_limits<int64_t>::min()) return invalid("metadata count");
      bool const sized   = *count < 0;
      auto const entries = sized ? -*count : *count;
      auto block         = sized ? read_bytes() : std::optional<std::string_view>(bytes_);
      if (!block) return invalid("metadata block size");
      avro_manifest_frames metadata(*block);
      for (int64_t i = 0; i < entries; ++i) {
        PAIMON_RETURN_NOT_OK(check_stop());
        auto key   = metadata.read_bytes();
        auto value = metadata.read_bytes();
        if (!key || !value) return invalid("metadata entry");
        if (*key == "avro.codec") {
          if (codec) return invalid("duplicate codec");
          codec = *value;
        }
        if (*key == "avro.schema") {
          if (has_schema || value->empty()) return invalid("schema");
          has_schema = true;
        }
      }
      if (sized) {
        if (!metadata.bytes_.empty()) return invalid("metadata block size");
      } else {
        bytes_ = metadata.bytes_;
      }
    }
    auto sync = take(16);
    if (!has_schema || !sync) return invalid("header");
    bool const zstd        = codec == "zstandard";
    bool const unsupported = codec && *codec != "null" && !zstd;
    if (unsupported && *codec != "deflate" && *codec != "snappy" && *codec != "bzip2" &&
        *codec != "xz")
      return invalid("unknown codec");

    manifest_frame_counts counts;
    counts.unsupported_compression = unsupported;
    while (!bytes_.empty()) {
      PAIMON_RETURN_NOT_OK(check_stop());
      auto rows   = read_long();
      auto block  = read_bytes();
      auto marker = take(16);
      if (!rows || *rows < 0 || !block) return invalid("data block count or size");
      if (marker != sync) return invalid("sync marker");
      if (static_cast<uint64_t>(*rows) > std::numeric_limits<uint64_t>::max() - counts.rows)
        return invalid("row count overflow");

      counts.rows += static_cast<uint64_t>(*rows);
      if (unsupported) continue;
      uint64_t decoded       = block->size();
      uint64_t known_decoded = decoded;
      if (zstd) {
        // Check every frame, even when only a single data frame can be admitted.
        // An unsupported layout must not hide truncation or bypass the block cap.
        auto rest       = *block;
        bool data_frame = false;
        decoded         = 0;
        known_decoded   = 0;
        do {
          PAIMON_RETURN_NOT_OK(check_stop());
          auto compressed = ZSTD_findFrameCompressedSize(rest.data(), rest.size());
          if (ZSTD_isError(compressed) || !compressed || compressed > rest.size())
            return invalid("Zstd frame");
          auto frame = rest.substr(0, compressed);
          rest.remove_prefix(compressed);
          if (!rest.empty()) counts.unsupported_compression = true;
          if (!frame.starts_with("\x28\xb5\x2f\xfd")) continue;  // Skippable frame.
          data_frame     = true;
          auto size      = ZSTD_getFrameContentSize(frame.data(), frame.size());
          bool has_known = size != ZSTD_CONTENTSIZE_UNKNOWN;
          if (size == ZSTD_CONTENTSIZE_ERROR) return invalid("Zstd frame");
          if (!has_known) {
            // Streaming Java frames can omit their output size. Bound them
            // from their block headers without allocating or decoding, and
            // decline unverifiable zero-row blocks after checking limits.
            if (*rows == 0) counts.unsupported_compression = true;
            size = ZSTD_decompressBound(frame.data(), frame.size());
            if (size == ZSTD_CONTENTSIZE_ERROR) return invalid("Zstd frame output bound");
          }
          if (size > std::numeric_limits<uint64_t>::max() - decoded)
            return invalid("Zstd block size overflow");
          decoded += size;
          if (has_known) known_decoded += size;
        } while (!rest.empty());
        if (!data_frame) return invalid("missing Zstd data frame");
      }
      // The stock writer emits empty blocks, including for an empty manifest list.
      if (*rows == 0 ? known_decoded != 0 : decoded == 0) return invalid("empty data block");
      if (static_cast<uint64_t>(*rows) > decoded) return invalid("row count exceeds block bytes");
      counts.largest_block = std::max(counts.largest_block, decoded);
    }
    return counts;
  }

 private:
  static paimon::Status invalid(char const* field)
  {
    return paimon::Status::IOError("Invalid Paimon planning Avro ", field);
  }

  std::optional<int64_t> read_long()
  {
    uint64_t value = 0;
    for (unsigned shift = 0; shift < 64 && !bytes_.empty(); shift += 7) {
      auto const byte = static_cast<unsigned char>(bytes_.front());
      bytes_.remove_prefix(1);
      if (shift == 63 && byte > 1) break;
      value |= static_cast<uint64_t>(byte & 127) << shift;
      if ((byte & 128) == 0) {
        auto const magnitude = static_cast<int64_t>(value >> 1);
        return (value & 1) == 0 ? magnitude : -1 - magnitude;
      }
    }
    return std::nullopt;
  }

  std::optional<std::string_view> take(uint64_t count)
  {
    if (count > bytes_.size()) return std::nullopt;
    auto const part = bytes_.substr(0, count);
    bytes_.remove_prefix(count);
    return part;
  }

  std::optional<std::string_view> read_bytes()
  {
    auto const size = read_long();
    if (!size || *size < 0) return std::nullopt;
    return take(static_cast<uint64_t>(*size));
  }

  std::string_view bytes_;
};
}  // namespace sirius::op::scan::detail
