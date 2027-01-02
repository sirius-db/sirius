// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <paimon/fs/file_system.h>
#include <zlib.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>

namespace sirius::op::scan::detail {
// The SDK resolves the actual filename from the snapshot's admitted index
// manifest. Restrict its deferred opens to canonical direct children.
inline bool valid_dv_path(std::filesystem::path const& table, std::string const& name)
{
  std::filesystem::path index(name);
  auto const base = index.filename().string();
  return index.parent_path() == table / "index" && name.find('\0') == name.npos &&
         index.lexically_normal().native() == name && base.starts_with("index-") &&
         base.size() > sizeof("index-") - 1;
}

// Each Open has its own cursor. Seek checks the V1 version and file bounds.
// Verify framing and CRC on the SDK's sequential reads. The SDK (f26b1023)
// also checks the CRC before deserializing the bitmap.
class dv_index_stream final : public paimon::InputStream {
 public:
  explicit dv_index_stream(std::unique_ptr<paimon::InputStream> input) : input_(std::move(input)) {}
  paimon::Status Close() override
  {
    PAIMON_RETURN_NOT_OK(input_->Close());
    if (state_ != state::initial && state_ != state::done)
      return paimon::Status::IOError("Incomplete deletion vector");
    return paimon::Status::OK();
  }
  paimon::Result<int64_t> GetPos() const override { return input_->GetPos(); }
  paimon::Result<int64_t> Length() const override { return input_->Length(); }
  paimon::Result<std::string> GetUri() const override { return input_->GetUri(); }
  paimon::Status Seek(int64_t offset, paimon::SeekOrigin origin) override
  {
    if (origin != paimon::FS_SEEK_SET || offset < 1 || state_ != state::initial)
      return paimon::Status::Invalid("Invalid deletion vector offset");
    PAIMON_RETURN_NOT_OK(input_->Seek(0, paimon::FS_SEEK_SET));
    char version;
    PAIMON_ASSIGN_OR_RAISE(auto n, input_->Read(&version, 1));
    if (n != 1 || version != 1) return paimon::Status::Invalid("Invalid deletion index version");
    PAIMON_ASSIGN_OR_RAISE(auto length, Length());
    if (length < offset || length - offset < 8)
      return paimon::Status::Invalid("Truncated deletion index");
    PAIMON_RETURN_NOT_OK(input_->Seek(offset, origin));
    available_ = length - offset - 8;  // big-endian length and checksum words
    state_     = state::length;
    return paimon::Status::OK();
  }
  void ReadAsync(char*, int64_t, int64_t, std::function<void(paimon::Status)>&& callback) override
  {
    callback(paimon::Status::Invalid("Expected sequential deletion vector read"));
  }
  paimon::Result<int64_t> Read(char*, int64_t, int64_t) override
  {
    return paimon::Status::Invalid("Expected sequential deletion vector read");
  }
  paimon::Result<int64_t> Read(char* data, int64_t size) override
  {
    if (state_ == state::initial || state_ == state::done || size <= 0 ||
        (state_ == state::body ? size > remaining_ : size != 4))
      return paimon::Status::Invalid("Invalid deletion vector framing");
    // InputStream::Read may complete only part of a sequential request.
    for (int64_t offset = 0; offset < size;) {
      PAIMON_ASSIGN_OR_RAISE(auto n, input_->Read(data + offset, size - offset));
      if (n <= 0 || n > size - offset) return paimon::Status::IOError("Truncated deletion vector");
      offset += n;
    }
    auto bytes = reinterpret_cast<unsigned char const*>(data);
    if (state_ == state::body) {
      crc_ = crc32(crc_, bytes, static_cast<uInt>(size));
      remaining_ -= size;
      if (!remaining_) state_ = state::checksum;
    } else {
      uint32_t word = 0;
      for (int i = 0; i < 4; ++i)
        word = (word << 8) | bytes[i];
      if (state_ == state::length) {
        // Four bytes of magic plus at least an empty serialized bitmap.
        if (word < 12 || word > INT32_MAX || word > available_)
          return paimon::Status::Invalid("Invalid deletion vector length");
        remaining_ = word;
        state_     = state::body;
      } else {
        if (word != crc_) return paimon::Status::Invalid("Deletion vector CRC mismatch");
        state_ = state::done;
      }
    }
    return size;
  }

 private:
  enum class state { initial, length, body, checksum, done };
  state state_ = state::initial;
  std::unique_ptr<paimon::InputStream> input_;
  int64_t available_{}, remaining_{};
  uLong crc_{};
};
}  // namespace sirius::op::scan::detail
