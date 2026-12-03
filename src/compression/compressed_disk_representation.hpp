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

#pragma once

#include "simpatico_compressed_representation.hpp"

#include <cuda/stream>

#include <cucascade/memory/memory_space.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>

namespace sirius {

namespace compression {
class resident_payload_read;
}  // namespace compression

/**
 * @brief DISK-tier idata_representation backed by a Simpatico-compressed .hpln file.
 *
 * The file is a complete .hpln image: the header produced by
 * simpatico::build_compressed_table_header, followed by the payload at
 * header_bytes(). Clones share the file, which is deleted when the last
 * representation referring to it is destroyed.
 *
 * Produced by the spill converters (gpu_table and compressed_host to this) and
 * decoded by the compressed_disk to gpu_table converter; see
 * register_compression_converters().
 */
class compressed_disk_representation : public simpatico_compressed_representation {
 public:
  /**
   * @param memory_space        Disk memory space the file lives in.
   * @param path                The .hpln file. Ownership passes to this representation.
   * @param header_bytes        Size of the file's header; the payload starts here.
   * @param compressed_bytes    Size of the file in bytes.
   * @param uncompressed_bytes  Device footprint of the table the file decodes to.
   * @param num_rows            Row count.
   */
  compressed_disk_representation(cucascade::memory::memory_space& memory_space,
                                 std::string path,
                                 std::size_t header_bytes,
                                 std::size_t compressed_bytes,
                                 std::size_t uncompressed_bytes,
                                 std::int64_t num_rows);

  ~compressed_disk_representation() override = default;

  compressed_disk_representation(const compressed_disk_representation&)            = delete;
  compressed_disk_representation& operator=(const compressed_disk_representation&) = delete;
  compressed_disk_representation(compressed_disk_representation&&)                 = delete;
  compressed_disk_representation& operator=(compressed_disk_representation&&)      = delete;

  [[nodiscard]] std::size_t get_size_in_bytes() const override { return _compressed_bytes; }

  [[nodiscard]] std::size_t get_uncompressed_data_size_in_bytes() const override
  {
    return _uncompressed_bytes;
  }

  /// Shares the file rather than copying it: the bytes on disk are immutable.
  [[nodiscard]] std::unique_ptr<cucascade::idata_representation> clone(
    ::cuda::stream_ref stream) const override;

  [[nodiscard]] std::string const& path() const noexcept { return _file->path; }

  [[nodiscard]] std::size_t header_bytes() const noexcept { return _header_bytes; }

  [[nodiscard]] std::int64_t num_rows() const noexcept override { return _num_rows; }

  /// Announces a read of this file's payload that was started on @p stream ahead of its decode.
  /// The representation does not own the read: one whose starter dropped it is not found.
  void announce_payload_read(std::weak_ptr<compression::resident_payload_read> read,
                             ::cuda::stream_ref stream) const;

  /// The read announced for @p stream, if its starter still holds it; the announcement is then
  /// consumed. The read's buffer is ordered on the stream it was started on, so a decode on
  /// another stream gets nothing and never owns the read.
  [[nodiscard]] std::shared_ptr<compression::resident_payload_read> take_payload_read(
    ::cuda::stream_ref stream) const;

 private:
  /// Deletes the file when the last owner goes away.
  struct owned_file {
    std::string path;
    explicit owned_file(std::string p) : path(std::move(p)) {}
    ~owned_file() noexcept;
    owned_file(const owned_file&)            = delete;
    owned_file& operator=(const owned_file&) = delete;
  };

  compressed_disk_representation(cucascade::memory::memory_space& memory_space,
                                 std::shared_ptr<owned_file> file,
                                 std::size_t header_bytes,
                                 std::size_t compressed_bytes,
                                 std::size_t uncompressed_bytes,
                                 std::int64_t num_rows);

  std::shared_ptr<owned_file> _file;
  std::size_t _header_bytes;
  std::size_t _compressed_bytes;
  std::size_t _uncompressed_bytes;
  std::int64_t _num_rows;
  mutable std::mutex _payload_read_mutex;
  mutable std::weak_ptr<compression::resident_payload_read> _payload_read;
  mutable cudaStream_t _payload_read_stream{nullptr};
};

}  // namespace sirius
