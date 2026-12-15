/* Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0 */
#pragma once

#include "scan_manager/preparation_ledger.hpp"

#include <rmm/device_buffer.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stop_token>
#include <string_view>

namespace cucascade::io {
class datasource;
}

namespace sirius::op::scan::lake {
struct preparation_environment;
struct preparation_observer;
struct preparation_options;

namespace position_reader {

using bytes  = std::span<std::uint8_t const>;
using buffer = std::span<std::uint8_t>;

struct column_chunk {
  std::uint64_t start, data, encoded, uncompressed;
  std::int32_t codec;
  bool optional;
};

struct row_group {
  column_chunk path, position;
  std::uint32_t rows;
  [[nodiscard]] std::size_t workspace_bytes() const;
};

struct field {
  std::string_view name;
  std::uint32_t leaf;
  bool optional;
};

// All views borrow the retained wire bytes. Copying the cursor does not copy the metadata.
struct footer {
  std::uint64_t rows, body_end;
  field path, position;
  std::uint32_t leaves, remaining;
  bytes groups;
  row_group next();
};

// One build, including sibling scans. The returned storage is the reservation's own backing.
class workspace {
 public:
  workspace(preparation_environment const&, preparation_options const&, std::size_t files);
  ~workspace();
  workspace(workspace const&)            = delete;
  workspace& operator=(workspace const&) = delete;

  footer& read_footer(cucascade::io::datasource&, std::uint64_t limit);
  void read_payload(cucascade::io::datasource&, std::size_t offset, buffer);
  buffer scratch(std::size_t size);
  buffer expanded(std::size_t size);

 private:
  void read(cucascade::io::datasource&, std::size_t, buffer, std::atomic<std::uint64_t>*);
  scan_manager::charged_block acquire(std::size_t size, bool decoding);
  buffer resize(scan_manager::charged_block&, std::size_t size, bool decoding);
  void observe() const noexcept;

  preparation_environment const& _environment;
  preparation_observer* _observer;
  std::stop_token _stop;
  std::uint64_t _limit, _quantum, _live = 0;
  struct slot {
    footer view{};
    scan_manager::charged_block backing;
  };
  scan_manager::charged_block _catalog;
  std::span<slot> _slots;
  std::size_t _used = 0;
  buffer _unused;
  scan_manager::charged_block _scratch, _expanded;
};

struct batch {
  std::span<std::int32_t> offsets;
  rmm::device_buffer chars;
  std::span<std::int64_t> positions;
};

// Reusing either work buffer requires completion of the previous batch's uploads.
batch decode(cucascade::io::datasource&,
             row_group const&,
             workspace&,
             std::stop_token const&,
             ::cuda::stream_ref,
             rmm::device_async_resource_ref);

}  // namespace position_reader
}  // namespace sirius::op::scan::lake
