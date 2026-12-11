// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "api/compressed_table_io.hpp"

namespace simpatico::detail {

// Serialization may lazily populate representation-owned channels. Task callers supply their
// temporary resource; public facades without a task use the representation's captured owner.
std::string build_compressed_table_header(compressed_table const& table,
                                          std::vector<std::uint8_t>& out_header,
                                          std::vector<payload_buffer_ref>& out_buffers,
                                          std::uint64_t& out_payload_bytes,
                                          ::cuda::stream_ref stream,
                                          std::optional<rmm::device_async_resource_ref> mr);

}  // namespace simpatico::detail
