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

#include "exchange/stream_key.hpp"

#include <cudf/types.hpp>

#include <cstddef>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace sirius {
class logical_type;
}

namespace sirius::exchange {
struct batch_header;

/// Only unplanned, low-level transport rounds may reuse their ids after EOS.
[[nodiscard]] inline bool has_plan(stream_binding const& binding)
{
  return binding.schema != stream_binding{}.schema;
}

/// Static plans cover all workers. A gather has one partition, even if its target
/// is not worker zero. An empty logical span describes a physical collective.
struct stream_schema {
  stream_binding binding;
  std::optional<worker_t> target;
  std::vector<cudf::data_type> columns;
  std::vector<std::optional<cudf::data_type>> alternatives;
  std::size_t max_header_bytes;
  bool ordered;

  [[nodiscard]] bool accepts(std::size_t index, cudf::data_type type) const;
  [[nodiscard]] bool accepts(batch_header const& header) const;
};

[[nodiscard]] stream_schema describe_stream(
  worker_t world,
  std::span<cudf::data_type const> columns,
  std::span<logical_type const> logical                        = {},
  std::span<std::optional<cudf::data_type> const> alternatives = {},
  std::optional<worker_t> target                               = {},
  bool ordered                                                 = false);

// One declaration per static edge. Messages may precede planning. Keep the binding
// and the at most two carriers per column actually seen until declaration, so
// attachment cannot replay data or an empty end against a different schema.
class stream_schemas {
 public:
  void declare(stream_id stream, worker_t self, stream_schema schema);
  [[nodiscard]] stream_binding outgoing(stream_id stream,
                                        worker_t to,
                                        worker_t world,
                                        batch_header const* header = nullptr,
                                        bool positioned            = false);
  void check_local(stream_id stream, cudf::table_view const& table);
  void completed(stream_id stream, worker_t from);
  void observe(stream_id stream,
               worker_t from,
               worker_t self,
               stream_binding binding,
               batch_header const* header,
               bool positioned = false);
  // Retire on the engine thread, after any observation that raced with retirement.
  void retire(distributed_query_id first, distributed_query_id last);
  void reap(std::function<bool(stream_id)> const& discard);

 private:
  struct entry {
    stream_binding binding;
    std::optional<stream_schema> declared;
    std::vector<cudf::data_type> first;
    std::vector<std::optional<cudf::data_type>> second;
    // Indexed by validated physical sender, independent of partition count.
    std::vector<bool> completed;
    bool received   = false;
    bool positioned = false;
  };
  std::mutex _mutex;
  std::map<stream_id, entry> _entries;
  std::vector<std::pair<distributed_query_id, distributed_query_id>> _retired;
  std::size_t _early_columns{};
};
}  // namespace sirius::exchange
