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

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace duckdb {
class ClientContext;
}
namespace sirius::op::scan {
struct test_injections;
}
namespace sirius::transparent {
std::shared_ptr<op::scan::test_injections const> latch_replay_injections(duckdb::ClientContext&);
enum class late_failure_condition : uint8_t {
  not_read_only,
  transaction_invalid,
  cancelled,
  non_rollbackable,
  result_emitted,
  policy_refused_in_replay
};
struct replay_admission {
  bool admitted;
  std::optional<late_failure_condition> refused_by;
};
replay_admission admit_cpu_replay(duckdb::ClientContext&,
                                  bool statement_read_only,
                                  std::optional<uint64_t> captured_transaction_id,
                                  bool non_rollbackable_state,
                                  bool read_only_refuses);
enum class late_failure_cause : uint8_t {
  physical_input,
  certificate,
  checkpoint_revalidation,
  reader_io,
  oom_exhausted,
  retry_exhausted,
  gpu_error,
  other,
  resource,
  object_changed
};
inline constexpr std::size_t late_failure_cause_count =
  static_cast<std::size_t>(late_failure_cause::object_changed) + 1;
// One bounded, best-effort decision record, including policy/cleanup early exits.
struct late_failure_trace {
  ~late_failure_trace() noexcept;
  std::optional<late_failure_cause> cause;
  bool replay = false;
  std::optional<late_failure_condition> refused_by;
};
class classified_execution_error : public std::runtime_error {
 public:
  classified_execution_error(late_failure_cause kind, std::string message, std::string reason = {})
    : std::runtime_error(std::move(message)), cause(kind), reason(std::move(reason))
  {
  }
  late_failure_cause cause;
  // Stable refusal token within the cause family (empty when the cause alone describes it).
  std::string reason;
};
// Bound-schema compatibility failure of Arrow input; both import routes report it as
// physical_input with the stable reason kArrowSchemaDrift.
inline constexpr char const* kArrowSchemaDrift = "arrow_schema_drift";
struct arrow_schema_drift_error : std::invalid_argument {
  using std::invalid_argument::invalid_argument;
};
struct failure_cause {
  late_failure_cause cause = late_failure_cause::other;
  std::string detail;
  std::string reason;
};
/// The cause the type of @p error gives it; nullopt when only a caller's fallback applies. It
/// copies no diagnostic text and constructs no owning diagnostic.
std::optional<late_failure_cause> typed_late_failure_cause(std::exception_ptr error) noexcept;
/// The same with the failure's detail; nullopt when only a caller's fallback applies.
std::optional<failure_cause> typed_failure_cause(std::exception_ptr error);
failure_cause classify_failure(std::exception_ptr error,
                               late_failure_cause fallback = late_failure_cause::other);
}  // namespace sirius::transparent
