/*
 * Copyright 2025, Sirius Contributors.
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

#include <exception>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>

namespace sirius {

/// Common base for Sirius exceptions with caller-supplied messages.
class exception : public std::runtime_error {
 public:
  explicit exception(const std::string& msg) : std::runtime_error(msg) {}

  template <typename... Args>
  explicit exception(std::format_string<Args...> fmt, Args&&... args)
    : std::runtime_error(std::format(fmt, std::forward<Args>(args)...))
  {
  }
};

/// Reports cancellation observed by the engine. Frontends translate it to their interrupt type.
class query_interrupted : public exception {
 public:
  query_interrupted() : exception("Query interrupted") {}
};

class internal_exception : public exception {
 public:
  using exception::exception;
};

class not_implemented_exception : public exception {
 public:
  using exception::exception;
};

/**
 * @brief Reports a SQL error that GPU execution detected, such as an overflow or a conversion out
 * of range.
 *
 * Transparent execution answers it, like any other GPU execution error, with CPU Replay, and
 * DuckDB's result or error is final (see "SQL errors" in
 * `docs/super-sirius/expression-executor.md`). The exception class never selects that policy.
 */
class invalid_input_exception : public exception {
 public:
  using exception::exception;
};

/**
 * @brief Reports that failure cleanup could not join all submitted GPU work.
 *
 * Storage reachable by unfinished work must remain allocated, so the error is never retried. Only
 * accumulation cleanup (`join_on_failure`) nests the original exception. The scan read paths
 * rethrow the instance `prepare_unjoined_failure` creates before they submit work, so their failure
 * path never allocates and does not carry the original error. Construction must therefore not
 * allocate; keep this a plain `std::exception` with a fixed message.
 */
class unjoined_gpu_work : public std::exception {
 public:
  [[nodiscard]] char const* what() const noexcept override
  {
    return "GPU work may still run after a failed host join";
  }
};

}  // namespace sirius
