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

#include "exec/query_admission.hpp"

#include <duckdb/common/exception.hpp>

namespace sirius::exec {

/// Preserve DuckDB's interrupt status and diagnostic. The tag travels with
/// the exception selected by the worker, never with a late reader's clock.
struct shared_interrupt final : duckdb::InterruptException {
  enum class stage { activation, execution };
  explicit shared_interrupt(query_admission::shared_stop why, stage where = stage::execution)
    : reason(why), site(where)
  {
  }
  const query_admission::shared_stop reason;
  const stage site;
};

}  // namespace sirius::exec
