// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>

namespace duckdb {
class SiriusContext;
}

struct sirius_context {
  std::shared_ptr<duckdb::SiriusContext> engine;
};
