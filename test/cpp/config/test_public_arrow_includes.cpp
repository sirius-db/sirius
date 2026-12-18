// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include <duckdb/common/arrow/arrow.hpp>
#include <sirius-c/arrow.h>
#if __has_include(<arrow/c/abi.h>)
#include <arrow/c/abi.h>
#endif

#include <string_view>
#include <type_traits>

static_assert(std::string_view(ARROW_STATISTICS_KEY_ROW_COUNT_EXACT) == "ARROW:row_count:exact");
static_assert(
  std::is_same_v<decltype(ArrowArrayStream::get_next), int (*)(ArrowArrayStream*, ArrowArray*)>);
