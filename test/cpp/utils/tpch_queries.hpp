/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * See the LICENSE file at the repo root for the full text.
 */

#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>

namespace sirius::test {

//! Path to the canonical TPC-H queries (`test/performance/tpch_queries/orig/`), DuckDB's
//! tpch_queries() texts.
std::filesystem::path tpch_queries_dir();

//! Read canonical TPC-H query `q` (1..22); throws if the file cannot be opened.
std::string read_tpch_query_file(int q);

struct tpch_query_spec {
  std::size_t number;
  std::optional<float> float_tolerance;
  bool retry_once;

  [[nodiscard]] std::string sql() const { return read_tpch_query_file(static_cast<int>(number)); }
};

inline constexpr std::array<tpch_query_spec, 22> kTpchQueries{{
  tpch_query_spec{1, 0.00001f, false},      tpch_query_spec{2, std::nullopt, false},
  tpch_query_spec{3, std::nullopt, false},  tpch_query_spec{4, std::nullopt, true},
  tpch_query_spec{5, std::nullopt, false},  tpch_query_spec{6, std::nullopt, false},
  tpch_query_spec{7, std::nullopt, false},  tpch_query_spec{8, std::nullopt, false},
  tpch_query_spec{9, std::nullopt, false},  tpch_query_spec{10, std::nullopt, false},
  tpch_query_spec{11, std::nullopt, false}, tpch_query_spec{12, std::nullopt, false},
  tpch_query_spec{13, std::nullopt, false}, tpch_query_spec{14, std::nullopt, false},
  tpch_query_spec{15, std::nullopt, false}, tpch_query_spec{16, std::nullopt, false},
  tpch_query_spec{17, std::nullopt, false}, tpch_query_spec{18, std::nullopt, false},
  tpch_query_spec{19, std::nullopt, false}, tpch_query_spec{20, std::nullopt, false},
  tpch_query_spec{21, std::nullopt, false}, tpch_query_spec{22, std::nullopt, false},
}};

}  // namespace sirius::test
