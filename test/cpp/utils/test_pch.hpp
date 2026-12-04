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

// Precompiled header of sirius_unittest (cmake/sirius-tests.cmake). Third-party headers only:
// a Sirius header here would make every test file depend on it.

#pragma once

// First: stands in for the `-include variant` of cudf::cudf, which this target drops.
// clang-format off
#include <variant>
// clang-format on

#include <cudf/aggregation.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include <catch.hpp>
#include <cucascade/cudf/datasource.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_repository_manager.hpp>
#include <cucascade/exec/thread_util.hpp>
#include <cucascade/io/datasource_factory.hpp>
#include <cucascade/io/uring/uring_ioctx.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <cucascade/memory/stream_pool.hpp>
#include <cucascade/memory/topology_index.hpp>
#include <duckdb.hpp>
#include <duckdb/common/multi_file/multi_file_data.hpp>
#include <duckdb/function/partition_stats.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/planner/extension_callback.hpp>
#include <duckdb/planner/joinside.hpp>
#include <duckdb/planner/logical_operator.hpp>
#include <duckdb/planner/table_filter_set.hpp>
#include <duckdb/storage/data_table.hpp>
#include <duckdb/storage/single_file_block_manager.hpp>

#include <memory_resource>
