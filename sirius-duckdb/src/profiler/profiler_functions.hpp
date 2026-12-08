// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

namespace duckdb {
class Catalog;
struct CatalogTransaction;
}  // namespace duckdb

namespace sirius_duckdb {

void register_profiler_functions(duckdb::Catalog& catalog, duckdb::CatalogTransaction& transaction);

}  // namespace sirius_duckdb
