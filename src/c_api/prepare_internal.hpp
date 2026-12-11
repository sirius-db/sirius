// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "c_api/plan_internal.hpp"
#include "planner/prepared_plan.hpp"

#include <sirius-c/plan/prepare.h>

namespace sirius::scan_manager {
class sirius_scan_manager;
}

namespace sirius::c_api {

/// Check every bound file of one scan against its schema, unless source_check is at open.
void verify_parquet_files(const planner::bound_parquet_scan& scan,
                          scan_manager::sirius_scan_manager& manager,
                          sirius_source_check source_check);

}  // namespace sirius::c_api

struct sirius_prepared_plan {
  std::shared_ptr<duckdb::SiriusContext> engine;
  sirius::c_api::plan::owner<sirius_plan> plan;
  std::unique_ptr<const sirius::planner::prepared_node> root;
  int device_id;
};
