// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sirius-c/plan/prepare.h>

namespace sirius::planner {
struct bound_parquet_scan;
}

namespace sirius::scan_manager {
class sirius_scan_manager;
}

namespace sirius::c_api {

/// Check every bound file of one scan against its schema, unless source_check is at open.
void verify_parquet_files(const planner::bound_parquet_scan& scan,
                          scan_manager::sirius_scan_manager& manager,
                          sirius_source_check source_check);

}  // namespace sirius::c_api
