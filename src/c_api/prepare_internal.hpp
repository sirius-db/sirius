// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sirius-c/plan/prepare.h>

#include <span>
#include <string>

namespace sirius::scan_manager {
class sirius_scan_manager;
}

namespace sirius::c_api {

/// Check every bound file of one scan against its schema, unless source_check is at open.
void verify_parquet_files(std::span<const std::string> bound_files,
                          const sirius_schema& schema,
                          scan_manager::sirius_scan_manager& manager,
                          sirius_source_check source_check);

}  // namespace sirius::c_api
