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

#pragma once

// Small Parquet files no ordinary writer produces, as base64. Each was written with PyArrow
// and then had its footer edited by hand, so a test can show the scan a footer it must not trust
// (or must still understand). Decode with `duckdb::Blob::FromBase64`.

#include <string_view>

namespace sirius::test::key_range_fixtures {

/// One row group of `optional int32 k` holding 10, 20, 30. The deprecated bounds say 10..30.
/// `min_value`/`max_value` both say 10, and the footer names no column order, so they mean
/// nothing.
inline constexpr std::string_view missing_column_order =
  "UEFSMRUEFRgVHEwVBhUAEgAADCwKAAAAFAAAAB4AAAAVABUUFRgsFQYVEBUGFQYcGAQeAAAAGAQKAAAAFgAo"
  "BB4AAAAYBAoAAAAREQAAAAokAgAAAAYBAgMkABUEGSw1ABgGc2NoZW1hFQIAFQIlAhgBawAWBhkcGRwmABwV"
  "Ahk1AAYQGRgBaxUCFgYWpgEWrgEmQCYIHBgEHgAAABgECgAAABYAKAQKAAAAGAQKAAAAEREAGSwVBBUAFQIA"
  "FQAVEBUCADwpBhkmAAYAAAAWpgEWBiYIFq4BACggcGFycXVldC1jcHAtYXJyb3cgdmVyc2lvbiAyNS4wLjAA"
  "oQAAAFBBUjE=";

/// One row group of `repeated group tags { required int32 a; required int32 b; }` followed by
/// `required int32 k` holding 10, 20, 30. cuDF's reader adds a node to the schema it parsed for
/// such a group, so the schema array is no longer in file order.
inline constexpr std::string_view repeated_group_before_key =
  "UEFSMRUEFRAVFEwVBBUAEgAACBwBAAAAAwAAABUAFR4VIiwVBhUQFQYVBhwYBAMAAAAYBAEAAAAWAigEAwAA"
  "ABgEAQAAABERAAAADzgCAAAABgACAAAAAwUBAwIVBBUQFRRMFQQVABIAAAgcAgAAAAQAAAAVABUeFSIsFQYV"
  "EBUGFQYcGAQEAAAAGAQCAAAAFgIoBAQAAAAYBAIAAAAREQAAAA84AgAAAAYAAgAAAAMFAQMCFQQVGBUcTBUG"
  "FQASAAAMLAoAAAAUAAAAHgAAABUAFQgVDCwVBhUQFQYVBhwYBB4AAAAYBAoAAAAWACgEHgAAABgECgAAABER"
  "AAAABAwCAyQAFQQZXDUAGAZzY2hlbWEVBAA1BBgEdGFncxUEABUCJQAYAWEAFQIlABgBYgAVAiUAGAFrABYG"
  "GRwZPCYAHBUCGTUABhAZKAR0YWdzAWEVAhYGFqgBFrABJjgmCBwYBAMAAAAYBAEAAAAWAigEAwAAABgEAQAA"
  "ABERABksFQQVABUCABUAFRAVAgA8KSYGABkmAgQAAAAmABwVAhk1AAYQGSgEdGFncwFiFQIWBhaoARawASbo"
  "ASa4ARwYBAQAAAAYBAIAAAAWAigEBAAAABgEAgAAABERABksFQQVABUCABUAFRAVAgA8KSYGABkmAgQAAAAm"
  "ABwVAhk1AAYQGRgBaxUCFgYWmgEWogEmoAMm6AIcGAQeAAAAGAQKAAAAFgAoBB4AAAAYBAoAAAAREQAZLBUE"
  "FQAVAgAVABUQFQIAAAAW6gMWBiYIFoIEACggcGFycXVldC1jcHAtYXJyb3cgdmVyc2lvbiAyNS4wLjAZPBwA"
  "ABwAABwAAAB5AQAAUEFSMQ==";

/// repeated_group_before_key with `k` marked OPTIONAL in the footer, the one byte that differs.
/// Its pages still hold no definition levels, so only a check of the footer may open it.
inline constexpr std::string_view repeated_group_before_optional_key =
  "UEFSMRUEFRAVFEwVBBUAEgAACBwBAAAAAwAAABUAFR4VIiwVBhUQFQYVBhwYBAMAAAAYBAEAAAAWAigEAwAAAB"
  "gEAQAAABERAAAADzgCAAAABgACAAAAAwUBAwIVBBUQFRRMFQQVABIAAAgcAgAAAAQAAAAVABUeFSIsFQYVEBUG"
  "FQYcGAQEAAAAGAQCAAAAFgIoBAQAAAAYBAIAAAAREQAAAA84AgAAAAYAAgAAAAMFAQMCFQQVGBUcTBUGFQASAA"
  "AMLAoAAAAUAAAAHgAAABUAFQgVDCwVBhUQFQYVBhwYBB4AAAAYBAoAAAAWACgEHgAAABgECgAAABERAAAABAwC"
  "AyQAFQQZXDUAGAZzY2hlbWEVBAA1BBgEdGFncxUEABUCJQAYAWEAFQIlABgBYgAVAiUCGAFrABYGGRwZPCYAHB"
  "UCGTUABhAZKAR0YWdzAWEVAhYGFqgBFrABJjgmCBwYBAMAAAAYBAEAAAAWAigEAwAAABgEAQAAABERABksFQQV"
  "ABUCABUAFRAVAgA8KSYGABkmAgQAAAAmABwVAhk1AAYQGSgEdGFncwFiFQIWBhaoARawASboASa4ARwYBAQAAA"
  "AYBAIAAAAWAigEBAAAABgEAgAAABERABksFQQVABUCABUAFRAVAgA8KSYGABkmAgQAAAAmABwVAhk1AAYQGRgB"
  "axUCFgYWmgEWogEmoAMm6AIcGAQeAAAAGAQKAAAAFgAoBB4AAAAYBAoAAAAREQAZLBUEFQAVAgAVABUQFQIAAA"
  "AW6gMWBiYIFoIEACggcGFycXVldC1jcHAtYXJyb3cgdmVyc2lvbiAyNS4wLjAZPBwAABwAABwAAAB5AQAAUEFS"
  "MQ==";

}  // namespace sirius::test::key_range_fixtures
