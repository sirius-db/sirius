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

#include <cudf/io/parquet_schema.hpp>

#include <memory>
#include <utility>

namespace sirius::cudf_compat {

// cuDF 26.12 returns a metadata value and newer builds return shared ownership.
inline std::shared_ptr<cudf::io::parquet::FileMetaData const> share_parquet_metadata(
  cudf::io::parquet::FileMetaData metadata)
{
  return std::make_shared<cudf::io::parquet::FileMetaData const>(std::move(metadata));
}

inline std::shared_ptr<cudf::io::parquet::FileMetaData const> share_parquet_metadata(
  std::shared_ptr<cudf::io::parquet::FileMetaData const> metadata)
{
  return metadata;
}

inline cudf::io::parquet::FileMetaData parquet_metadata_value(
  cudf::io::parquet::FileMetaData metadata)
{
  return metadata;
}

inline cudf::io::parquet::FileMetaData parquet_metadata_value(
  std::shared_ptr<cudf::io::parquet::FileMetaData const> const& metadata)
{
  return *metadata;
}

}  // namespace sirius::cudf_compat
