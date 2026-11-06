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

#include "io/scoped_object_store_configs.hpp"

#include <cucascade/io/rest/s3/list_parser.hpp>
#include <duckdb/common/file_system.hpp>
#include <duckdb/common/open_file_info.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace sirius::scan_manager {
class sirius_scan_manager;
}  // namespace sirius::scan_manager

namespace cucascade::io {
class ioctx;
}

namespace sirius::io::s3 {

/// True only for a well-formed @c s3://<bucket>/<key> (case-insensitive scheme; rejects
/// @c s3://bucket with no key, @c file://, local paths): the paths @ref sirius_httpfs serves.
[[nodiscard]] bool can_handle_s3_path(std::string const& path);
// Identity of a conditional-read-capable Sirius REST handle. Holding the context
// preserves the credential snapshot and allows comparisons across native opens.
struct validated_file_identity {
  std::string object_key;
  std::shared_ptr<cucascade::io::ioctx> access_scope;
  bool operator==(validated_file_identity const&) const = default;
};
validated_file_identity validated_identity(duckdb::FileHandle&);

// Pins the access scope for synchronous native auxiliary reads on one connection.
// Native footer and row-group opens use this context; destruction restores ordinary opens.
class scoped_native_read_context {
 public:
  scoped_native_read_context(duckdb::ClientContext&,
                             std::string path,
                             std::shared_ptr<cucascade::io::ioctx>);
  ~scoped_native_read_context();
  scoped_native_read_context(scoped_native_read_context const&)            = delete;
  scoped_native_read_context& operator=(scoped_native_read_context const&) = delete;

 private:
  duckdb::ClientContext& context_;
};

/// @brief DuckDB FileSystem subsystem that lets DuckDB's native @c read_parquet
/// BIND an @c s3:// object through Sirius's per-connection REST io backend.
///
/// Purpose: make the transparent form work —
/// @code
///   SET gpu_execution = true;
///   SELECT ... FROM read_parquet('s3://bucket/file.parquet');
/// @endcode
/// without loading httpfs and without the @c sirius_read_parquet rewrite. DuckDB
/// binds @c read_parquet('s3://') by reading the parquet footer through this
/// FileSystem (positional reads via the routed @c rest_ioctx); the resulting
/// native @c read_parquet scan is then captured by the transparent optimizer
/// hook and executed on GPU, where the actual column data is read via the same
/// routed ioctx (NOT through this FileSystem).
///
/// Registered DB-global on the VirtualFileSystem; the object itself is
/// **stateless** (holds no ioctx). The per-connection backend is resolved
/// lazily in @ref OpenFile via the injected @c FileOpener -> @c ClientContext ->
/// @c SiriusContext: the @c ClientFileSystem (@c OpenerFileSystem) layer supplies
/// the opener even though the parquet reader calls @c OpenFile with a null opener.
///
/// **GPU-only / no CPU fallback:** @ref OpenFile refuses to open an @c s3:// path
/// unless @c gpu_execution is enabled on the connection. The GPU path reads via
/// the routed ioctx. The filesystem also serves admitted native auxiliary
/// readers (such as Parquet deletes) inside GPU execution; it does not permit
/// CPU fallback. Read-only: write opens are rejected.
class sirius_httpfs : public duckdb::FileSystem {
 public:
  sirius_httpfs() = default;

  /// @ref can_handle_s3_path.
  bool CanHandleFile(const std::string& fpath) override;

  duckdb::unique_ptr<duckdb::FileHandle> OpenFile(
    const std::string& path,
    duckdb::FileOpenFlags flags,
    duckdb::optional_ptr<duckdb::FileOpener> opener = nullptr) override;

  /// A valid LIST-provided @c "file_size" option (the non-negative BIGINT
  /// @ref Glob attaches) selects the parquet footer probe, which resolves size
  /// and stashes the suffix in one GET. Invalid metadata falls back to the
  /// regular HEAD-based open. The internal `sirius_require_strong_identity`
  /// option requires conditional REST reads and bypasses native byte/footer
  /// caches; callers also force `validate_external_file_cache=true` per file.
  duckdb::unique_ptr<duckdb::FileHandle> OpenFileExtended(
    const duckdb::OpenFileInfo& file,
    duckdb::FileOpenFlags flags,
    duckdb::optional_ptr<duckdb::FileOpener> opener) override;

  void Read(duckdb::FileHandle& handle,
            void* buffer,
            int64_t nr_bytes,
            duckdb::idx_t location) override;
  int64_t Read(duckdb::FileHandle& handle, void* buffer, int64_t nr_bytes) override;

  int64_t GetFileSize(duckdb::FileHandle& handle) override;
  duckdb::timestamp_t GetLastModifiedTime(duckdb::FileHandle& handle) override;
  /// The object's ETag captured by this handle's open (HEAD or footer-probe
  /// GET), or empty when the backend sent none.  DuckDB's external file cache
  /// reads it once per caching handle as the validation token; an empty tag
  /// keeps the safe (uncached) bypass. Strict auxiliary opens return an empty
  /// native cache token and non-finite modification time; validated_identity()
  /// still exposes their real object identity and access scope.
  std::string GetVersionTag(duckdb::FileHandle& handle) override;
  /// Forbids byte-cache reuse when this handle's captured policy disabled it.
  duckdb::optional<duckdb::timestamp_t> GetCacheValidUntil(duckdb::FileHandle& handle) override;

  /// Exact key: returns @c {path} when @ref CanHandleFile. A glob pattern
  /// expands via one paginated S3 LIST (see @ref expand_glob) under four
  /// contracts: it is gated like @ref OpenFile (resolvable @c ClientContext,
  /// @c gpu_execution on, no CPU-fallback replay); each match carries its
  /// LIST-provided size so the open needs no HEAD; matched keys are embedded
  /// literally, except a key with a literal @c '?' in a Hive partition segment
  /// throws (it would be silently dropped from partitioning); and zero matches
  /// yield an empty vector.
  duckdb::vector<duckdb::OpenFileInfo> Glob(const std::string& path,
                                            duckdb::FileOpener* opener = nullptr) override;

  void Seek(duckdb::FileHandle& handle, duckdb::idx_t location) override;
  duckdb::idx_t SeekPosition(duckdb::FileHandle& handle) override;
  bool CanSeek() override { return true; }
  bool OnDiskFile(duckdb::FileHandle& /*handle*/) override { return false; }

  std::string GetName() const override { return "SiriusHttpFS"; }
  // Keep Sirius's GPU-only S3 gate in front of httpfs, which DuckDB may
  // autoload after CREATE SECRET and register as another s3:// filesystem.
  bool IsManuallySet() override { return true; }

 protected:
  bool SupportsOpenFileExtended() const override { return true; }
};

/// Expand an @c s3:// glob @p pattern into concrete object URIs via one
/// paginated ListObjectsV2 sweep, streamed page-by-page (peak memory = one
/// page + the matches). The LIST prefix is everything up to the last '/'
/// before the first wildcard, so the sweep is server-side-narrowed to the
/// table's prefix. Matching follows DuckDB's glob semantics per '/'-segment
/// (@c *, @c ?, @c […] never cross a segment; @c ** crosses). Matches carry
/// their LIST size in @c extended_info->options["file_size"]. Throws (never
/// truncates) once more than @p max_matches keys match — "narrow the glob
/// prefix"; wildcards in the bucket segment are rejected. @p max_matches unset
/// → the backend's configured cap (@c rest.list_max_matches). @p planned, when
/// set, is the S3 configuration to list with instead of the prefix's current one.
duckdb::vector<duckdb::OpenFileInfo> expand_glob(
  std::string const& pattern,
  sirius::scan_manager::sirius_scan_manager& scan_manager,
  std::optional<std::size_t> max_matches                           = std::nullopt,
  sirius::io::scoped_object_store_configs::snapshot const* planned = nullptr);

}  // namespace sirius::io::s3
