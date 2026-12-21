// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/paimon/paimon_append_plan.hpp"

#include "op/scan/paimon/paimon_manifest_admission.hpp"
#include "sirius/exception.hpp"
#include "yyjson.hpp"

#include <paimon/catalog/identifier.h>
#include <paimon/defs.h>
#include <paimon/executor.h>
#include <paimon/fs/file_system.h>
#include <paimon/io/byte_array_input_stream.h>
#include <paimon/memory/bytes.h>
#include <paimon/scan_context.h>
#include <paimon/table/source/data_split.h>
#include <paimon/table/source/plan.h>
#include <paimon/table/source/table_scan.h>

#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR

#include <arrow/c/abi.h>
#include <dlfcn.h>
#include <paimon/memory/memory_pool.h>
#include <paimon/table/source/split_read_descriptor.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <set>
#include <string_view>
#include <system_error>
#include <thread>

namespace sirius::op::scan {
void check_paimon_stop(scan_manager::preparation_stop_token const& stop)
{
  if (!stop.stop_requested()) return;
  // A standalone token has no coordinator reason. Explicit user cancellation
  // and standalone interruption must reach the frontend as query_interrupted.
  using scan_manager::stop_reason;
  if (stop.reason().value_or(stop_reason::user_cancel) == stop_reason::user_cancel)
    throw query_interrupted();
  // Worker shutdown must neither turn normal EOS into an interrupt nor
  // replace a peer's original failure with a new user cancellation.
  throw std::system_error(std::make_error_code(std::errc::operation_canceled));
}

namespace {
using namespace duckdb_yyjson;
using paimon::Status;
using path  = std::filesystem::path;
using token = scan_manager::preparation_stop_token;

void require(bool ok, char const* message)
{
  if (!ok) throw paimon_planning_error(paimon_refusal::unsupported, message);
}

std::string text(yyjson_val* v)
{
  require(yyjson_is_str(v) && yyjson_get_len(v), "Expected Paimon string");
  std::string s(yyjson_get_str(v), yyjson_get_len(v));
  require(s.find('\0') == s.npos, "NUL in Paimon metadata");
  return s;
}

template <class F>
void object(yyjson_val* obj, F visit)
{
  require(yyjson_is_obj(obj), "Invalid Paimon object");
  std::set<std::string> seen;
  size_t i, n;
  yyjson_val *k, *v;
  yyjson_obj_foreach(obj, i, n, k, v)
  {
    auto name = text(k);
    require(seen.insert(name).second, "Duplicate Paimon key");
    visit(name, v);
  }
}

auto parse(std::string_view bytes)
{
  std::unique_ptr<yyjson_doc, decltype(&yyjson_doc_free)> doc(
    yyjson_read(bytes.data(), bytes.size(), 0), yyjson_doc_free);
  require(bool(doc), "Invalid Paimon JSON");
  object(yyjson_doc_get_root(doc.get()), [](auto const&, auto*) {});
  return doc;
}

bool number(yyjson_val* obj, char const* key, int64_t expected)
{
  auto value = yyjson_obj_get(obj, key);
  return yyjson_is_uint(value) && yyjson_get_uint(value) == uint64_t(expected);
}

bool packing_key(std::string const& key)
{
  return key == "source.split.target-size" || key == "source.split.open-file-cost";
}

int field_precision(std::string_view type)
{
  if (type == "BIGINT") return 0;
  if (type == "DECIMAL(12, 2)") return 12;
  if (type == "DECIMAL(15, 2)") return 15;
  throw paimon_planning_error(paimon_refusal::unsupported, "Unsupported Paimon field");
}

void table_option(std::string const& key, std::string const& value)
{
  require((key == "file.format" && value == "parquet") ||
            (key == "manifest.format" && value == "avro") || (key == "bucket" && value == "-1") ||
            (key == "write-only" && value == "true") ||
            (key == "manifest.compression" && (value == "zstd" || value == "null")) ||
            ((key == "snapshot.num-retained.min" || key == "snapshot.num-retained.max") &&
             !value.empty() && value.find_first_not_of("0123456789") == value.npos),
          "Unsupported Paimon table option");
}

std::vector<paimon_plan_field> bind_fields(paimon_read_metadata const& m,
                                           std::vector<int32_t> const& ids,
                                           std::vector<paimon_plan_field>& all,
                                           std::map<std::string, std::string>& options,
                                           bool& dv,
                                           int32_t& keyed_buckets)
{
  path table(m.path);
  require(table.is_absolute() && table.has_filename() &&
            table.lexically_normal().native() == m.path && m.path.find('\0') == m.path.npos &&
            m.branch == "main" && m.schema_id == 0 && (!m.snapshot_id || *m.snapshot_id > 0),
          "Unsupported Paimon binding");
  paimon::Identifier identifier(table.parent_path().filename().string(), table.filename().string());
  auto system = identifier.IsSystemTable();
  auto branch = identifier.GetBranchNameOrDefault();
  require(table.parent_path().filename() != "sys" && system.ok() && !system.value() &&
            branch.ok() && branch.value() == "main",
          "Expected ordinary Paimon table");
  auto doc   = parse(m.schema_json);
  auto root  = yyjson_doc_get_root(doc.get());
  auto empty = [&](char const* key) {
    auto a = yyjson_obj_get(root, key);
    return yyjson_is_arr(a) && yyjson_arr_size(a) == 0;
  };
  require(number(root, "version", 3) && number(root, "id", m.schema_id) && empty("partitionKeys"),
          "Expected unpartitioned Paimon schema");
  auto opts = yyjson_obj_get(root, "options");
  dv        = false;
  if (empty("primaryKeys")) {
    auto target = yyjson_obj_get(opts, "source.split.target-size");
    auto cost   = yyjson_obj_get(opts, "source.split.open-file-cost");
    if (target || cost)
      require(target && cost && text(target) == "1 mb" && text(cost) == "1 mb",
              "Unsupported Paimon table packing");
    object(opts, [](auto const& k, auto v) {
      if (packing_key(k) || (k == "file.compression" && text(v) == "zstd")) return;
      table_option(k, text(v));
    });
  } else {
#ifndef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
    require(false, "Keyed Paimon reads require split descriptors");
#else
    auto keys = yyjson_obj_get(root, "primaryKeys");
    require(yyjson_is_arr(keys) && yyjson_arr_size(keys) == 1, "Expected one Paimon primary key");
    dv = yyjson_obj_get(opts, "deletion-vectors.enabled") != nullptr;
    object(opts, [dv](auto const& k, auto v) {
      require(k == "file.format" || k == "manifest.format" || k == "bucket" ||
                k == "merge-engine" || (dv && k == "deletion-vectors.enabled") ||
                (dv && k == "file.compression" && text(v) == "zstd"),
              dv ? "Unsupported Paimon DV option" : "Unsupported Paimon MOR option");
    });
    auto option    = [&](char const* key) { return text(yyjson_obj_get(opts, key)); };
    auto buckets   = option("bucket");
    auto end       = buckets.data() + buckets.size();
    auto [ptr, ec] = std::from_chars(buckets.data(), end, keyed_buckets);
    require(ec == std::errc{} && ptr == end && keyed_buckets > 0 && buckets.front() != '0' &&
              option("file.format") == "parquet" && option("manifest.format") == "avro" &&
              option("merge-engine") == "deduplicate" &&
              (!dv || option("deletion-vectors.enabled") == "true"),
            "Unsupported keyed Paimon profile");
#endif
  }
  options = m.options;
  // Keep explicit metadata codecs visible to both scan and read contexts.
  if (auto codec = yyjson_obj_get(opts, "manifest.compression")) {
    auto value             = text(codec);
    auto const& configured = options.try_emplace("manifest.compression", value).first->second;
    require(configured == value, "Conflicting Paimon manifest codec");
  }
  for (auto const& [k, v] : m.options) {
    if ((k == "branch" && v == "main") || (k == "file-system" && v == "local") ||
        (k == "scan.mode" && v == "from-snapshot-full") ||
        (k == "scan.snapshot-id" && m.snapshot_id && v == std::to_string(*m.snapshot_id)) ||
        (k == "read.batch-size" && v == "2048"))
      continue;
    if (!keyed_buckets && (packing_key(k) || k == "file.compression")) {
      if (auto stored = yyjson_obj_get(opts, k.c_str())) {
        require(text(stored) == v, "Conflicting Paimon table property");
        options.erase(k);
        continue;
      }
    }
    // These read options change packing only. Do not admit arbitrary SDK size expressions.
    if (packing_key(k)) {
      require(!keyed_buckets, "Cannot repack keyed Paimon inputs");
      int64_t bytes{};
      auto end       = v.data() + v.size();
      auto [ptr, ec] = std::from_chars(v.data(), end, bytes);
      require(ec == std::errc{} && ptr == end && bytes > 0 && bytes <= INT32_MAX,
              "Unsupported Paimon split size");
      continue;
    }
    require(k.find('\0') == k.npos, "NUL in Paimon read option");
    if (!keyed_buckets) {
      table_option(k, v);
      if (k == "manifest.compression") continue;
    }
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
    // The provider also reports table properties. Only strip identical copies.
    require(text(yyjson_obj_get(opts, k.c_str())) == v, "Conflicting Paimon read option");
    options.erase(k);
#endif
  }
  auto fields = yyjson_obj_get(root, "fields");
  auto count  = yyjson_arr_size(fields);
  require(count && count <= INT32_MAX && number(root, "highestFieldId", count - 1) &&
            !ids.empty() && ids.size() <= count,
          "Invalid Paimon field list");
  std::vector<paimon_plan_field> result;
  std::set<std::string> names;
  for (size_t i = 0; i < count; ++i) {
    auto f = yyjson_arr_get(fields, i);
    object(f, [](auto const&, auto*) {});
    auto name     = text(yyjson_obj_get(f, "name"));
    auto type     = text(yyjson_obj_get(f, "type"));
    bool nullable = !type.ends_with(" NOT NULL");
    if (!nullable) type.resize(type.size() - 9);
    field_precision(type);
    require(number(f, "id", i) && names.insert(name).second && !name.starts_with("_") &&
              name.find('.') == name.npos,
            "Unsupported Paimon field");
    all.push_back({int32_t(i), name, type, nullable});
  }
  if (keyed_buckets)
    require(count == 2 &&
              all[0].name == text(yyjson_arr_get_first(yyjson_obj_get(root, "primaryKeys"))) &&
              all[0].type == "BIGINT" && !all[0].nullable && all[1].type == "BIGINT" &&
              all[1].nullable,
            "Unsupported keyed Paimon layout");
  std::set<int32_t> seen;
  for (auto id : ids) {
    require(id >= 0 && size_t(id) < count && seen.insert(id).second,
            "Missing or repeated Paimon field ID");
    result.push_back(all[id]);
  }
  return result;
}

// Keep the original reservation alive across all SDK borrowers. Reallocation
// admits both live buffers before copying and freeing the original.
class planning_pool final : public paimon::MemoryPool {
 public:
  planning_pool(uint64_t limit, std::shared_ptr<void> claim)
    : limit_(limit), claim_(std::move(claim))
  {
  }
  void* Malloc(uint64_t bytes, uint64_t alignment) override
  {
    std::lock_guard lock(mutex_);
    if (bytes > limit_ - inner_->CurrentUsage()) {
      refused = true;
      throw paimon_pool_exhausted{};
    }
    return inner_->Malloc(bytes, alignment);
  }
  void* Realloc(void* p, size_t old, size_t size, uint64_t alignment) override
  {
    auto next = Malloc(size, alignment);
    if (p) {
      std::memcpy(next, p, std::min(old, size));
      Free(p, old);
    }
    return next;
  }
  void Free(void* p, uint64_t size) override
  {
    if (p) inner_->Free(p, size);
  }
  uint64_t CurrentUsage() const override { return inner_->CurrentUsage(); }
  uint64_t MaxMemoryUsage() const override { return inner_->MaxMemoryUsage(); }
  std::atomic<bool> refused{false};

 private:
  uint64_t limit_;
  std::shared_ptr<void> claim_;
  std::unique_ptr<paimon::MemoryPool> inner_ = paimon::GetMemoryPool();
  std::mutex mutex_;
};
class inline_executor final : public paimon::Executor {
 public:
  void Add(std::function<void()> task) override { task(); }
  void ShutdownNow() override {}
  uint32_t GetThreadNum() const override { return 1; }
};

bool manifest_basename(std::string_view name)
{
  constexpr std::string_view prefix = "manifest-";
  return name.starts_with(prefix) && name.size() > prefix.size() &&
         name.find_first_of(std::string_view("/\0", 2)) == name.npos;
}

class admitted_planning_stream final : public paimon::ByteArrayInputStream {
 public:
  admitted_planning_stream(paimon::pooled_unique_ptr<paimon::Bytes> bytes, std::string path)
    : ByteArrayInputStream(bytes->data(), static_cast<int64_t>(bytes->size())),
      bytes_(std::move(bytes)),
      path_(std::move(path))
  {
  }

  paimon::Result<std::string> GetUri() const override { return path_; }

 private:
  paimon::pooled_unique_ptr<paimon::Bytes> bytes_;
  std::string path_;
};

// All planning I/O runs synchronously on the caller's preparation lane via
// inline_executor. Hand the decoder the exact bytes whose framing was admitted.
class planning_filesystem final : public paimon::FileSystem {
 public:
  planning_filesystem(paimon_read_metadata const& m,
                      paimon_planning_environment const& env,
                      std::shared_ptr<planning_pool> pool,
                      token stop,
                      bool dv)
    : table_(m.path),
      snapshot_(*m.snapshot_id),
      schema_(m.schema_id),
      schema_json_(m.schema_json),
      dv_(dv),
      local_(env.filesystem),
      limits_(env.limits),
      pool_(std::move(pool)),
      stop_(std::move(stop))
  {
  }

  paimon::Result<std::unique_ptr<paimon::InputStream>> Open(std::string const& name) const override
  {
    PAIMON_RETURN_NOT_OK(check_thread());
    // Hints are outside this bound view. The SDK retries missing hints, then
    // asks ListDir for the available versions.
    if (name == table_ / "snapshot" / "LATEST" || name == table_ / "snapshot" / "EARLIEST")
      return Status::IOError("No hints in a bound scan");
    if (error_) return *error_;
    try {
      auto result = admit(name);
      if (!result.ok()) error_ = result.status();
      return result;
    } catch (paimon_planning_error const& e) {
      // The caller's binding was checked before planning. Malformed metadata
      // on disk is a read failure, never a reason to replay the query.
      error_ = Status::IOError(e.what());
    } catch (paimon_pool_exhausted const&) {
      error_ = pool_limit();
    }
    return *error_;
  }
  paimon::Result<std::unique_ptr<paimon::InputStream>> Open(
    paimon::FileStatus const& file) const override
  {
    return Open(file.GetPath());
  }
  paimon::Result<paimon::FileStatus> GetFileStatus(std::string const& name) const override
  {
    PAIMON_RETURN_NOT_OK(before_io());
    return local_->GetFileStatus(name);
  }
  paimon::Result<bool> Exists(std::string const& name) const override
  {
    PAIMON_RETURN_NOT_OK(before_io());
    return local_->Exists(name);
  }
  // The stock SDK checks version availability even with a specified ID.
  // Expose only real, retained files. Do not enumerate the storage directory.
  Status ListDir(std::string const& dir, std::vector<paimon::BasicFileStatus>* out) const override
  {
    PAIMON_RETURN_NOT_OK(before_io());
    path file;
    if (dir == table_ / "snapshot")
      file = table_ / "snapshot" / ("snapshot-" + std::to_string(snapshot_));
    else if (dir == table_ / "schema") {
      PAIMON_ASSIGN_OR_RAISE(auto evolved,
                             local_->Exists((table_ / "schema" / "schema-1").string()));
      if (evolved) return unexpected();
      file = table_ / "schema" / "schema-0";
    } else
      return unexpected();
    PAIMON_ASSIGN_OR_RAISE(auto status, GetFileStatus(file.string()));
    out->emplace_back(status.GetPath(), status.IsDir());
    return Status::OK();
  }
  Status ListFileStatus(std::string const&, std::vector<paimon::FileStatus>*) const override
  {
    return unexpected();
  }
  paimon::Result<std::unique_ptr<paimon::OutputStream>> Create(std::string const&,
                                                               bool) const override
  {
    return unexpected();
  }
  Status Mkdirs(std::string const&) const override { return unexpected(); }
  Status Rename(std::string const&, std::string const&) const override { return unexpected(); }
  Status Delete(std::string const&, bool) const override { return unexpected(); }

  // The SDK collects manifest futures in submission order. Its first failure
  // can precede a later filesystem refusal, even on an inline executor.
  void check(Status const& status) const
  {
    if (status.IsCancelled()) check_paimon_stop(stop_);
    // The pinned SDK preserves the exact status of the failing operation.
    // Never attribute an earlier SDK failure to a later refusal by matching text.
    if (!status.ok() && !(error_ && status.Equals(*error_))) {
      if (pool_->refused &&
          (status.IsOutOfMemory() ||
           (status.IsInvalid() &&
            status.message().find(paimon_pool_exhausted::marker) != std::string::npos)))
        throw paimon_planning_error(paimon_refusal::limit, pool_limit().ToString());
      throw std::runtime_error(status.ToString());
    }
    if (error_) {
      if (error_->IsCancelled()) check_paimon_stop(stop_);
      if (error_->IsCapacityError())
        throw paimon_planning_error(paimon_refusal::limit, error_->ToString());
      require(!error_->IsNotImplemented(), error_->ToString().c_str());
      throw std::runtime_error(error_->ToString());
    }
    if (pool_->refused)
      throw paimon_planning_error(paimon_refusal::limit, "Paimon max_pool_bytes exceeded");
  }
  void verify() const
  {
    require(!dv_ || index_verified_, "SDK bypassed Paimon DV index manifest");
    require(verified_schema_ && opened_[0] && opened_[1], "SDK bypassed admitted metadata");
  }

 private:
  Status check_thread() const
  {
    if (std::this_thread::get_id() != planner_thread_)
      return Status::Invalid("Unexpected Paimon planning thread");
    return Status::OK();
  }
  Status unexpected() const
  {
    PAIMON_RETURN_NOT_OK(check_thread());
    if (!error_) error_ = Status::NotImplemented("Unexpected operation in bound Paimon planning");
    return *error_;
  }
  static Status pool_limit() { return Status::CapacityError("Paimon max_pool_bytes exceeded"); }
  Status before_io() const
  {
    PAIMON_RETURN_NOT_OK(check_thread());
    if (error_) return *error_;
    if (pool_->refused) return pool_limit();
    if (stop_.stop_requested()) return Status::Cancelled("Paimon planning stopped");
    return Status::OK();
  }
  Status snapshot_lists(paimon::Bytes const& bytes) const
  {
    auto doc  = parse({bytes.data(), bytes.size()});
    auto root = yyjson_doc_get_root(doc.get());
    if (!number(root, "id", snapshot_) || !number(root, "schemaId", schema_) ||
        !number(root, "version", 3))
      return Status::IOError("Bound Paimon snapshot identity changed");
    auto index   = yyjson_obj_get(root, "indexManifest");
    auto changes = yyjson_obj_get(root, "changelogManifestList");
    if (dv_) {
      if (!index || yyjson_is_null(index))
        return Status::NotImplemented("Missing Paimon DV index manifest");
      auto name = text(index);
      if (!name.starts_with("index-manifest-") || name.find('/') != name.npos ||
          name.find('\0') != name.npos)
        return Status::IOError("Paimon DV index manifest identity mismatch");
      index_name_ = name;
      if (changes && !yyjson_is_null(changes))
        return Status::NotImplemented("Unsupported Paimon changelog");
    }
    if (!dv_ && ((index && !yyjson_is_null(index)) || (changes && !yyjson_is_null(changes))))
      return Status::NotImplemented("Unsupported Paimon snapshot side inputs");
    std::array names{text(yyjson_obj_get(root, "baseManifestList")),
                     text(yyjson_obj_get(root, "deltaManifestList"))};
    if (!manifest_basename(names[0]) || !manifest_basename(names[1]) || names[0] == names[1] ||
        (!lists_[0].empty() && lists_ != names))
      return Status::IOError("Invalid Paimon manifest lists");
    lists_ = std::move(names);
    return Status::OK();
  }

  paimon::Result<std::unique_ptr<paimon::InputStream>> admit(std::string const& name) const
  {
    PAIMON_RETURN_NOT_OK(before_io());
    path file(name);
    bool snapshot = file == table_ / "snapshot" / ("snapshot-" + std::to_string(snapshot_));
    bool schema   = file == table_ / "schema" / "schema-0";
    auto base     = file.filename().string();
    bool index    = dv_ && !lists_[0].empty() && base == index_name_;
    if (name.find('\0') != name.npos || file.lexically_normal().native() != name ||
        (!snapshot && !schema &&
         (file.parent_path() != table_ / "manifest" || (!index && !manifest_basename(base)))))
      return Status::NotImplemented("Unexpected Paimon metadata path ", name);
    bool list = false;
    if (!snapshot && !schema) {
      for (size_t i = 0; i < 2; i++)
        if (base == lists_[i]) {
          if (opened_[i]) return Status::IOError("Repeated manifest list");
          opened_[i] = true;
          list       = true;
        }
      if (!index && !list && (!opened_[0] || !opened_[1]))
        return Status::IOError("Manifest before bound lists");
    }
    PAIMON_ASSIGN_OR_RAISE(auto source, local_->Open(name));
    if (!source) return Status::IOError("Missing Paimon metadata stream");
    // Seek/Tell uses the open handle. LocalFS Length() may stat the path again.
    auto measure = [&]() -> paimon::Result<int64_t> {
      PAIMON_RETURN_NOT_OK(before_io());
      PAIMON_RETURN_NOT_OK(source->Seek(0, paimon::SeekOrigin::FS_SEEK_END));
      PAIMON_RETURN_NOT_OK(before_io());
      return source->GetPos();
    };
    PAIMON_ASSIGN_OR_RAISE(auto length, measure());
    if (length <= 0) return Status::IOError("Invalid Paimon metadata length");
    PAIMON_RETURN_NOT_OK(before_io());
    auto size = uint64_t(length);
    if (schema) {
      if (size > limits_.max_pool_bytes)
        return Status::CapacityError("Paimon schema exceeds planning pool");
    } else if (snapshot) {
      if (size > limits_.max_snapshot_bytes)
        return Status::CapacityError("Paimon max_snapshot_bytes exceeded");
    } else {
      if (size > limits_.max_manifest_file_bytes)
        return Status::CapacityError("Paimon max_manifest_file_bytes exceeded");
      if (size > limits_.max_manifest_bytes - bytes_)
        return Status::CapacityError("Paimon max_manifest_bytes exceeded");
      bytes_ += size;
    }
    PAIMON_RETURN_NOT_OK(before_io());
    PAIMON_RETURN_NOT_OK(source->Seek(0, paimon::SeekOrigin::FS_SEEK_SET));
    PAIMON_RETURN_NOT_OK(before_io());
    auto bytes = paimon::Bytes::AllocateBytes(size, pool_.get());
    for (int64_t offset = 0; offset < length;) {
      PAIMON_RETURN_NOT_OK(before_io());
      auto chunk = std::min<int64_t>(length - offset, 65536);
      PAIMON_ASSIGN_OR_RAISE(auto n, source->Read(bytes->data() + offset, chunk));
      if (n <= 0 || n > chunk) return Status::IOError("Short Paimon metadata read");
      offset += n;
    }
    PAIMON_ASSIGN_OR_RAISE(auto final_size, measure());
    if (final_size != length) return Status::IOError("Paimon metadata size changed");
    PAIMON_RETURN_NOT_OK(source->Close());
    PAIMON_RETURN_NOT_OK(before_io());
    if (schema) {
      auto actual   = parse({bytes->data(), bytes->size()});
      auto expected = parse(schema_json_);
      auto a        = yyjson_doc_get_root(actual.get());
      auto b        = yyjson_doc_get_root(expected.get());
      // yyjson_equals assumes unique keys. A duplicate in storage could
      // otherwise match the same bound key twice and hide a missing field.
      auto unique = [](auto const&, auto*) {};
      object(yyjson_obj_get(a, "options"), unique);
      auto fields = yyjson_obj_get(a, "fields");
      size_t i, n;
      yyjson_val* field;
      yyjson_arr_foreach(fields, i, n, field) { object(field, unique); }
      for (auto key :
           {"id", "version", "fields", "primaryKeys", "partitionKeys", "options", "highestFieldId"})
        if (!yyjson_equals(yyjson_obj_get(a, key), yyjson_obj_get(b, key)))
          return Status::IOError("Bound Paimon schema mismatch");
      verified_schema_ = true;
    } else if (snapshot) {
      PAIMON_RETURN_NOT_OK(snapshot_lists(*bytes));
    } else {
      detail::avro_manifest_frames frames({bytes->data(), bytes->size()});
      PAIMON_ASSIGN_OR_RAISE(auto counts, frames.inspect([&] { return before_io(); }));
      if (counts.largest_block > limits_.max_block_decompressed_bytes)
        return Status::CapacityError("Paimon max_block_decompressed_bytes exceeded");
      auto& used = list ? list_rows_ : entry_rows_;
      auto limit = list ? limits_.max_manifest_list_rows : limits_.max_manifest_entry_rows;
      if (counts.rows > limit - used)
        return Status::CapacityError(list ? "Paimon max_manifest_list_rows exceeded"
                                          : "Paimon max_manifest_entry_rows exceeded");
      used += counts.rows;
      if (index) index_verified_ = true;
    }
    return std::unique_ptr<paimon::InputStream>(
      std::make_unique<admitted_planning_stream>(std::move(bytes), name));
  }

  path table_;
  int64_t snapshot_, schema_;
  std::string schema_json_;
  bool const dv_;
  mutable std::string index_name_;
  std::thread::id const planner_thread_ = std::this_thread::get_id();
  mutable bool index_verified_          = false;
  std::shared_ptr<paimon::FileSystem> local_;
  paimon_planning_limits limits_;
  std::shared_ptr<planning_pool> pool_;
  token stop_;
  mutable bool verified_schema_ = false;
  mutable std::optional<Status> error_;
  mutable std::array<std::string, 2> lists_;
  mutable std::array<bool, 2> opened_{};
  mutable uint64_t bytes_ = 0, list_rows_ = 0, entry_rows_ = 0;
};

template <class T>
T checked(paimon::Result<T> result, planning_filesystem const& fs)
{
  fs.check(result.status());
  return std::move(result).value();
}
}  // namespace

struct paimon_plan_owner {
  mutable std::mutex dv_mutex;
  std::shared_ptr<void> modules;
  std::shared_ptr<paimon::MemoryPool> pool;
  std::unique_ptr<paimon::TableScan> scan;
  std::shared_ptr<paimon::Plan> plan;
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
  std::vector<std::unique_ptr<paimon::SplitReadDescriptor>> descriptors;
  std::vector<paimon_parquet::append_split> raw;
#endif
};

std::mutex& paimon_append_plan::dv_mutex() const
{
  if (!owner) throw std::logic_error("Missing Paimon plan owner");
  return owner->dv_mutex;
}

paimon::SplitReadDescriptor const* paimon_append_plan::descriptor(std::size_t i) const
{
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
  if (owner && i < owner->descriptors.size()) return owner->descriptors[i].get();
#else
  (void)i;
#endif
  return nullptr;
}

#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
std::shared_ptr<void> load_paimon_append_modules()
{
  static const auto modules = [] {
    Dl_info core{};
    if (!dladdr(reinterpret_cast<void const*>(&paimon::GetMemoryPool), &core) || !core.dli_fname)
      throw std::runtime_error("Cannot locate the linked Paimon SDK");
    auto dir    = std::filesystem::canonical(core.dli_fname).parent_path();
    auto loaded = std::make_shared<std::vector<std::shared_ptr<void>>>();
    for (auto plugin : {"libpaimon_local_file_system.so",
                        "libpaimon_avro_file_format.so",
                        "libpaimon_parquet_file_format.so"}) {
      // Registry callbacks outlive individual queries.
      auto* handle = dlopen((dir / plugin).c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
      if (!handle) throw std::runtime_error(dlerror());
      loaded->emplace_back(handle, [](void* ptr) { dlclose(ptr); });
    }
    return loaded;
  }();
  return modules;
}

namespace {
using descriptor = paimon::SplitReadDescriptor;

bool matches_writer(descriptor const& d,
                    paimon_append_plan const& out,
                    std::vector<paimon_plan_field> const& fields,
                    planning_filesystem const& fs,
                    int32_t keyed_buckets)
{
  auto writer = d.WriterSchema(out.schema_id);
  if (!writer || writer->Id() != out.schema_id || !writer->PartitionKeys().empty()) return false;
  auto const& keys = writer->PrimaryKeys();
  if (keyed_buckets ? (writer->NumBuckets() != keyed_buckets || keys.size() != 1 ||
                       keys.front() != fields.front().name || writer->BucketKeys() != keys)
                    : !keys.empty())
    return false;
  auto schema = checked(writer->GetArrowSchema(), fs);
  if (!schema || !schema->release) throw std::runtime_error("Missing Paimon writer schema");
  struct release_schema {
    ArrowSchema* schema;
    ~release_schema() { schema->release(schema); }
  } release{schema.get()};
  if (schema->dictionary || !schema->format || std::string_view(schema->format) != "+s" ||
      schema->n_children != static_cast<int64_t>(fields.size()) || !schema->children)
    return false;
  for (auto const& field : fields) {
    auto col       = schema->children[field.id];
    auto precision = field_precision(field.type);
    if (!col || !col->release || !col->name || !col->format || col->dictionary || col->n_children ||
        field.name != col->name ||
        std::string_view(col->format) != (precision == 0    ? "l"
                                          : precision == 15 ? "d:15,2"
                                                            : "d:12,2") ||
        bool(col->flags & ARROW_FLAG_NULLABLE) != field.nullable)
      return false;
  }
  return true;
}

bool describe_append(paimon_plan_owner& owner,
                     paimon_append_plan const& out,
                     paimon::ReadContext const& read,
                     std::vector<paimon_plan_field> const& writer,
                     planning_filesystem const& fs,
                     token stop,
                     int32_t keyed_buckets,
                     path const& table,
                     bool mor)
{
  std::vector<descriptor::Rule> rules;
  if (mor) rules.push_back(descriptor::Rule::DEDUPLICATE_V1);
  // A later descriptor error must not be hidden by an earlier unsupported route.
  for (size_t i = 0; i < owner.plan->Splits().size(); ++i) {
    check_paimon_stop(stop);
    auto d = checked(descriptor::Describe(*owner.plan, i, read, rules), fs);
    if (!d) throw std::runtime_error("Missing Paimon split descriptor");
    owner.descriptors.push_back(std::move(d));
  }
  for (size_t j = 0; j < owner.descriptors.size(); ++j) {
    check_paimon_stop(stop);
    auto const& d = owner.descriptors[j];
    if (d->GetRoute() != (mor ? descriptor::Route::MERGE : descriptor::Route::RAW) ||
        bool(d->GetMerge()) != bool(mor) || !d->Partition().empty() || d->Files().empty() ||
        !matches_writer(*d, out, writer, fs, keyed_buckets))
      return false;
    for (size_t i = 0; i < d->Files().size(); ++i) {
      check_paimon_stop(stop);
      auto const& f = d->Files()[i];
      if (f.deletion) {
        if (mor) return false;
        auto const& dv = *f.deletion;
        path file(dv.path);
        if (!keyed_buckets || file.parent_path() != table / "index" ||
            file.lexically_normal().native() != dv.path || dv.path.find('\0') != dv.path.npos ||
            !file.filename().string().starts_with("index-") || dv.offset < 1 || dv.length < 12 ||
            dv.offset > INT64_MAX - dv.length ||
            (dv.cardinality && (*dv.cardinality < 0 || *dv.cardinality > f.row_count)))
          return false;
      }
      if (f.offset || f.length != f.file_size || f.format != "parquet" ||
          checked(d->PruningPredicate(i), fs))
        return false;
    }
    if (mor) {
      auto const& merge = *d->GetMerge();
      if (merge.rule != descriptor::Rule::DEDUPLICATE_V1 ||
          merge.key_field_ids != std::vector<int32_t>{0} || merge.groups.size() != 1 ||
          merge.groups.front().runs.empty())
        return false;
      std::vector<bool> covered(d->Files().size());
      for (auto const& run : merge.groups.front().runs) {
        if (run.inputs.empty()) return false;
        for (auto const& input : run.inputs) {
          check_paimon_stop(stop);
          if (input.file_index >= covered.size() || covered[input.file_index] ||
              input.min_key.size() != 1 || input.max_key.size() != 1)
            return false;
          covered[input.file_index] = true;
        }
      }
      if (std::find(covered.begin(), covered.end(), false) != covered.end()) return false;
    }
  }
  return true;
}

void bind_raw(paimon_append_plan& out,
              std::shared_ptr<paimon_plan_owner> const& owner,
              std::vector<paimon_plan_field> const& writer,
              token stop,
              bool dv,
              bool mor)
{
  namespace pq = paimon_parquet;
  using split  = pq::append_split;
  std::vector<pq::field> fields;
  std::vector<bool> selected(writer.size());
  auto add = [&](paimon_plan_field const& f) {
    auto precision = field_precision(f.type);
    fields.push_back({f.id, f.name, precision, precision ? 2 : 0, f.nullable});
    selected[f.id] = true;
  };
  for (auto const& f : out.fields)
    add(f);
  for (auto const& f : writer)
    if (!selected[f.id]) add(f);

  if (dv || mor) {
    fields.push_back({2147483646, "_SEQUENCE_NUMBER", 0, 0, false});
    fields.push_back({2147483645, "_VALUE_KIND", 0, 0, false, true});
    // MERGE consumes key, sequence, kind, value. The shadow key is footer-only.
    if (mor) std::rotate(fields.begin() + 1, fields.begin() + 2, fields.end());
    fields.push_back({1073741823, "_KEY_" + writer.front().name, 0, 0, false});
  }
  for (auto const& group : out.splits) {
    check_paimon_stop(stop);
    split s{*out.snapshot_id,
            out.schema_id,
            owner->raw.size(),
            fields,
            {},
            mor  ? split::eligibility::merge
            : dv ? split::eligibility::raw_dv
                 : split::eligibility::independent_append,
            (dv || mor) ? split::mapping::field_ids : split::mapping::same_schema_names,
            mor ? 4 : out.fields.size()};
    for (auto const& f : group.files)
      s.files.push_back({f.path, f.file_size, f.row_count, f.schema_id});
    owner->raw.push_back(std::move(s));
  }
  // Publish aliases only after the vector has its final storage.
  for (auto const& s : owner->raw)
    out.raw_splits.emplace_back(owner, &s);

  out.admission = mor  ? paimon_append_plan::decision::merge
                  : dv ? paimon_append_plan::decision::raw_dv
                       : paimon_append_plan::decision::raw;
}
}  // namespace
#endif
paimon_split_decision classify_paimon_read(paimon_read_metadata const& m,
                                           std::vector<int32_t> const& ids)
{
  std::vector<paimon_plan_field> writer;
  std::map<std::string, std::string> options;
  int32_t buckets = 0;
  bool dv         = false;
  bind_fields(m, ids, writer, options, dv, buckets);
  return !buckets ? paimon_split_decision::raw
         : dv     ? paimon_split_decision::raw_dv
                  : paimon_split_decision::merge;
}
std::shared_ptr<paimon_append_plan const> plan_paimon_append(paimon_read_metadata const& m,
                                                             std::vector<int32_t> const& ids,
                                                             paimon_planning_environment env,
                                                             token stop)
{
  check_paimon_stop(stop);
  auto out = std::make_shared<paimon_append_plan>();
  std::vector<paimon_plan_field> writer;
  std::map<std::string, std::string> options;
  int32_t keyed_buckets = 0;
  bool dv               = false;
  out->fields           = bind_fields(m, ids, writer, options, dv, keyed_buckets);
  require(!keyed_buckets || (ids.size() == 2 && ids[0] == 0 && ids[1] == 1),
          "Keyed physical projection requires key then value");
  bool const mor   = keyed_buckets && !dv;
  out->snapshot_id = m.snapshot_id;
  out->schema_id   = m.schema_id;
  out->admission   = paimon_append_plan::decision::empty;
  check_paimon_stop(stop);
  if (!m.snapshot_id) return out;
  if (!env.modules || !env.filesystem || !env.reserve_pool)
    throw std::invalid_argument("Missing Paimon planning environment");
  if (!env.limits.max_pool_bytes)
    throw paimon_planning_error(paimon_refusal::limit, "Zero Paimon planning pool");
  auto claim = env.reserve_pool(env.limits.max_pool_bytes);
  check_paimon_stop(stop);
  if (!claim)
    throw paimon_planning_error(paimon_refusal::pressure, "Paimon planning pool unavailable");
  auto owner        = std::make_shared<paimon_plan_owner>();
  owner->modules    = env.modules;
  auto pool         = std::make_shared<planning_pool>(env.limits.max_pool_bytes, std::move(claim));
  owner->pool       = pool;
  auto fs           = std::make_shared<planning_filesystem>(m, env, pool, stop, dv);
  options["branch"] = "main";
  options["scan.mode"]        = "from-snapshot-full";
  options["scan.snapshot-id"] = std::to_string(*m.snapshot_id);
  options[paimon::Options::SCAN_MANIFEST_ENTRY_CACHE_MAX_SNAPSHOTS] = "0";
  check_paimon_stop(stop);
  try {
    paimon::ScanContextBuilder builder(m.path);
    auto context = checked(builder.SetOptions(options)
                             .SetTableSchema(m.schema_json)
                             .WithFileSystem(fs)
                             .WithMemoryPool(pool)
                             .WithExecutor(std::make_shared<inline_executor>())
                             .Finish(),
                           *fs);
    owner->scan  = checked(paimon::TableScan::Create(std::move(context)), *fs);
    check_paimon_stop(stop);
    owner->plan = checked(owner->scan->CreatePlan(), *fs);
  } catch (paimon_pool_exhausted const&) {
    throw paimon_planning_error(paimon_refusal::limit, "Paimon max_pool_bytes exceeded");
  }
  check_paimon_stop(stop);
  if (!owner->plan || owner->plan->SnapshotId() != m.snapshot_id)
    throw std::runtime_error("SDK did not retain bound Paimon snapshot");
  fs->verify();
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
  // The SDK can filter level-zero files. Without a descriptor there is no
  // validation result to distinguish that case from a genuinely empty table.
  if (keyed_buckets && owner->plan->Splits().empty()) {
    out->admission = paimon_append_plan::decision::missing_split_eligibility;
    return out;
  }
  if (!owner->plan->Splits().empty()) {
    try {
      auto read = checked(paimon::ReadContextBuilder(m.path)
                            .SetOptions(options)
                            .SetTableSchema(m.schema_json)
                            .SetReadFieldIds(ids)
                            // A descriptor retains this filesystem for later mask reads.
                            .WithFileSystem(dv ? env.filesystem : fs)
                            .WithMemoryPool(pool)
                            .WithExecutor(std::make_shared<inline_executor>())
                            .EnablePrefetch(false)
                            .Finish(),
                          *fs);
      if (!read || read->GetReadFieldIds() != ids)
        throw std::runtime_error("Paimon read context changed the projection");
      if (!describe_append(*owner, *out, *read, writer, *fs, stop, keyed_buckets, m.path, mor)) {
        check_paimon_stop(stop);
        out->admission = paimon_append_plan::decision::missing_split_eligibility;
        // The descriptor API declines dynamic packing and explicit manifest codecs. Preserve only
        // the stock unkeyed file inventory, never a partial set of descriptors.
        if (keyed_buckets || !(m.options.contains("source.split.target-size") ||
                               m.options.contains("source.split.open-file-cost") ||
                               options.contains("manifest.compression")))
          return out;
        owner->descriptors.clear();
      }
    } catch (paimon_pool_exhausted const&) {
      throw paimon_planning_error(paimon_refusal::limit, "Paimon max_pool_bytes exceeded");
    }
  }
#endif
  std::set<int32_t> mor_buckets;
  std::set<std::string> seen;
  for (auto const& split : owner->plan->Splits()) {
    check_paimon_stop(stop);
    // Defend the bound profile even if a future SDK returns a different split shape.
    auto data = dynamic_cast<paimon::DataSplit const*>(split.get());
    require(data && data->Bucket() >= 0 && data->Bucket() < (keyed_buckets ? keyed_buckets : 1),
            "Unsupported Paimon split");
    if (mor) require(mor_buckets.insert(data->Bucket()).second, "Repeated Paimon MOR bucket");
    paimon_plan_split group{data->Bucket(), {}, paimon_split_decision::missing_split_eligibility};
    auto append = [&](std::string const& name, int64_t size, int64_t rows, int64_t schema) {
      check_paimon_stop(stop);
      path file(name);
      require(file.parent_path() == path(m.path) / ("bucket-" + std::to_string(group.bucket)) &&
                file.extension() == ".parquet" && name.find('\0') == name.npos &&
                file.lexically_normal().native() == name && size >= 12 && rows > 0 &&
                schema == m.schema_id && seen.insert(name).second,
              "Unsupported Paimon data file");
      group.files.push_back({name, size, rows, schema});
    };
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
    if (!owner->descriptors.empty()) {
      for (auto const& f : owner->descriptors.at(out->splits.size())->Files())
        append(f.path, f.file_size, f.row_count, f.schema_id);
    } else
#endif
    {
      for (auto const& f : data->GetFileList()) {
        require(f.delete_row_count.value_or(0) == 0, "Unsupported Paimon deletes");
        append(f.file_path, f.file_size, f.row_count, f.schema_id);
      }
    }
    require(!group.files.empty(), "Empty Paimon data split");
    out->splits.push_back(std::move(group));
  }
  if (!out->splits.empty()) {
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
    if (!owner->descriptors.empty()) {
      bind_raw(*out, owner, writer, stop, dv, mor);
      for (auto& split : out->splits)
        split.admission = out->admission;
    }
#else
    out->admission = paimon_split_decision::missing_split_eligibility;
#endif
  }
  out->owner = std::move(owner);
  check_paimon_stop(stop);
  return out;
}
}  // namespace sirius::op::scan
