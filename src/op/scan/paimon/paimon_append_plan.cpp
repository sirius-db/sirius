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
                                           std::vector<int32_t> const& ids)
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
  require(number(root, "version", 3) && number(root, "id", m.schema_id) && empty("primaryKeys") &&
            empty("partitionKeys"),
          "Expected unpartitioned append schema");
  object(yyjson_obj_get(root, "options"), [](auto const& k, auto v) { table_option(k, text(v)); });
  for (auto const& [k, v] : m.options) {
    if ((k == "branch" && v == "main") || (k == "file-system" && v == "local") ||
        (k == "scan.mode" && v == "from-snapshot-full") ||
        (k == "scan.snapshot-id" && m.snapshot_id && v == std::to_string(*m.snapshot_id)) ||
        (k == "read.batch-size" && v == "2048"))
      continue;
    // These read options change packing only. Do not admit arbitrary SDK size expressions.
    if (k == "source.split.target-size" || k == "source.split.open-file-cost") {
      int64_t bytes{};
      auto end       = v.data() + v.size();
      auto [ptr, ec] = std::from_chars(v.data(), end, bytes);
      require(ec == std::errc{} && ptr == end && bytes > 0 && bytes <= INT32_MAX,
              "Unsupported Paimon split size");
      continue;
    }
    table_option(k, v);
  }
  auto fields = yyjson_obj_get(root, "fields");
  auto count  = yyjson_arr_size(fields);
  require(count && count <= INT32_MAX && number(root, "highestFieldId", count - 1) &&
            !ids.empty() && ids.size() <= count,
          "Invalid Paimon field list");
  std::vector<paimon_plan_field> all, result;
  std::set<std::string> names;
  for (size_t i = 0; i < count; ++i) {
    auto f = yyjson_arr_get(fields, i);
    object(f, [](auto const&, auto*) {});
    auto name     = text(yyjson_obj_get(f, "name"));
    auto type     = text(yyjson_obj_get(f, "type"));
    bool nullable = !type.ends_with(" NOT NULL");
    if (!nullable) type.resize(type.size() - 9);
    require(number(f, "id", i) && names.insert(name).second && !name.starts_with("_") &&
              (type == "BIGINT" || type == "DECIMAL(12, 2)"),
            "Unsupported Paimon field");
    all.push_back({int32_t(i), name, type, nullable});
  }
  std::set<int32_t> seen;
  for (auto id : ids) {
    require(id >= 0 && size_t(id) < count && seen.insert(id).second,
            "Missing or repeated Paimon field ID");
    result.push_back(all[id]);
  }
  return result;
}

// The pinned Avro reader translates bad_alloc into Invalid with only what().
// Require both the local refusal flag and this marker before reclassifying it.
struct pool_exhausted final : std::bad_alloc {
  static constexpr auto marker = "[sirius-paimon-planning-pool]";
  char const* what() const noexcept override { return marker; }
};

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
      throw pool_exhausted{};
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
                      token stop)
    : table_(m.path),
      snapshot_(*m.snapshot_id),
      schema_(m.schema_id),
      schema_json_(m.schema_json),
      local_(env.filesystem),
      limits_(env.limits),
      pool_(std::move(pool)),
      stop_(std::move(stop))
  {
  }

  paimon::Result<std::unique_ptr<paimon::InputStream>> Open(std::string const& name) const override
  {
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
    } catch (pool_exhausted const&) {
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
      if (pool_->refused && (status.IsOutOfMemory() ||
                             (status.IsInvalid() &&
                              status.message().find(pool_exhausted::marker) != std::string::npos)))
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
    require(verified_schema_ && opened_[0] && opened_[1], "SDK bypassed admitted metadata");
  }

 private:
  Status unexpected() const
  {
    if (!error_) error_ = Status::NotImplemented("Unexpected operation in bound Paimon planning");
    return *error_;
  }
  static Status pool_limit() { return Status::CapacityError("Paimon max_pool_bytes exceeded"); }
  Status before_io() const
  {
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
    // Java writers can serialize the absent changelog as JSON null.
    auto changes = yyjson_obj_get(root, "changelogManifestList");
    if (yyjson_obj_get(root, "indexManifest") || (changes && !yyjson_is_null(changes)))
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
    if (name.find('\0') != name.npos || file.lexically_normal().native() != name ||
        (!snapshot && !schema &&
         (file.parent_path() != table_ / "manifest" || !manifest_basename(base))))
      return Status::NotImplemented("Unexpected Paimon metadata path ", name);
    bool list = false;
    if (!snapshot && !schema) {
      for (size_t i = 0; i < 2; i++)
        if (base == lists_[i]) {
          if (opened_[i]) return Status::IOError("Repeated manifest list");
          opened_[i] = true;
          list       = true;
        }
      if (!list && (!opened_[0] || !opened_[1]))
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
    }
    return std::unique_ptr<paimon::InputStream>(
      std::make_unique<admitted_planning_stream>(std::move(bytes), name));
  }

  path table_;
  int64_t snapshot_, schema_;
  std::string schema_json_;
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
  std::shared_ptr<void> modules;
  std::shared_ptr<paimon::MemoryPool> pool;
  std::unique_ptr<paimon::TableScan> scan;
  std::shared_ptr<paimon::Plan> plan;
};

std::shared_ptr<paimon_append_plan const> plan_paimon_append(paimon_read_metadata const& m,
                                                             std::vector<int32_t> const& ids,
                                                             paimon_planning_environment env,
                                                             token stop)
{
  check_paimon_stop(stop);
  auto out         = std::make_shared<paimon_append_plan>();
  out->fields      = bind_fields(m, ids);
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
  auto fs           = std::make_shared<planning_filesystem>(m, env, pool, stop);
  auto options      = m.options;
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
  } catch (pool_exhausted const&) {
    throw paimon_planning_error(paimon_refusal::limit, "Paimon max_pool_bytes exceeded");
  }
  check_paimon_stop(stop);
  if (!owner->plan || owner->plan->SnapshotId() != m.snapshot_id)
    throw std::runtime_error("SDK did not retain bound Paimon snapshot");
  fs->verify();
  std::set<std::string> seen;
  for (auto const& split : owner->plan->Splits()) {
    check_paimon_stop(stop);
    // Defend the bound profile even if a future SDK returns a different split shape.
    auto data = dynamic_cast<paimon::DataSplit const*>(split.get());
    require(data && data->Bucket() == 0, "Unsupported Paimon split");
    paimon_plan_split group{data->Bucket(), {}, paimon_split_decision::missing_split_eligibility};
    for (auto const& f : data->GetFileList()) {
      check_paimon_stop(stop);
      path file(f.file_path);
      require(file.parent_path() == path(m.path) / "bucket-0" && file.extension() == ".parquet" &&
                f.file_path.find('\0') == f.file_path.npos &&
                file.lexically_normal().native() == f.file_path && f.file_size > 0 &&
                f.row_count > 0 && f.schema_id == m.schema_id &&
                f.delete_row_count.value_or(0) == 0 && seen.insert(f.file_path).second,
              "Unsupported Paimon data file");
      group.files.push_back({f.file_path, f.file_size, f.row_count, f.schema_id});
    }
    require(!group.files.empty(), "Empty Paimon data split");
    out->splits.push_back(std::move(group));
  }
  if (!out->splits.empty()) out->admission = out->splits.front().admission;
  out->owner = std::move(owner);
  check_paimon_stop(stop);
  return out;
}
}  // namespace sirius::op::scan
