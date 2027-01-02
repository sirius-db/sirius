// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/paimon/paimon_append_plan.hpp"

#include "op/scan/paimon/paimon_manifest_admission.hpp"
#include "sirius/message_exception.hpp"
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

#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)

#include "op/scan/paimon/dv_index_stream.hpp"
#include "op/scan/paimon/sdk_read_plan.hpp"

#include <arrow/c/abi.h>
#include <dlfcn.h>
#include <paimon/memory/memory_pool.h>
#include <paimon/metrics.h>
#include <paimon/predicate/predicate_builder.h>
#include <paimon/read_context.h>
#include <paimon/table/source/scan_metrics.h>
#include <paimon/utils/special_field_ids.h>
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

// Bound both the supplied JSON and its storage counterpart before parsing.
constexpr uint64_t max_schema_bytes = 1024 * 1024;

int field_precision(std::string_view type)
{
  if (type == "BIGINT") return 0;
  if (type == "DECIMAL(12, 2)") return 12;
  if (type == "DECIMAL(15, 2)") return 15;
  throw paimon_planning_error(paimon_refusal::unsupported, "Unsupported Paimon field");
}

void validate_filter_tree(paimon_parquet::filter_node const& node,
                          std::vector<paimon_plan_field> const& all,
                          size_t depth = 0)
{
  using op   = paimon_parquet::filter_node::op;
  using kind = paimon_parquet::filter_literal::kind;
  require(depth <= paimon_parquet::filter_node::max_depth, "Paimon filter nesting exceeds limit");
  if (node.operation == op::and_op || node.operation == op::or_op) {
    require(!node.children.empty() && node.children.size() <= 64 && node.literals.empty(),
            "Invalid Paimon compound filter");
    for (auto const& child : node.children)
      validate_filter_tree(child, all, depth + 1);
    return;
  }
  require(node.children.empty() && node.field_id >= 0 && size_t(node.field_id) < all.size(),
          "Invalid Paimon leaf filter field");
  auto const& field_type = all[size_t(node.field_id)].type;
  auto const expected_kind =
    field_type == "BIGINT" ? kind::bigint
                           : (field_type == "DECIMAL(12, 2)" ? kind::decimal12 : kind::decimal15);
  if (node.operation == op::is_null || node.operation == op::is_not_null) {
    require(node.literals.empty(), "Invalid Paimon null filter literals");
    return;
  }
  if (node.operation == op::in_list || node.operation == op::not_in_list) {
    require(!node.literals.empty() && node.literals.size() <= 64,
            "Invalid Paimon IN filter literals");
  } else {
    require(node.literals.size() == 1, "Invalid Paimon comparison filter literal");
  }
  for (auto const& lit : node.literals) {
    require(lit.type == expected_kind, "Paimon filter literal type mismatch");
    if (expected_kind != kind::bigint) {
      // FromUnscaledLong does not enforce the declared precision. Avoid abs(INT64_MIN).
      auto const bound =
        expected_kind == kind::decimal12 ? 1'000'000'000'000LL : 1'000'000'000'000'000LL;
      require(lit.unscaled > -bound && lit.unscaled < bound, "Paimon decimal out of range");
    }
  }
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

struct table_profile {
  std::vector<paimon_plan_field> fields;
  std::vector<std::string> primary_keys, partition_keys;
  std::vector<int32_t> partitions;
  std::map<std::string, std::string> options;
  int32_t buckets = 0;
  bool dv         = false;
  bool first_row  = false;

  bool keyed() const { return !primary_keys.empty(); }
  bool is_partition(int32_t id) const
  {
    return std::find(partitions.begin(), partitions.end(), id) != partitions.end();
  }
  paimon_split_decision route() const
  {
    if (!keyed()) return paimon_split_decision::raw;
    // Both keyed RAW layouts contain the sequence, row kind and shadow key.
    // Only the physical plan can authorize a read or identify a deletion file.
    return dv || first_row ? paimon_split_decision::raw_dv : paimon_split_decision::merge;
  }
};

std::vector<paimon_plan_field> bind_fields(paimon_read_metadata const& m,
                                           std::vector<int32_t> const& ids,
                                           table_profile& profile,
                                           uint64_t field_room = UINT64_MAX)
{
  require(m.schema_json.size() <= max_schema_bytes, "Paimon schema exceeds maximum size");
  auto& all     = profile.fields;
  auto& options = profile.options;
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
  auto doc  = parse(m.schema_json);
  auto root = yyjson_doc_get_root(doc.get());
  require(number(root, "version", 3) && number(root, "id", m.schema_id), "Invalid Paimon schema");
  auto keys = [&](char const* name) {
    auto array = yyjson_obj_get(root, name);
    require(yyjson_is_arr(array), "Invalid Paimon keys");
    std::vector<std::string> names;
    size_t i, n;
    yyjson_val* value;
    yyjson_arr_foreach(array, i, n, value)
    {
      auto key = text(value);
      require(std::find(names.begin(), names.end(), key) == names.end(), "Duplicate Paimon key");
      names.push_back(std::move(key));
    }
    return names;
  };
  profile.partition_keys = keys("partitionKeys");
  profile.primary_keys   = keys("primaryKeys");
  auto const partitioned = !profile.partition_keys.empty();
#if !defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
  require(!partitioned && !profile.keyed() && !m.filter.has_value(),
          "Paimon reads require a physical read plan");
#endif
  auto opts   = yyjson_obj_get(root, "options");
  auto option = [&](char const* key) { return text(yyjson_obj_get(opts, key)); };
  if (!profile.keyed()) {
    auto target = yyjson_obj_get(opts, "source.split.target-size");
    auto cost   = yyjson_obj_get(opts, "source.split.open-file-cost");
    if (target || cost)
      require(target && cost && text(target) == "1 mb" && text(cost) == "1 mb",
              "Unsupported Paimon table packing");
    object(opts, [partitioned](auto const& k, auto v) {
      if (partitioned && (k == "bucket-key" || (k == "bucket" && text(v) == "1"))) return;
      if (packing_key(k) || (k == "file.compression" && text(v) == "zstd")) return;
      table_option(k, text(v));
    });
  } else {
    profile.dv = yyjson_obj_get(opts, "deletion-vectors.enabled") != nullptr;
    object(opts, [&](auto const& k, auto v) {
      if (k == "bucket" || k == "bucket-key" || k == "merge-engine" ||
          k == "deletion-vectors.enabled" || (k == "file.compression" && text(v) == "zstd"))
        return;
      table_option(k, text(v));
    });
    auto buckets      = option("bucket");
    auto end          = buckets.data() + buckets.size();
    auto [ptr, ec]    = std::from_chars(buckets.data(), end, profile.buckets);
    auto engine       = option("merge-engine");
    profile.first_row = engine == "first-row";
    require(ec == std::errc{} && ptr == end && profile.buckets > 0 && buckets.front() != '0' &&
              option("file.format") == "parquet" && option("manifest.format") == "avro" &&
              (profile.first_row || engine == "deduplicate") &&
              (!profile.dv || (!profile.first_row && option("deletion-vectors.enabled") == "true")),
            "Unsupported keyed Paimon profile");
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
    if (!profile.keyed() && (packing_key(k) || k == "file.compression" ||
                             (partitioned && (k == "bucket" || k == "bucket-key")))) {
      if (auto stored = yyjson_obj_get(opts, k.c_str())) {
        require(text(stored) == v, "Conflicting Paimon table property");
        options.erase(k);
        continue;
      }
    }
    // These read options change packing only. Do not admit arbitrary SDK size expressions.
    if (packing_key(k)) {
      require(!profile.keyed(), "Cannot repack keyed Paimon inputs");
      int64_t bytes{};
      auto end       = v.data() + v.size();
      auto [ptr, ec] = std::from_chars(v.data(), end, bytes);
      require(ec == std::errc{} && ptr == end && bytes > 0 && bytes <= INT32_MAX,
              "Unsupported Paimon split size");
      continue;
    }
    require(k.find('\0') == k.npos, "NUL in Paimon read option");
    if (!profile.keyed()) table_option(k, v);
    if (k == "manifest.compression" && (!profile.keyed() || yyjson_obj_get(opts, k.c_str())))
      continue;
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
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
  // Reject oversized binding storage before reserve or copying names.
  // Classification has no grant. The planner later settles actual capacities
  // together with SDK and split storage, without accumulating this check.
  auto check_room = [&](uint64_t bytes) {
    if (bytes > field_room)
      throw paimon_planning_error(paimon_refusal::limit, "Paimon plan metadata exceeds grant");
    field_room -= bytes;
  };
  // Both lengths are bounded by INT32_MAX above.
  check_room((count + ids.size()) * sizeof(paimon_plan_field));
  std::vector<paimon_plan_field> result;
  all.reserve(count);
  result.reserve(ids.size());
  std::set<std::string_view> names;  // all has reserved every field above.
  size_t i, n;
  yyjson_val* f;
  yyjson_arr_foreach(fields, i, n, f)
  {
    object(f, [](auto const&, auto*) {});
    auto label = yyjson_obj_get(f, "name");
    if (yyjson_is_str(label) && yyjson_get_len(label) > std::string{}.capacity())
      check_room(yyjson_get_len(label) + 1);
    auto name     = text(label);
    auto type     = text(yyjson_obj_get(f, "type"));
    bool nullable = !type.ends_with(" NOT NULL");
    if (!nullable) type.resize(type.size() - 9);
    field_precision(type);
    all.push_back({int32_t(i), std::move(name), type, nullable});
    auto const& key = all.back().name;
    require(number(f, "id", i) && names.insert(key).second && !key.starts_with("_") &&
              key.find('.') == key.npos,
            "Unsupported Paimon field");
  }
  for (auto const& name : profile.partition_keys) {
    auto it = std::find_if(all.begin(), all.end(), [&](auto const& f) { return f.name == name; });
    // Bucket validation below uses literal key=value paths. Exclude keys that
    // Paimon's PartitionPathUtils would escape before comparing physical paths.
    auto const escaped = std::any_of(name.begin(), name.end(), [](unsigned char c) {
      return c < ' ' || c == 0x7f ||
             std::string_view{R"("#%'*/:=?\{}[]^)"}.find(c) != std::string_view::npos;
    });
    require(it != all.end() && it->type == "BIGINT" && !escaped,
            "Unsupported Paimon partition key");
    profile.partitions.push_back(it->id);
  }
  require(profile.partitions.size() < count, "Paimon scan requires a physical field");
  for (auto const& [id, value] : m.partition_equals)
    require(profile.is_partition(id), "Not a Paimon partition field");
  if (m.filter) validate_filter_tree(*m.filter, all);
  if (profile.keyed()) {
    auto const& pk = profile.primary_keys;
    require(count == profile.partitions.size() + 2 && pk.size() == count - 1 &&
              std::find(pk.begin(), pk.end(), all[0].name) != pk.end() && all[0].type == "BIGINT" &&
              !all[0].nullable && all[1].type == "BIGINT" && all[1].nullable,
            "Unsupported keyed Paimon layout");
    for (auto id : profile.partitions)
      require(
        id >= 2 && !all[id].nullable && std::find(pk.begin(), pk.end(), all[id].name) != pk.end(),
        "Unsupported Paimon primary key");
  }
  if (yyjson_obj_get(opts, "bucket-key"))
    require(!profile.is_partition(0) && option("bucket-key") == all.front().name &&
              (profile.keyed() || option("bucket") == "1"),
            "Unsupported Paimon bucket key");
  else if (!profile.keyed() && partitioned && yyjson_obj_get(opts, "bucket"))
    require(option("bucket") == "-1", "Missing Paimon append bucket key");
  std::set<int32_t> seen;
  for (auto id : ids) {
    require(id >= 0 && size_t(id) < count && seen.insert(id).second,
            "Missing or repeated Paimon field ID");
    check_room(paimon_parquet::string_copy_heap_bytes(all[id].name));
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
    std::lock_guard lock(counters_->mutex);
    auto used = counters_->inner->CurrentUsage();
    if (shrunk_ || used > limit_ || bytes > limit_ - used) {
      if (latch_refusal.load(std::memory_order_relaxed)) refused = true;
      throw paimon_pool_exhausted{};
    }
    return counters_->inner->Malloc(bytes, alignment);
  }
  void* Realloc(void* p, size_t old, size_t size, uint64_t alignment) override
  {
    auto next = Malloc(size, alignment);
    if (p) {
      if (size && old) std::memcpy(next, p, std::min(old, size));
      Free(p, old);
    }
    return next;
  }
  void Free(void* p, uint64_t size) override
  {
    if (!p) return;
    std::lock_guard lock(counters_->mutex);
    counters_->inner->Free(p, size);
  }
  // The SDK updates its peak with a load followed by a store. Serialize
  // accounting, never the stream, decode or bitmap iteration.
  struct counters {
    std::mutex mutex;
    std::unique_ptr<paimon::MemoryPool> inner = paimon::GetMemoryPool();
    paimon_append_plan::pool_reading usage()
    {
      std::lock_guard lock(mutex);
      return {inner->CurrentUsage(), inner->MaxMemoryUsage()};
    }
  };
  uint64_t CurrentUsage() const override { return counters_->usage().current_bytes; }
  uint64_t MaxMemoryUsage() const override { return counters_->usage().peak_bytes; }
  auto usage() const { return counters_->usage(); }
  auto observer() const
  {
    return [c = counters_] { return c->usage(); };
  }
  // Reduce the SDK allowance before constructing the corresponding Sirius
  // storage. Planning is serial. Deferred index reads inherit the final cap.
  void limit_sdk(uint64_t grant, uint64_t resident, uint64_t scratch = 0)
  {
    std::lock_guard lock(counters_->mutex);
    if (resident > grant || scratch > grant - resident ||
        counters_->inner->CurrentUsage() > grant - resident - scratch)
      throw paimon_planning_error(paimon_refusal::limit, "Paimon plan metadata exceeds grant");
    limit_ = grant - resident - scratch;
  }
  void seal() { latch_refusal.store(false, std::memory_order_relaxed); }
  uint64_t shrink_to_current()
  {
    std::lock_guard lock(counters_->mutex);
    seal();
    shrunk_ = true;
    limit_  = counters_->inner->CurrentUsage();
    return limit_;
  }
  std::atomic<bool> refused{false};
  std::atomic<bool> latch_refusal{true};

 private:
  uint64_t limit_;
  bool shrunk_ = false;
  std::shared_ptr<void> claim_;
  std::shared_ptr<counters> counters_ = std::make_shared<counters>();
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
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
    // Descriptors keep this filesystem alive. Once sealed, only lazy index
    // reads are allowed; each execution worker checks its own stop token and
    // retries transient pool contention under selection_gate.
    if (sealed_) {
      if (!index_verified_ || !detail::valid_dv_path(table_, name))
        return Status::IOError("Invalid Paimon deletion vector binding");
      PAIMON_ASSIGN_OR_RAISE(auto input, local_->Open(name));
      if (!input) return Status::IOError("Missing Paimon index stream");
      return std::unique_ptr<paimon::InputStream>(
        std::make_unique<detail::dv_index_stream>(std::move(input)));
    }
#endif
    PAIMON_RETURN_NOT_OK(check_thread());
    if (error_) return *error_;
    // The bound view has no global hints. An empty hint makes SnapshotManager
    // use our checked single-snapshot ListDir without retrying a read error.
    if (name == table_ / "snapshot" / "LATEST" || name == table_ / "snapshot" / "EARLIEST")
      return std::unique_ptr<paimon::InputStream>(
        std::make_unique<paimon::ByteArrayInputStream>("", 0));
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
    if (!visible(name)) return unexpected();
    return local_->GetFileStatus(name);
  }
  paimon::Result<bool> Exists(std::string const& name) const override
  {
    PAIMON_RETURN_NOT_OK(before_io());
    if (!visible(name)) return false;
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
    else if (dir == table_ / "schema")
      file = table_ / "schema" / "schema-0";
    else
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

  // Only explicit capability decisions from the bound metadata reader may
  // decline. Neither malformed metadata nor an SDK or storage failure can.
  struct capability_declined {};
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
      if (declined_ && error_->IsNotImplemented() && !pool_->refused) {
        check_paimon_stop(stop_);
        throw capability_declined{};
      }
      throw std::runtime_error(error_->ToString());
    }
    if (pool_->refused)
      throw paimon_planning_error(paimon_refusal::limit, "Paimon max_pool_bytes exceeded");
  }
  void verify() const
  {
    require(index_name_.empty() || index_verified_, "SDK bypassed Paimon DV index manifest");
    require(verified_schema_ && opened_[0] && opened_[1], "SDK bypassed admitted metadata");
  }

  bool tracks_rows() const { return tracks_rows_; }
  void seal()
  {
    // The binding outlives synchronous planning only. Deferred index reads
    // need the table directory and verification flags, never these inputs.
    schema_json_ = {};
    for (auto& list : lists_)
      std::string{}.swap(list);
    std::string{}.swap(index_name_);
    sealed_ = true;
    pool_->seal();
  }
  bool has_index() const { return index_verified_; }
  bool read_data_manifest() const { return read_data_manifest_; }

 private:
  bool visible(std::string const& name) const
  {
    return name == table_ || name == table_ / "snapshot" || name == table_ / "schema" ||
           name == table_ / "schema" / "schema-0" ||
           name == table_ / "snapshot" / ("snapshot-" + std::to_string(snapshot_));
  }
  Status check_thread() const
  {
    if (sealed_) return Status::Invalid("Paimon metadata planning has finished");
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
    auto next = yyjson_obj_get(root, "nextRowId");
    if (next && !yyjson_is_null(next) && !number(root, "nextRowId", 0)) tracks_rows_ = true;
    auto index     = yyjson_obj_get(root, "indexManifest");
    auto changes   = yyjson_obj_get(root, "changelogManifestList");
    bool changelog = changes && !yyjson_is_null(changes);
    if (changelog && !manifest_basename(text(changes)))
      return Status::IOError("Invalid Paimon changelog list");
    // A DV-enabled table need not have any deletion vectors in an older snapshot.
    std::string name;
    if (index && !yyjson_is_null(index)) {
      name                              = text(index);
      constexpr std::string_view prefix = "index-manifest-";
      if (!name.starts_with(prefix) || name.size() == prefix.size() || name.find('/') != name.npos)
        return Status::IOError("Paimon DV index manifest identity mismatch");
    }
    if (!lists_[0].empty() && name != index_name_)
      return Status::IOError("Bound Paimon DV index changed");
    std::array names{text(yyjson_obj_get(root, "baseManifestList")),
                     text(yyjson_obj_get(root, "deltaManifestList"))};
    if (!manifest_basename(names[0]) || !manifest_basename(names[1]) || names[0] == names[1] ||
        (!lists_[0].empty() && lists_ != names))
      return Status::IOError("Invalid Paimon manifest lists");
    if (changelog || (!dv_ && !name.empty()))
      return Status::NotImplemented("Unsupported Paimon snapshot side inputs");
    index_name_ = std::move(name);
    lists_      = std::move(names);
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
      if (size > max_schema_bytes)
        return Status::CapacityError("Paimon schema exceeds maximum size");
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
      auto status = snapshot_lists(*bytes);
      declined_   = status.IsNotImplemented();
      PAIMON_RETURN_NOT_OK(status);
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
      if (counts.unsupported_compression) {
        declined_ = true;
        return Status::NotImplemented("Unsupported Paimon manifest compression");
      }
      used += counts.rows;
      if (index) index_verified_ = true;
      if (!index && !list) read_data_manifest_ = true;
    }
    return std::unique_ptr<paimon::InputStream>(
      std::make_unique<admitted_planning_stream>(std::move(bytes), name));
  }

  path table_;
  int64_t snapshot_, schema_;
  std::string_view schema_json_;
  bool const dv_;
  bool sealed_ = false;
  mutable std::string index_name_;
  std::thread::id const planner_thread_ = std::this_thread::get_id();
  mutable bool tracks_rows_             = false;
  mutable bool read_data_manifest_      = false;
  mutable bool index_verified_          = false;
  std::shared_ptr<paimon::FileSystem> local_;
  paimon_planning_limits limits_;
  std::shared_ptr<planning_pool> pool_;
  token stop_;
  mutable bool verified_schema_ = false;
  mutable bool declined_        = false;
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

namespace {
// Count allocation requests, excluding allocator internals and opaque SDK objects.
struct plan_bytes {
  uint64_t bytes = 0;

  void add(uint64_t size, size_t count = 1)
  {
    if (count && size > (UINT64_MAX - bytes) / count)
      throw paimon_planning_error(paimon_refusal::limit, "Paimon plan size overflow");
    bytes += size * count;
  }

  void filter(paimon_parquet::filter_node const& node,
              std::span<paimon_plan_field const> sdk_fields = {})
  {
    // SDK leaf predicates own a copy of the resolved field name. The
    // compact Sirius file hints retained below carry only a field ID.
    if (!sdk_fields.empty() && node.children.empty())
      add(paimon_parquet::string_copy_heap_bytes(sdk_fields[node.field_id].name));
    if (node.literals.capacity() > decltype(node.literals){}.capacity())
      add(sizeof(paimon_parquet::filter_literal), node.literals.capacity());
    add(sizeof(paimon_parquet::filter_node), node.children.size());
    for (auto const& child : node.children)
      filter(child, sdk_fields);
  }
};
}  // namespace

namespace paimon_parquet {
uint64_t string_copy_heap_bytes(std::string const& value)
{
  // The supported C++11 ABI keeps short strings inside the object.
  if (value.size() <= std::string{}.capacity()) return 0;
#ifdef __GLIBCXX__
  return value.size() + 1;
#else
  // libc++ rounds the capacity of long strings.
  return value.capacity() + 1;
#endif
}

uint64_t field_copy_heap_bytes(field const& value) { return string_copy_heap_bytes(value.name); }

uint64_t file_copy_heap_bytes(file const& value)
{
  plan_bytes cost;
  cost.add(string_copy_heap_bytes(value.path));
  cost.add(sizeof(mapped_field), value.mapping.size());
  for (auto const& m : value.mapping) {
    cost.add(field_copy_heap_bytes(m.target));
    if (auto f = std::get_if<field>(&m.from)) cost.add(field_copy_heap_bytes(*f));
  }
  if (value.pushdown_filter) cost.filter(*value.pushdown_filter);
  return cost.bytes;
}
}  // namespace paimon_parquet

namespace detail {
planning_pool_handle make_planning_pool(uint64_t limit, std::shared_ptr<void> claim)
{
  auto pool = std::make_shared<planning_pool>(limit, std::move(claim));
  return {pool,
          [pool] { return pool->refused.load(); },
          [pool] { pool->seal(); },
          [pool] { return pool->shrink_to_current(); }};
}
}  // namespace detail

struct paimon_plan_owner {
  uint64_t dv_capacity{};
  bool has_index{};
  mutable std::shared_mutex selection_gate;
  std::shared_ptr<void> modules;
  std::shared_ptr<planning_pool> pool;
  // The legacy Plan does not necessarily retain storage once TableScan exits.
  std::shared_ptr<paimon::FileSystem> storage;
  std::shared_ptr<paimon::Plan> plan;
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
  std::vector<paimon::SplitReadDescriptor> descriptors;
#endif
  std::vector<paimon_parquet::append_split> raw;
};

paimon_append_plan::pool_reading paimon_append_plan::pool_usage() const
{
  return owner ? owner->pool->usage() : pool_reading{};
}

std::function<paimon_append_plan::pool_reading()> paimon_append_plan::pool_observer() const
{
  if (!owner) return [] { return pool_reading{}; };
  return owner->pool->observer();
}

std::shared_mutex& paimon_append_plan::selection_gate() const
{
  if (!owner) throw std::logic_error("Missing Paimon plan");
  return owner->selection_gate;
}

bool paimon_append_plan::has_deletion_index() const { return owner && owner->has_index; }

uint64_t paimon_append_plan::dv_capacity_bytes() const { return owner ? owner->dv_capacity : 0; }

paimon::SplitReadDescriptor const* paimon_append_plan::descriptor(std::size_t i) const
{
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
  if (owner && i < owner->descriptors.size()) return &owner->descriptors[i];
#else
  (void)i;
#endif
  return nullptr;
}

#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
std::shared_ptr<void> load_paimon_append_modules()
{
  static const auto modules = [] {
    Dl_info core{};
    if (!dladdr(reinterpret_cast<void const*>(&paimon::GetMemoryPool), &core) || !core.dli_fname)
      throw std::runtime_error("Cannot locate the linked Paimon SDK");
    auto dir    = std::filesystem::canonical(core.dli_fname).parent_path();
    auto loaded = std::make_shared<std::vector<void*>>();
    for (auto plugin : {"libpaimon_local_file_system.so",
                        "libpaimon_avro_file_format.so",
                        "libpaimon_parquet_file_format.so"}) {
      // Registry callbacks outlive individual queries.
      auto* handle = dlopen((dir / plugin).c_str(), RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE);
      if (!handle) {
        auto error = dlerror();
        throw std::runtime_error(error ? error : "Cannot load Paimon SDK module");
      }
      loaded->push_back(handle);
    }
    return loaded;
  }();
  return modules;
}

namespace {
std::shared_ptr<paimon::Predicate> build_sdk_predicate(paimon_parquet::filter_node const& node,
                                                       std::vector<paimon_plan_field> const& all,
                                                       planning_filesystem const& fs)
{
  using op   = paimon_parquet::filter_node::op;
  using kind = paimon_parquet::filter_literal::kind;
  if (node.operation == op::and_op || node.operation == op::or_op) {
    std::vector<std::shared_ptr<paimon::Predicate>> children;
    children.reserve(node.children.size());
    for (auto const& child : node.children)
      children.push_back(build_sdk_predicate(child, all, fs));
    if (children.size() == 1) return std::move(children.front());
    return node.operation == op::and_op ? checked(paimon::PredicateBuilder::And(children), fs)
                                        : checked(paimon::PredicateBuilder::Or(children), fs);
  }
  auto const& f = all.at(static_cast<size_t>(node.field_id));
  auto const ft = f.type == "BIGINT" ? paimon::FieldType::BIGINT : paimon::FieldType::DECIMAL;
  auto make_lit = [](paimon_parquet::filter_literal const& lit) {
    if (lit.type == kind::bigint) return paimon::Literal(lit.unscaled);
    int32_t const prec = lit.type == kind::decimal12 ? 12 : 15;
    return paimon::Literal(paimon::Decimal::FromUnscaledLong(lit.unscaled, prec, 2));
  };
  switch (node.operation) {
    case op::is_null: return paimon::PredicateBuilder::IsNull(f.id, f.name, ft);
    case op::is_not_null: return paimon::PredicateBuilder::IsNotNull(f.id, f.name, ft);
    case op::equal:
      return paimon::PredicateBuilder::Equal(f.id, f.name, ft, make_lit(node.literals[0]));
    case op::not_equal:
      return paimon::PredicateBuilder::NotEqual(f.id, f.name, ft, make_lit(node.literals[0]));
    case op::less_than:
      return paimon::PredicateBuilder::LessThan(f.id, f.name, ft, make_lit(node.literals[0]));
    case op::less_or_equal:
      return paimon::PredicateBuilder::LessOrEqual(f.id, f.name, ft, make_lit(node.literals[0]));
    case op::greater_than:
      return paimon::PredicateBuilder::GreaterThan(f.id, f.name, ft, make_lit(node.literals[0]));
    case op::greater_or_equal:
      return paimon::PredicateBuilder::GreaterOrEqual(f.id, f.name, ft, make_lit(node.literals[0]));
    case op::in_list:
    case op::not_in_list: {
      std::vector<paimon::Literal> values;
      values.reserve(node.literals.size());
      for (auto const& l : node.literals)
        values.push_back(make_lit(l));
      return node.operation == op::in_list
               ? paimon::PredicateBuilder::In(f.id, f.name, ft, values)
               : paimon::PredicateBuilder::NotIn(f.id, f.name, ft, values);
    }
    default: throw std::logic_error("Unexpected Paimon filter node");
  }
}

// Charge visible descriptor storage as soon as Build exposes it. Bound the
// Sirius projection and file copies before admit() materializes mappings.
// Opaque SDK internals, parser and codec scratch are outside this inventory.
void account_descriptor(paimon::SplitReadDescriptor const& d,
                        table_profile const& profile,
                        std::vector<paimon_plan_field> const& requested,
                        plan_bytes& retained,
                        plan_bytes& scratch,
                        token stop)
{
  namespace pq = paimon_parquet;
  using pq::string_copy_heap_bytes;
  auto const& files = d.Files();
  retained.add(sizeof(paimon::FileReadDescriptor), files.capacity());
  retained.add(sizeof(paimon::PartitionValue), d.Partition().capacity());
  if (auto merge = d.GetMergeReadInfo()) {
    retained.add(sizeof(*merge));
    retained.add(sizeof(paimon::Section), merge->sections.capacity());
    for (auto const& section : merge->sections) {
      retained.add(sizeof(paimon::SortedRunInfo), section.sorted_runs.capacity());
      for (auto const& run : section.sorted_runs)
        retained.add(sizeof(size_t), run.file_indices.capacity());
    }
  }
  retained.add(sizeof(pq::partition_value), profile.partitions.size());
  retained.add(sizeof(pq::field), profile.fields.size());
  for (auto const& f : profile.fields)
    retained.add(string_copy_heap_bytes(f.name));
  if (profile.keyed()) {
    retained.add(sizeof(pq::field), 3);  // sequence, kind and key
    retained.add(string_copy_heap_bytes("_SEQUENCE_NUMBER"));
    retained.add(string_copy_heap_bytes("_KEY_" + profile.fields.front().name));
  }
  retained.add(sizeof(pq::file), files.size());
  scratch.add(sizeof(pq::file_mapping), files.size());
  for (auto const& file : files) {
    check_paimon_stop(stop);
    auto const& meta    = file.FileMeta();
    auto const& mapping = file.FieldMapping();
    retained.add(sizeof(meta));
    for (auto const* name : {&meta.file_name, &meta.file_path})
      if (name->capacity() > std::string{}.capacity()) retained.add(name->capacity() + 1);
    retained.add(sizeof(paimon::FieldReadInfo), mapping.capacity());
    retained.add(string_copy_heap_bytes(meta.file_path));  // independent Sirius path
    retained.add(sizeof(pq::mapped_field), mapping.size());
    // Only unchanged writer names qualify. A partition constant has no source name.
    for (auto const& f : requested) {
      bool const partition = profile.is_partition(f.id);
      // keyed_projection erases the target but leaves the vector's slots.
      auto& target = partition && profile.keyed() ? scratch : retained;
      target.add(string_copy_heap_bytes(f.name));
      if (!partition) retained.add(string_copy_heap_bytes(f.name));
    }
    if (profile.route() == paimon_split_decision::merge)
      retained.add(string_copy_heap_bytes("_SEQUENCE_NUMBER"), 2);
  }
}

void bind_raw(paimon_append_plan& out,
              std::shared_ptr<paimon_plan_owner> const& owner,
              table_profile const& profile,
              paimon_parquet::plan_mappings layouts,
              uint64_t* filter_room,
              token stop)
{
  namespace pq       = paimon_parquet;
  using split        = pq::append_split;
  auto const& writer = profile.fields;
  bool const mor     = profile.route() == paimon_split_decision::merge;
  std::vector<pq::field> fields;
  fields.reserve(writer.size() + (profile.keyed() ? 3 : 0));
  std::vector<uint8_t> selected(writer.size());
  auto add = [&](paimon_plan_field const& f) {
    auto precision = field_precision(f.type);
    fields.push_back({f.id, f.name, precision, precision ? 2 : 0, f.nullable});
    selected[f.id] = true;
  };
  bool const mapped_append = !layouts.empty() && !profile.keyed();
  for (auto const& f : out.fields)
    if (mapped_append || !profile.is_partition(f.id)) add(f);
  // Keyed projections retain the full reducer input.
  size_t projection = std::max<size_t>(1, fields.size());
  for (auto const& f : writer)
    if (!selected[f.id] && (mapped_append || !profile.is_partition(f.id))) add(f);

  if (profile.keyed()) {
    using special = paimon::SpecialFieldIds;
    fields.push_back({special::SEQUENCE_NUMBER, "_SEQUENCE_NUMBER", 0, 0, false});
    fields.push_back({special::VALUE_KIND, "_VALUE_KIND", 0, 0, false, true});
    if (mor) {
      std::rotate(fields.begin() + 1, fields.begin() + 2, fields.end());
      projection = 4;
    }
    fields.push_back({special::SYSTEM_FIELD_ID_START + writer.front().id,
                      "_KEY_" + writer.front().name,
                      0,
                      0,
                      false});
  }
  if (!mapped_append)
    for (auto id : profile.partitions)
      add(writer[id]);
  for (auto const& group : out.splits) {
    check_paimon_stop(stop);
    auto& s     = owner->raw.at(group.sdk_split_index);
    s.fields    = s.split_index + 1 == owner->raw.size() ? std::move(fields) : fields;
    s.admission = mor               ? split::eligibility::merge
                  : profile.keyed() ? split::eligibility::raw_dv
                                    : split::eligibility::independent_append;
    s.binding   = profile.keyed() ? split::mapping::field_ids : split::mapping::same_schema_names;
    s.projection_count = projection;
    s.partition.reserve(profile.partitions.size());
    for (auto const& part : out.descriptor(s.split_index)->Partition()) {
      std::optional<int64_t> value;
      if (!part.value.IsNull()) value = part.value.GetValue<int64_t>();
      s.partition.push_back({part.field_id, value});
    }
    auto& mappings = layouts.at(s.split_index);
    if (mappings.size() != s.files.size())
      throw std::runtime_error("Incomplete Paimon file layouts");
    for (size_t i = 0; i < s.files.size(); ++i) {
      if (filter_room) {
        auto const& file = out.descriptor(s.split_index)->Files().at(i);
        // FieldIndex is a file ordinal. Resolve it through the validated
        // mapping before keyed_projection removes partition constants.
        auto resolve = [&](int32_t ordinal) -> pq::field const* {
          auto const& fields = file.FieldMapping();
          for (size_t j = 0; j < fields.size(); ++j)
            if (fields[j].source == physical_read::source::FILE &&
                fields[j].source_index == ordinal)
              return std::get_if<pq::field>(&mappings[i].at(j).from);
          return nullptr;
        };
        s.files[i].pushdown_filter = physical_read::retain_file_filter(
          file.GetPushDownPredicate(), resolve, *filter_room, [&] { check_paimon_stop(stop); });
      }
      if (profile.keyed()) physical_read::keyed_projection(mappings[i], mor);
      s.files[i].mapping = std::move(mappings[i]);
    }
  }
  // Publish aliases only after the vector has its final storage.
  out.raw_splits.reserve(owner->raw.size());
  for (auto const& s : owner->raw)
    out.raw_splits.emplace_back(owner, &s);

  out.admission = profile.route();
}
}  // namespace
#endif
paimon_split_decision classify_paimon_read(paimon_read_metadata const& m,
                                           std::vector<int32_t> const& ids)
{
  table_profile profile;
  bind_fields(m, ids, profile);
  return profile.route();
}
std::shared_ptr<paimon_append_plan const> plan_paimon_append(paimon_read_metadata const& m,
                                                             std::vector<int32_t> const& ids,
                                                             paimon_planning_environment env,
                                                             token stop)
{
  check_paimon_stop(stop);
  // Keep the claim through destruction of unpublished layouts on all exits.
  std::shared_ptr<paimon_plan_owner> owner;
  auto out = std::make_shared<paimon_append_plan>();
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
  paimon_parquet::plan_mappings layouts;
  std::shared_ptr<paimon::Predicate> sdk_predicate;
#else
  constexpr bool sdk_predicate = false;
#endif
  table_profile profile;
  out->fields =
    bind_fields(m, ids, profile, m.snapshot_id ? env.limits.max_pool_bytes : UINT64_MAX);
  if (profile.keyed()) {
    require(ids.size() == profile.fields.size(), "Incomplete keyed Paimon projection");
    for (size_t i = 0; i < ids.size(); ++i)
      require(ids[i] == static_cast<int32_t>(i), "Keyed physical projection requires schema order");
  }
  auto& options    = profile.options;
  bool const mor   = profile.route() == paimon_split_decision::merge;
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
  owner = std::make_shared<paimon_plan_owner>();
  std::unique_ptr<paimon::TableScan> scan;
  owner->modules   = env.modules;
  auto pool        = std::make_shared<planning_pool>(env.limits.max_pool_bytes, std::move(claim));
  owner->pool      = pool;
  auto const limit = env.limits.max_pool_bytes;
  namespace pq     = paimon_parquet;
  plan_bytes retained, scratch;
  retained.add(sizeof(paimon_plan_owner) + sizeof(paimon_append_plan));
  retained.add(sizeof(planning_filesystem));
  retained.add(pq::string_copy_heap_bytes(m.path));
  auto charge_fields = [](plan_bytes& bytes, auto const& fields) {
    bytes.add(sizeof(paimon_plan_field), fields.capacity());
    for (auto const& f : fields) {
      bytes.add(pq::string_copy_heap_bytes(f.name));
      bytes.add(pq::string_copy_heap_bytes(f.type));
    }
  };
  charge_fields(retained, out->fields);
  charge_fields(scratch, profile.fields);
  scratch.add(sizeof(int32_t), profile.partitions.capacity());
  for (auto const* keys : {&profile.primary_keys, &profile.partition_keys}) {
    scratch.add(sizeof(std::string), keys->capacity());
    for (auto const& key : *keys)
      scratch.add(pq::string_copy_heap_bytes(key));
  }
  pool->limit_sdk(limit, retained.bytes, scratch.bytes);
  auto fs              = std::make_shared<planning_filesystem>(m, env, pool, stop, profile.dv);
  options["branch"]    = "main";
  options["scan.mode"] = "from-snapshot-full";
  options["scan.snapshot-id"] = std::to_string(*m.snapshot_id);
  options[paimon::Options::SCAN_MANIFEST_ENTRY_CACHE_MAX_SNAPSHOTS] = "0";
  check_paimon_stop(stop);
  try {
    paimon::ScanContextBuilder builder(m.path);
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
    if (m.filter) {
      // Bound the entire optional input tree before expanding it into SDK objects.
      // File hints are charged separately at retention. The SQL residual is complete.
      plan_bytes hint;
      hint.add(sizeof(pq::filter_node));
      hint.filter(*m.filter, profile.fields);
      if (hint.bytes <= limit - retained.bytes - scratch.bytes)
        sdk_predicate = build_sdk_predicate(*m.filter, profile.fields, *fs);
    }
    if (sdk_predicate) {
      // SetPartitionFilter replaces the SDK's predicate-derived partition filter.
      // The optional predicate can omit any equality (or mention it under
      // OR), so keep every explicit conjunct on the scan. Only the original
      // predicate belongs on the physical reader.
      auto scan_predicate = sdk_predicate;
      if (!m.partition_equals.empty()) {
        std::vector<std::shared_ptr<paimon::Predicate>> terms{sdk_predicate};
        for (auto [id, value] : m.partition_equals)
          terms.push_back(paimon::PredicateBuilder::Equal(
            id, profile.fields[id].name, paimon::FieldType::BIGINT, paimon::Literal(value)));
        scan_predicate = checked(paimon::PredicateBuilder::And(terms), *fs);
      }
      builder.SetPredicate(scan_predicate);
    }
#endif
    if (!sdk_predicate && !m.partition_equals.empty()) {
      std::map<std::string, std::string> filter;
      for (auto [id, value] : m.partition_equals)
        filter.emplace(profile.fields[id].name, std::to_string(value));
      builder.SetPartitionFilter({filter});
    }
    // Let the restricted filesystem verify the stored schema against the binding.
    auto context = checked(builder.SetOptions(options)
                             .WithFileSystem(fs)
                             .WithMemoryPool(pool)
                             .WithExecutor(std::make_shared<inline_executor>())
                             .Finish(),
                           *fs);
    scan         = checked(paimon::TableScan::Create(std::move(context)), *fs);
    check_paimon_stop(stop);
    owner->plan = checked(scan->CreatePlan(), *fs);
  } catch (planning_filesystem::capability_declined const&) {
    out->admission = paimon_split_decision::missing_split_eligibility;
    return out;
  } catch (paimon_pool_exhausted const&) {
    throw paimon_planning_error(paimon_refusal::limit, "Paimon max_pool_bytes exceeded");
  }
  check_paimon_stop(stop);
  if (!owner->plan || owner->plan->SnapshotId() != m.snapshot_id)
    throw std::runtime_error("SDK did not retain bound Paimon snapshot");
  fs->verify();
  // Probe independently of SDK directory listings. A newer schema cannot
  // turn an expired snapshot or a failed CreatePlan into a capability decline.
  auto evolved =
    checked(env.filesystem->Exists((path(m.path) / "schema" / "schema-1").string()), *fs);
  check_paimon_stop(stop);
  if (evolved) {
    out->admission = paimon_split_decision::missing_split_eligibility;
    return out;
  }
  bool declined      = false;
  auto const& splits = owner->plan->Splits();
  retained.add(sizeof(splits.front()), splits.capacity());
  retained.add(sizeof(paimon_plan_split) + sizeof(pq::append_split), splits.size());
  pool->limit_sdk(limit, retained.bytes, scratch.bytes);
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
  if (fs->tracks_rows()) {
    out->admission = paimon_split_decision::missing_split_eligibility;
    return out;
  }
  try {
#ifdef SIRIUS_PAIMON_MOR
    physical_read::capabilities caps(mor, profile.fields.front().name);
#else
    physical_read::capabilities caps(false, profile.fields.front().name);
#endif
    auto executor = std::make_shared<inline_executor>();
    retained.add(sizeof(paimon::SplitReadDescriptor) + sizeof(out->raw_splits.front()),
                 splits.size());
    scratch.add(sizeof(pq::plan_mappings::value_type), splits.size());
    pool->limit_sdk(limit, retained.bytes, scratch.bytes);
    owner->descriptors.reserve(splits.size());
    owner->has_index = fs->has_index();
    fs->seal();
    if (!splits.empty()) {
      check_paimon_stop(stop);
      auto build_scratch = [&] {
        auto peak = scratch;
        if (mor) peak.add(sizeof(int32_t), ids.size() + 2);
        return peak.bytes;
      };
      std::vector<int32_t> extended;
      if (mor) {
        pool->limit_sdk(limit, retained.bytes, build_scratch());
        extended.reserve(ids.size() + 2);
        extended.insert(extended.end(), ids.begin(), ids.end());
        // RAW splits in a deduplicate table need the same reducer inputs.
        options[paimon::Options::KEY_VALUE_SEQUENCE_NUMBER_ENABLED] = "true";
        extended.push_back(paimon::SpecialFieldIds::SEQUENCE_NUMBER);
        extended.push_back(paimon::SpecialFieldIds::VALUE_KIND);
      }
      auto const& read_ids = mor ? extended : ids;
      paimon::ReadContextBuilder read_builder(m.path);
      read_builder.SetOptions(options)
        .SetTableSchema(m.schema_json)
        .SetReadFieldIds(read_ids)
        .WithFileSystem(fs)
        .WithMemoryPool(pool)
        .WithExecutor(executor)
        .EnablePrefetch(false);
      if (sdk_predicate) read_builder.SetPredicate(sdk_predicate);
      auto read = checked(read_builder.Finish(), *fs);
      if (!read || read->GetReadFieldIds() != read_ids)
        throw std::runtime_error("Paimon read context changed the projection");
      auto builder = checked(paimon::SplitReadDescriptorBuilder::Create(std::move(read)), *fs);
      if (!builder) throw std::runtime_error("Missing Paimon descriptor builder");
      for (auto const& split : splits) {
        check_paimon_stop(stop);
        owner->descriptors.push_back(checked(builder->Build(split, caps), *fs));
        auto const& descriptor = owner->descriptors.back();
        if (descriptor.GetReadType() == physical_read::reader::TABLE_READ) continue;
        account_descriptor(descriptor, profile, out->fields, retained, scratch, stop);
        pool->limit_sdk(limit, retained.bytes, build_scratch());
      }
    }
    check_paimon_stop(stop);
    if (!splits.empty()) {
      // Conversion keeps the logical projection and one file schema live
      // together. Supported files use unchanged names and inline formats.
      plan_bytes columns;
      columns.add(sizeof(physical_read::column), ids.size() + (mor ? 2 : 0));
      for (auto const& f : out->fields)
        columns.add(pq::string_copy_heap_bytes(f.name));
      if (mor) columns.add(pq::string_copy_heap_bytes("_SEQUENCE_NUMBER"));
      auto peak = scratch;
      peak.add(columns.bytes, 2);
      pool->limit_sdk(limit, retained.bytes, peak.bytes);
    }
    auto admitted = physical_read::admit(
      owner->descriptors,
      splits.size(),
      out->fields,
      profile.partitions,
      caps,
      mor,
      profile.dv && owner->has_index,
      [&] { check_paimon_stop(stop); },
      bool(sdk_predicate));
    // A capability decline (including a zero-row file) must not hide
    // invalid file facts in this or another split.
    declined = !admitted;
    if (admitted) layouts = std::move(*admitted);
  } catch (paimon_pool_exhausted const&) {
    throw paimon_planning_error(paimon_refusal::limit, "Paimon max_pool_bytes exceeded");
  }
  // First Row and DV scans can hide level-zero files. A zero-split result
  // is safe here only when partition pruning eliminated every manifest
  // before any entry-level filter. Both lists were admitted and cache is off.
  if (profile.keyed() && owner->plan->Splits().empty()) {
    auto pruned = [&] {
      if (m.partition_equals.empty() && !sdk_predicate) return false;
      if (mor) return true;  // Ordinary deduplication scans retain every level.
      if (m.partition_equals.empty() || fs->read_data_manifest()) return false;
      auto metrics = scan->GetMetrics();
      if (!metrics) return false;
      auto matches = [&](char const* name, uint64_t expected) {
        auto counter = metrics->GetCounter(name);
        return counter.ok() && counter.value() == expected;
      };
      using scan = paimon::ScanMetrics;
      return matches(scan::LAST_SCANNED_SNAPSHOT_ID, *m.snapshot_id) &&
             matches(scan::LAST_SNAPSHOT_CACHE_ENABLED, 0) &&
             matches(scan::LAST_SCANNED_MANIFESTS, 0);
    };
    if (!pruned()) {
      check_paimon_stop(stop);
      out->admission = paimon_append_plan::decision::missing_split_eligibility;
      return out;
    }
  }
#endif
  out->owner        = owner;
  size_t file_count = 0;
  owner->raw.reserve(splits.size());
  out->splits.reserve(splits.size());
  for (size_t index = 0; index < splits.size(); ++index) {
    check_paimon_stop(stop);
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
    auto const& descriptor = owner->descriptors.at(index);
    // TABLE_READ declares no physical files. Continue checking its siblings.
    if (declined && descriptor.GetReadType() == physical_read::reader::TABLE_READ) continue;
#endif
    auto const& split = splits[index];
    // Defend the bound profile even if a future SDK returns a different split shape.
    auto data = dynamic_cast<paimon::DataSplit const*>(split.get());
    require(data && data->Bucket() >= 0 && data->Bucket() < std::max(1, profile.buckets),
            "Unsupported Paimon split");
    auto dir = path(m.path);
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
    if (!profile.partitions.empty()) {
      auto const& parts = descriptor.Partition();
      for (size_t i = 0; i < parts.size(); ++i) {
        auto const& part  = parts[i];
        auto const& field = profile.fields[profile.partitions[i]];
        require(part.field_id == field.id && part.value.GetType() == paimon::FieldType::BIGINT &&
                  (!part.value.IsNull() || field.nullable),
                "Invalid Paimon partition constant");
        auto filter = m.partition_equals.find(field.id);
        if (filter != m.partition_equals.end() &&
            (part.value.IsNull() || part.value.GetValue<int64_t>() != filter->second))
          throw std::runtime_error("Paimon returned a split outside the partition filter");
        dir /= field.name + "=" +
               (part.value.IsNull() ? "__DEFAULT_PARTITION__"
                                    : std::to_string(part.value.GetValue<int64_t>()));
      }
    }
#endif
    dir /= "bucket-" + std::to_string(data->Bucket());
    auto& raw       = owner->raw.emplace_back();
    raw.snapshot_id = *out->snapshot_id;
    raw.schema_id   = out->schema_id;
    raw.split_index = index;
    auto append     = [&](auto const& meta) {
      check_paimon_stop(stop);
      // Keyed tables resolve deletes through the SDK's visibility or merge plan.
      if (!profile.keyed())
        require(meta.delete_row_count.value_or(0) == 0, "Unsupported Paimon deletes");
      auto const& name = meta.file_path;
      path file(name);
      require(file.is_absolute() && file.extension() == ".parquet" &&
                name.find('\0') == name.npos && file.lexically_normal().native() == name &&
                meta.file_size > 12 && meta.row_count >= 0 && meta.schema_id == m.schema_id,
              "Unsupported Paimon data file");
      if (meta.row_count == 0) declined = true;
      if (file.parent_path() != dir) {
        // A different bucket inside the bound table is inconsistent metadata.
        if (!file.lexically_relative(m.path).string().starts_with("../"))
          throw std::runtime_error("Paimon file outside its expected bucket");
        declined = true;
      }
      raw.files.push_back({name, meta.file_size, meta.row_count, meta.schema_id});
    };
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
    raw.files.reserve(descriptor.Files().size());
    for (auto const& file : descriptor.Files())
      append(file.FileMeta());
#else
    {
      auto const files = data->GetFileList();
      retained.add(sizeof(pq::file), files.size());
      for (auto const& f : files)
        retained.add(pq::string_copy_heap_bytes(f.file_path));
      pool->limit_sdk(limit, retained.bytes, scratch.bytes);
      raw.files.reserve(files.size());
      for (auto const& f : files)
        append(f);
    }
#endif
    require(!raw.files.empty(), "Empty Paimon data split");
    file_count += raw.files.size();
    out->splits.push_back(
      {data->Bucket(), raw.files, paimon_split_decision::missing_split_eligibility, index});
  }
  // Check uniqueness without duplicating path strings. File storage is now
  // stable. Reuse one temporary vector for both file and MOR bucket checks.
  {
    auto peak = scratch;
    peak.add(sizeof(std::string_view), file_count);
    pool->limit_sdk(limit, retained.bytes, peak.bytes);
    std::vector<std::string_view> names;
    names.reserve(file_count);
    auto unique = [&] {
      check_paimon_stop(stop);
      std::sort(names.begin(), names.end());
      return std::adjacent_find(names.begin(), names.end()) == names.end();
    };
    for (auto const& raw : owner->raw)
      for (auto const& f : raw.files)
        names.push_back(f.path);
    require(unique(), "Unsupported Paimon data file");
    if (mor) {
      names.clear();
      for (auto const& raw : owner->raw) {
        std::string_view file = raw.files.front().path;
        names.push_back(file.substr(0, file.rfind('/')));
      }
      // All competing versions of a bucket must be reduced together.
      if (!unique()) declined = true;
    }
  }
  pool->limit_sdk(limit, retained.bytes, scratch.bytes);
  if (declined) {
    check_paimon_stop(stop);
    std::vector<paimon_plan_split>().swap(out->splits);
    out->owner.reset();
    out->admission = paimon_split_decision::missing_split_eligibility;
    return out;
  }
  // Settle mandatory SDK work first. Each scan already owns a disjoint
  // portion of the statement HOST grant. Keep temporary mapping vectors
  // charged until bind_raw moves the file mappings into their final owners.
  owner->storage = env.filesystem;
  scan.reset();
  check_paimon_stop(stop);
  // The SDK hides the size of deferred deletion vectors. Leave all indexed
  // pool headroom for visibility, retaining SDK scan and read predicates.
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
  if (!out->splits.empty()) {
    scratch.add(sizeof(uint8_t), profile.fields.size());  // bind_raw selection
    pool->limit_sdk(limit, retained.bytes, scratch.bytes);
  }
#endif
  bool const hints  = sdk_predicate && !mor;
  bool const shrunk = !owner->has_index && (env.shrink_pool || hints);
  auto const used   = shrunk ? pool->shrink_to_current() : pool->CurrentUsage();
  auto const unused = limit - retained.bytes - used;
  auto filter_room  = owner->has_index ? uint64_t{0} : unused - scratch.bytes;
  if (!out->splits.empty()) {
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
    if (out->descriptor(0)) {
      bind_raw(*out, owner, profile, std::move(layouts), hints ? &filter_room : nullptr, stop);
      for (auto& split : out->splits)
        split.admission = out->admission;
    }
#else
    out->admission = paimon_split_decision::missing_split_eligibility;
#endif
  }
  out->partition_pruned_empty =
    (!m.partition_equals.empty() || sdk_predicate) && out->splits.empty();
  check_paimon_stop(stop);
  profile = {};
  if (!owner->has_index) filter_room += scratch.bytes;
  if (owner->has_index) pool->limit_sdk(limit, retained.bytes);
  if (!owner->has_index && env.shrink_pool) {
    env.shrink_pool(limit - filter_room);
    check_paimon_stop(stop);
  } else {
    owner->dv_capacity = owner->has_index ? unused : (shrunk ? 0 : filter_room);
  }
  return out;
}
}  // namespace sirius::op::scan
