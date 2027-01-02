// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "planner/paimon_metadata_provider.hpp"

#include <duckdb/function/table_function.hpp>

#if defined(__linux__) && defined(__x86_64__) && defined(__GLIBC__)
#include <dlfcn.h>
#include <duckdb/common/exception.hpp>
#include <duckdb/function/function_set.hpp>
#include <duckdb/main/database.hpp>
#include <duckdb/main/extension_helper.hpp>
#include <duckdb/main/extension_manager.hpp>
#include <duckdb/main/settings.hpp>
#include <fcntl.h>
#include <link.h>
#include <openssl/evp.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <utf8proc_wrapper.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <new>
#include <span>
#include <sstream>
#include <string_view>
#include <tuple>
#include <typeinfo>

namespace sirius::planner {
namespace {
namespace detail {

// Keep a common list for callback identity by actual function address and by a
// qualified module-relative offset. Presentation/profiling hooks are excluded.
template <class Candidate, class Compare>
bool match_scan_callbacks(Candidate const& candidate, Compare compare)
{
#define SIRIUS_SAME_SCAN_CALLBACK(name) compare(#name, candidate.name)
  return SIRIUS_SAME_SCAN_CALLBACK(function) && SIRIUS_SAME_SCAN_CALLBACK(bind) &&
         SIRIUS_SAME_SCAN_CALLBACK(bind_replace) && SIRIUS_SAME_SCAN_CALLBACK(bind_operator) &&
         SIRIUS_SAME_SCAN_CALLBACK(init_global) && SIRIUS_SAME_SCAN_CALLBACK(init_local) &&
         SIRIUS_SAME_SCAN_CALLBACK(in_out_function) &&
         SIRIUS_SAME_SCAN_CALLBACK(in_out_function_final) &&
         SIRIUS_SAME_SCAN_CALLBACK(statistics) && SIRIUS_SAME_SCAN_CALLBACK(statistics_extended) &&
         SIRIUS_SAME_SCAN_CALLBACK(dependency) && SIRIUS_SAME_SCAN_CALLBACK(cardinality) &&
         SIRIUS_SAME_SCAN_CALLBACK(pushdown_complex_filter) &&
         SIRIUS_SAME_SCAN_CALLBACK(pushdown_expression) &&
         SIRIUS_SAME_SCAN_CALLBACK(get_partition_data) &&
         SIRIUS_SAME_SCAN_CALLBACK(get_bind_info) && SIRIUS_SAME_SCAN_CALLBACK(get_table_entry) &&
         SIRIUS_SAME_SCAN_CALLBACK(projection_expression_pushdown) &&
         SIRIUS_SAME_SCAN_CALLBACK(get_multi_file_reader) &&
         SIRIUS_SAME_SCAN_CALLBACK(supports_pushdown_type) &&
         SIRIUS_SAME_SCAN_CALLBACK(supports_pushdown_extract) &&
         SIRIUS_SAME_SCAN_CALLBACK(get_partition_info) &&
         SIRIUS_SAME_SCAN_CALLBACK(get_partition_stats) &&
         SIRIUS_SAME_SCAN_CALLBACK(get_virtual_columns) &&
         SIRIUS_SAME_SCAN_CALLBACK(get_row_id_columns) &&
         SIRIUS_SAME_SCAN_CALLBACK(set_scan_order) && SIRIUS_SAME_SCAN_CALLBACK(serialize) &&
         SIRIUS_SAME_SCAN_CALLBACK(deserialize) && SIRIUS_SAME_SCAN_CALLBACK(is_repeatable) &&
         SIRIUS_SAME_SCAN_CALLBACK(set_partitions_to_scan);
#undef SIRIUS_SAME_SCAN_CALLBACK
}

template <class Reference, class Candidate>
bool same_scan_contract(Reference const& reference, Candidate const& candidate)
{
  return std::tie(reference.projection_pushdown,
                  reference.filter_pushdown,
                  reference.filter_prune,
                  reference.sampling_pushdown,
                  reference.late_materialization,
                  reference.order_preservation_type,
                  reference.global_initialization,
                  reference.GetSignature(),
                  reference.parallelism) == std::tie(candidate.projection_pushdown,
                                                     candidate.filter_pushdown,
                                                     candidate.filter_prune,
                                                     candidate.sampling_pushdown,
                                                     candidate.late_materialization,
                                                     candidate.order_preservation_type,
                                                     candidate.global_initialization,
                                                     candidate.GetSignature(),
                                                     candidate.parallelism);
}

template <class Candidate>
bool same_paimon_return_contract(duckdb::TableFunction const& reference, Candidate const& candidate)
{
  auto const& reference_base = static_cast<duckdb::BaseTableFunction const&>(reference);
  auto const& candidate_base = static_cast<duckdb::BaseTableFunction const&>(candidate);
  return std::tie(reference.verify_serialization,
                  reference_base.return_type,
                  reference.call_return_type) == std::tie(candidate.verify_serialization,
                                                          candidate_base.return_type,
                                                          candidate.call_return_type);
}

}  // namespace detail
using namespace duckdb;
[[noreturn]] void malformed()
{
  throw InvalidInputException("Invalid or unsupported Paimon bound metadata profile");
}
Value const& required(BindInfo const& info,
                      char const* key,
                      LogicalType const& type,
                      bool nullable = false)
{
  auto it = info.options.find(key);
  if (it == info.options.end() || it->second.type() != type || (!nullable && it->second.IsNull()))
    malformed();
  return it->second;
}
struct text_profile {
  size_t remaining = 1024 * 1024;
  std::string copy(Value const& value, bool allow_empty = false)
  {
    if (value.IsNull() || value.type() != LogicalType::VARCHAR) malformed();
    auto const& text = StringValue::Get(value);
    if ((!allow_empty && text.empty()) || text.size() > remaining ||
        text.find('\0') != std::string::npos || !Utf8Proc::IsValid(text.data(), text.size()))
      malformed();
    remaining -= text.size();
    return text;
  }
};
std::optional<paimon_binding> capture_paimon_metadata(duckdb::BindInfo const& info)
{
  using namespace duckdb;
  if (info.type != ScanType::EXTERNAL || !info.options.contains("paimon.version"))
    return std::nullopt;
  auto const& version = required(info, "paimon.version", LogicalType::INTEGER);
  if (version.GetValue<int32_t>() != 1) return std::nullopt;
  text_profile text;
  paimon_binding result;
  result.path        = text.copy(required(info, "paimon.path", LogicalType::VARCHAR));
  result.branch      = text.copy(required(info, "paimon.branch", LogicalType::VARCHAR));
  result.schema_json = text.copy(required(info, "paimon.schema_json", LogicalType::VARCHAR));
  result.schema_id   = required(info, "paimon.schema_id", LogicalType::BIGINT).GetValue<int64_t>();
  if (result.schema_id < 0) malformed();
  auto const& snapshot = required(info, "paimon.snapshot_id", LogicalType::BIGINT, true);
  if (!snapshot.IsNull()) {
    result.snapshot_id = snapshot.GetValue<int64_t>();
    if (*result.snapshot_id <= 0) malformed();
  }
  auto option_type =
    LogicalType::STRUCT({{"key", LogicalType::VARCHAR}, {"value", LogicalType::VARCHAR}});
  auto const& options =
    ListValue::GetChildren(required(info, "paimon.options", LogicalType::LIST(option_type)));
  if (options.size() > 64) malformed();
  for (auto const& option : options) {
    if (option.IsNull()) malformed();
    auto const& fields = StructValue::GetChildren(option);
    if (fields.size() != 2) malformed();
    auto key   = text.copy(fields[0]);
    auto value = text.copy(fields[1], true);
    if (!result.options.emplace(std::move(key), std::move(value)).second) malformed();
  }
  return result;
}

bool belongs_to(void const* address, link_map const* module)
{
  Dl_info info{};
  void* owner{};
  return address && ::dladdr1(address, &info, &owner, RTLD_DL_LINKMAP) && owner == module;
}
bool mapped_file_matches(void const* address, struct stat const& file)
{
  // dlopen(NOLOAD) may return an old mapping after its pathname was replaced.
  // Compare the actual executable mapping's device/inode with the opened file,
  // never its display pathname. Unavailable proc evidence declines this profile.
  std::ifstream maps("/proc/self/maps");
  std::string line;
  auto target = reinterpret_cast<uintptr_t>(address);
  auto number = [](std::string_view input, uint64_t& value) {
    auto parsed = std::from_chars(input.data(), input.data() + input.size(), value, 16);
    return parsed.ec == std::errc{} && parsed.ptr == input.data() + input.size();
  };
  while (std::getline(maps, line)) {
    std::istringstream fields(line);
    std::string range, permissions, offset, device;
    uint64_t inode;
    if (!(fields >> range >> permissions >> offset >> device >> inode)) return false;
    auto dash = range.find('-');
    if (dash == std::string::npos) return false;
    uint64_t begin, end;
    if (!number(std::string_view(range).substr(0, dash), begin) ||
        !number(std::string_view(range).substr(dash + 1), end))
      return false;
    if (target < begin || target >= end) continue;
    auto colon = device.find(':');
    if (colon == std::string::npos) return false;
    uint64_t major_id, minor_id;
    return number(std::string_view(device).substr(0, colon), major_id) &&
           number(std::string_view(device).substr(colon + 1), minor_id) &&
           permissions.size() >= 3 && permissions[2] == 'x' && inode != 0 &&
           inode == static_cast<uint64_t>(file.st_ino) &&
           major_id == static_cast<uint64_t>(::major(file.st_dev)) &&
           minor_id == static_cast<uint64_t>(::minor(file.st_dev));
  }
  return false;
}
struct image_identity {
  off_t size;
  std::array<unsigned char, 32> sha256;
};

// Official v0.1.4-cyanoptera (587ede24), Linux amd64, CPP ABI v2.0.1.
constexpr image_identity community_image{
  121167998,
  {0x79, 0xe7, 0x0c, 0x45, 0xfd, 0x42, 0x2c, 0x9c, 0xe8, 0x59, 0xc6, 0xe3, 0x07, 0x97, 0xdd, 0xe7,
   0x39, 0xc0, 0xc0, 0x8f, 0x2a, 0x19, 0xfe, 0x77, 0x95, 0x0b, 0x46, 0xcf, 0x50, 0x9e, 0x8e, 0xed}};

std::atomic<uint64_t> digest_verification_count{0};

ssize_t read_at(int descriptor, void* buffer, size_t bytes, off_t offset)
{
  ssize_t count;
  do {
    count = ::pread(descriptor, buffer, bytes, offset);
  } while (count < 0 && errno == EINTR);
  return count;
}

bool digest_matches(int descriptor, off_t size, image_identity const& identity)
{
  if (size != identity.size) return false;
  digest_verification_count.fetch_add(1, std::memory_order_relaxed);
  std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> digest(EVP_MD_CTX_new(), EVP_MD_CTX_free);
  if (!digest || EVP_DigestInit_ex(digest.get(), EVP_sha256(), nullptr) != 1) return false;
  std::array<unsigned char, 64 * 1024> buffer;
  for (off_t offset = 0; offset < size;) {
    auto count =
      read_at(descriptor, buffer.data(), std::min<off_t>(buffer.size(), size - offset), offset);
    if (count <= 0 || EVP_DigestUpdate(digest.get(), buffer.data(), count) != 1) return false;
    offset += count;
  }
  std::array<unsigned char, EVP_MAX_MD_SIZE> observed{};
  unsigned length = 0;
  return EVP_DigestFinal_ex(digest.get(), observed.data(), &length) == 1 &&
         length == identity.sha256.size() &&
         std::equal(identity.sha256.begin(), identity.sha256.end(), observed.begin());
}

bool verify_artifact_file(int descriptor,
                          struct stat const& before,
                          void const* initialize,
                          image_identity const& image)
{
  struct stat after{};
  constexpr auto size = duckdb::ParsedExtensionMetaData::FOOTER_SIZE;
  struct verified_digest {
    void const* initialize = nullptr;
    off_t image_size       = 0;
    std::array<unsigned char, 32> sha256{};
    dev_t dev  = 0;
    ino_t ino  = 0;
    off_t size = 0;
    timespec mtim{};
    timespec ctim{};
  };
  auto const same_stat = [](struct stat const& s, verified_digest const& v) {
    return s.st_dev == v.dev && s.st_ino == v.ino && s.st_size == v.size &&
           s.st_mtim.tv_sec == v.mtim.tv_sec && s.st_mtim.tv_nsec == v.mtim.tv_nsec &&
           s.st_ctim.tv_sec == v.ctim.tv_sec && s.st_ctim.tv_nsec == v.ctim.tv_nsec;
  };
  // Settings, provenance, live /proc/self/maps (dev, ino) and ELF callback
  // offsets are still checked on every call; only the 121 MB SHA-256 read is
  // reused while the expected image identity and mapped DSO file metadata match.
  static std::mutex cache_mutex;
  static verified_digest cached;
  {
    std::lock_guard lock(cache_mutex);
    if (cached.initialize == initialize && cached.image_size == image.size &&
        cached.sha256 == image.sha256 && same_stat(before, cached))
      return true;
  }
  std::array<char, size> footer{};
  if (read_at(descriptor, footer.data(), footer.size(), before.st_size - size) !=
      static_cast<ssize_t>(footer.size()))
    return false;
  auto metadata = duckdb::ExtensionHelper::ParseExtensionMetaData(footer.data());
  if (!metadata.AppearsValid() || metadata.abi_type != duckdb::ExtensionABIType::CPP ||
      !metadata.GetInvalidMetadataError().empty() ||
      !digest_matches(descriptor, before.st_size, image))
    return false;
  if (::fstat(descriptor, &after) != 0 || before.st_dev != after.st_dev ||
      before.st_ino != after.st_ino || before.st_size != after.st_size ||
      before.st_mtim.tv_sec != after.st_mtim.tv_sec ||
      before.st_mtim.tv_nsec != after.st_mtim.tv_nsec ||
      before.st_ctim.tv_sec != after.st_ctim.tv_sec ||
      before.st_ctim.tv_nsec != after.st_ctim.tv_nsec)
    return false;
  {
    std::lock_guard lock(cache_mutex);
    cached = {initialize,
              image.size,
              image.sha256,
              after.st_dev,
              after.st_ino,
              after.st_size,
              after.st_mtim,
              after.st_ctim};
  }
  return true;
}

bool compatible_artifact(std::string const& path,
                         void const* initialize,
                         image_identity const& image,
                         bool require_mapped = true)
{
  struct owned_descriptor {
    int value;
    explicit owned_descriptor(int descriptor) : value(descriptor) {}
    ~owned_descriptor()
    {
      if (value >= 0) ::close(value);
    }
    owned_descriptor(owned_descriptor const&)            = delete;
    owned_descriptor& operator=(owned_descriptor const&) = delete;
  } file(::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC));
  if (file.value < 0) return false;
  auto descriptor = file.value;
  struct stat before{};
  constexpr auto size = duckdb::ParsedExtensionMetaData::FOOTER_SIZE;
  if (::fstat(descriptor, &before) != 0 || !S_ISREG(before.st_mode) ||
      before.st_size < static_cast<off_t>(size) ||
      (require_mapped && !mapped_file_matches(initialize, before)))
    return false;
  return verify_artifact_file(descriptor, before, initialize, image);
}

duckdb::TableFunction fixed_definition(std::initializer_list<char const*> names)
{
  using namespace duckdb;
  FunctionSignature signature;
  for (auto const* name : names)
    signature.AddParameter(
      Identifier(name), LogicalType::VARCHAR, {}, FunctionParameterKind::POSITIONAL_ONLY);
  signature.WithTypedKwargs(Identifier("options"), [](TypedKwargs& options) {
    options.Add(Identifier("manifest_format"), LogicalType::VARCHAR)
      .Add(Identifier("file_format"), LogicalType::VARCHAR)
      .Add(Identifier("snapshot_from_id"), LogicalType::BIGINT)
      .Add(Identifier("snapshot_from_timestamp"), LogicalType::TIMESTAMP)
      .Add(Identifier("debug_expected_splits"), LogicalType::BIGINT);
  });
  signature.SetReturnType(LogicalType::INVALID);
  TableFunction result(Identifier("paimon_scan"), std::move(signature), nullptr);
  result.verify_serialization  = true;
  result.projection_pushdown   = true;
  result.return_type           = TableFunctionReturnType::TABLE_RETURNING_FUNCTION;
  result.global_initialization = TableFunctionInitialization::INITIALIZE_ON_EXECUTE;
  result.parallelism           = TableFunctionParallelism::SELF_MANAGED_PARALLELISM;
  return result;
}

// Independently measured from the signed Community artifact above.
constexpr std::array community_callbacks{
  std::pair<std::string_view, uintptr_t>{"function", 5595200},
  std::pair<std::string_view, uintptr_t>{"bind", 5570608},
  std::pair<std::string_view, uintptr_t>{"init_global", 5601136},
  std::pair<std::string_view, uintptr_t>{"init_local", 5599776},
  std::pair<std::string_view, uintptr_t>{"pushdown_complex_filter", 5608288},
  std::pair<std::string_view, uintptr_t>{"get_bind_info", 5604752},
  std::pair<std::string_view, uintptr_t>{"get_partition_stats", 5564480},
};

using callback_offsets = std::span<std::pair<std::string_view, uintptr_t> const>;
bool executable_offsets(link_map const* module, callback_offsets offsets)
{
  struct lookup {
    link_map const* module;
    callback_offsets offsets;
    bool matched = false;
  } info{module, offsets};
  ::dl_iterate_phdr(
    [](dl_phdr_info* image, size_t, void* data) {
      auto& parsed = *static_cast<lookup*>(data);
      if (image->dlpi_addr != parsed.module->l_addr) return 0;
      parsed.matched =
        std::all_of(parsed.offsets.begin(), parsed.offsets.end(), [&](auto const& callback) {
          return std::any_of(
            image->dlpi_phdr, image->dlpi_phdr + image->dlpi_phnum, [&](auto const& segment) {
              return segment.p_type == PT_LOAD && (segment.p_flags & PF_X) &&
                     callback.second >= segment.p_vaddr &&
                     callback.second - segment.p_vaddr < segment.p_filesz;
            });
        });
      return 1;
    },
    &info);
  return info.matched;
}
// Do not propagate producer errors, paths, options or credentials. Preserve
// interruption and memory-failure categories rather than converting to empty.
template <typename Operation>
auto sanitized(Operation&& operation)
{
  try {
    return operation();
  } catch (std::bad_alloc const&) {
    // A producer-defined subclass may put credentials in what(). Keep the
    // allocation-failure category without retaining its dynamic diagnostics.
    throw std::bad_alloc();
  } catch (duckdb::OutOfMemoryException const&) {
    throw duckdb::OutOfMemoryException("Paimon metadata allocation failed");
  } catch (duckdb::InterruptException const&) {
    throw duckdb::InterruptException();
  } catch (...) {
    throw duckdb::InvalidInputException("Paimon metadata provider failed");
  }
}
}  // namespace

struct paimon_metadata_provider::state {
  // References and their destructors must run before dlclose. There is no
  // reference to the original database, so the connection-owned provider cannot form a cycle.
  struct close_module {
    void operator()(void* handle) const noexcept { ::dlclose(handle); }
  };
  std::unique_ptr<void, close_module> module;
  link_map const* origin = nullptr;
  std::vector<duckdb::TableFunction> functions;
  template <typename Function>
  bool matches_definition(duckdb::TableFunction const& reference, Function const& candidate) const
  {
    constexpr callback_offsets offsets(community_callbacks);
    if (candidate.to_sql || candidate.GetName() != reference.GetName() ||
        !detail::same_paimon_return_contract(reference, candidate) ||
        !detail::same_scan_contract(reference, candidate))
      return false;
    auto const& parameters = candidate.GetSignature().GetParameters();
    if (std::any_of(parameters.begin(), parameters.end(), [](auto const& parameter) {
          return parameter.HasDefaultValue() || !parameter.IsNamed();
        }))
      return false;
    return detail::match_scan_callbacks(candidate, [&](std::string_view name, auto callback) {
      auto known = std::find_if(offsets.begin(), offsets.end(), [&](auto const& expected) {
        return expected.first == name;
      });
      if (known == offsets.end()) return callback == nullptr;
      auto const* address = reinterpret_cast<void const*>(callback);
      auto actual         = reinterpret_cast<uintptr_t>(address);
      return actual >= origin->l_addr && actual - origin->l_addr == known->second &&
             belongs_to(address, origin);
    });
  }

  bool owns_binding(duckdb::FunctionData const* bind) const
  {
    if (!bind) return false;
    // This is an ABI/profile check of a LIVE plan-owned polymorphic object,
    // never access to its private layout or acceptance of arbitrary pointers.
    auto const& type = typeid(*bind);
    return std::strcmp(type.name(), "N6duckdb18PaimonScanBindDataE") == 0 &&
           belongs_to(&type, origin);
  }
  template <typename Function>
  bool matches(Function const& candidate, duckdb::FunctionData const* bind) const
  {
    if (candidate.function_info || !owns_binding(bind)) return false;
    for (auto const& reference : functions)
      if (matches_definition(reference, candidate)) return true;
    return false;
  }
};

paimon_metadata_provider::paimon_metadata_provider(std::unique_ptr<state> value)
  : state_(std::move(value))
{
}
paimon_metadata_provider::~paimon_metadata_provider() = default;

std::unique_ptr<paimon_metadata_provider const> paimon_metadata_provider::from_loaded(
  duckdb::DatabaseInstance& database, char const*& refusal)
{
  using namespace duckdb;
  refusal = "metadata mismatch allowed";
  if (Settings::Get<AllowExtensionsMetadataMismatchSetting>(database)) return {};
  refusal = "unsigned extensions allowed";
  if (Settings::Get<AllowUnsignedExtensionsSetting>(database)) return {};
  refusal         = "provider not loaded";
  auto const info = ExtensionManager::Get(database).GetExtensionInfo("paimon");
  if (!info) return {};
  std::string path;
  {
    // FinishLoad sets is_loaded before the non-atomic installation metadata.
    // Do not wait for a concurrent loader or hold its lock while inspecting the DSO.
    // Serialize only our own readers of the installation snapshot. Otherwise
    // simultaneous first queries spuriously look like a concurrent LOAD.
    // The loader never takes this mutex. Never block on its lock here.
    static std::mutex readers;
    std::lock_guard snapshot(readers);
    std::unique_lock guard(info->lock, std::try_to_lock);
    if (!guard) {
      refusal = "provider loader busy";
      return {};
    }
    if (!info->is_loaded || !info->install_info) return {};
    refusal             = "not a Community installation";
    auto const& install = *info->install_info;
    if (install.mode != ExtensionInstallMode::REPOSITORY ||
        install.repository_type != ExtensionRepositoryType::COMMUNITY || info->file_path.empty())
      return {};
    path = info->file_path;
  }
  return sanitized([&]() -> std::unique_ptr<paimon_metadata_provider const> {
    refusal      = "provider module identity";
    auto value   = std::make_unique<state>();
    auto* handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_NOLOAD);
    if (!handle) return {};
    value->module.reset(handle);
    link_map* module = nullptr;
    if (::dlinfo(handle, RTLD_DI_LINKMAP, &module) != 0 || !module) return {};
    value->origin    = module;
    auto* initialize = ::dlsym(handle, "paimon_duckdb_cpp_init");
    // A dependency can satisfy dlsym(handle); it cannot authenticate this DSO.
    if (!belongs_to(initialize, module)) return {};
    refusal = "unsupported platform";
    if (DuckDB::Platform() != "linux_amd64") return {};
    refusal = "DuckDB source ID";
    if (std::string_view(DuckDB::SourceID()) != "8d78114e90") return {};
    refusal = "provider image or digest";
    if (!compatible_artifact(path, initialize, community_image)) return {};
    refusal = "provider callback offsets";
    if (!executable_offsets(module, community_callbacks)) return {};
    refusal = nullptr;
    value->functions.push_back(fixed_definition({"table_path"}));
    value->functions.push_back(fixed_definition({"warehouse", "database", "table"}));
    return std::unique_ptr<paimon_metadata_provider const>(
      new paimon_metadata_provider(std::move(value)));
  });
}

std::optional<paimon_binding> paimon_metadata_provider::capture(
  duckdb::BoundTableFunction const& function,
  duckdb::FunctionData const* bind,
  duckdb::ClientContext& context) const
{
  auto& db = duckdb::DatabaseInstance::GetDatabase(context);
  if (duckdb::Settings::Get<duckdb::AllowUnsignedExtensionsSetting>(db) ||
      duckdb::Settings::Get<duckdb::AllowExtensionsMetadataMismatchSetting>(db) ||
      !function.GetDefinition() || !state_->matches(function, bind))
    return {};
  return sanitized([&] {
    // DuckDB's generic introspection ABI takes a mutable pointer. The paired
    // producer only reads it; caller keeps this actual mutable plan bind alive
    // and excludes concurrent mutation/destruction during the callback.
    duckdb::TableFunctionGetBindInfoInput input(context, const_cast<duckdb::FunctionData*>(bind));
    auto info = function.get_bind_info(input);
    // Returned Values are destroyed here while the provider module is held.
    return capture_paimon_metadata(info);
  });
}
uint64_t paimon_metadata_provider::digest_verifications_for_testing() noexcept
{
  return digest_verification_count.load(std::memory_order_relaxed);
}

bool paimon_metadata_provider::verify_artifact_digest_for_testing(
  std::string const& path,
  void const* initialize,
  int64_t expected_size,
  std::array<unsigned char, 32> const& sha256)
{
  if (expected_size < 0) return false;
  return compatible_artifact(
    path, initialize, image_identity{static_cast<off_t>(expected_size), sha256}, false);
}

}  // namespace sirius::planner
#else
namespace sirius::planner {
struct paimon_metadata_provider::state {};
paimon_metadata_provider::~paimon_metadata_provider() = default;
uint64_t paimon_metadata_provider::digest_verifications_for_testing() noexcept { return 0; }
bool paimon_metadata_provider::verify_artifact_digest_for_testing(
  std::string const&, void const*, int64_t, std::array<unsigned char, 32> const&)
{
  return false;
}
std::unique_ptr<paimon_metadata_provider const> paimon_metadata_provider::from_loaded(
  duckdb::DatabaseInstance&, char const*& refusal)
{
  refusal = "unsupported platform";
  return {};
}
std::optional<paimon_binding> paimon_metadata_provider::capture(duckdb::BoundTableFunction const&,
                                                                duckdb::FunctionData const*,
                                                                duckdb::ClientContext&) const
{
  return {};
}
}  // namespace sirius::planner
#endif
