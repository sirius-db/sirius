// C++ adapters for the cxx bridge: named-field snapshot construction, the object-store factory
// overload, and borrowed std::string arguments forwarded to the drop and
// lookup members that take std::string_view. Everything else binds `include/sirius/ffi.hpp` as is.
#pragma once

#include "rust/cxx.h"
#include "sirius/detail/ffi_binding.hpp"
#include "sirius/ffi.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace sirius::ffi {

struct ObjectStoreConfigArgs;
struct RawLakeStatus;
struct LakeReasonRow;

std::shared_ptr<ObjectStoreConfig> make_object_store_config(const ObjectStoreConfigArgs& args);

std::unique_ptr<Context> make_context_from_config_with_object_store(
  const std::string& config_path, std::shared_ptr<ObjectStoreConfig> cfg);

// cxx cannot pass std::string_view; the caller owns these strings, the adapters only borrow them.
void drop_object_store_prefix(const Context& ctx, const std::string& uri_prefix);
std::shared_ptr<ObjectStoreConfig> object_store_config_for_uri(const Context& ctx,
                                                               const std::string& uri);

// --- Declared scans. cxx passes neither std::string_view nor std::span nor a C++ struct by
// reference that it did not define: these adapters borrow the caller's strings and slices and
// copy the status back, also when the call throws.

std::uint32_t lake_abi_version();
rust::Vec<LakeReasonRow> lake_compiled_reasons();
std::unique_ptr<std::string> lake_scan_name_raw(std::uint64_t scan_id, RawLakeStatus& status);

// The checked set. The public type is opaque, so the bridge owns it through this holder.
struct ObjectStoreSetHandle {
  std::shared_ptr<const ObjectStoreSet> set;
};
std::unique_ptr<ObjectStoreSetHandle> make_object_store_set_handle(
  rust::Slice<const ObjectStoreConfigArgs> configs);
/// As make_object_store_set_handle(); `refused` is set when the failure is a configuration the
/// factory refused, and cleared for any other failure.
std::unique_ptr<ObjectStoreSetHandle> make_object_store_set_handle_checked(
  rust::Slice<const ObjectStoreConfigArgs> configs, bool& refused);
bool object_store_set_handles_equal(const ObjectStoreSetHandle& a,
                                    const ObjectStoreSetHandle& b) noexcept;

void lake_check_file(std::size_t files,
                     rust::Str location,
                     std::uint64_t size,
                     bool has_version,
                     std::uint8_t version_kind,
                     rust::Str version,
                     bool ranged,
                     std::size_t ranges,
                     rust::Str delete_key,
                     std::uint8_t visibility,
                     std::size_t delete_refs,
                     RawLakeStatus& status);
void lake_check_file_range(std::uint64_t size,
                           std::uint64_t start,
                           std::uint64_t length,
                           bool has_previous,
                           std::uint64_t previous_start,
                           std::uint64_t previous_end,
                           RawLakeStatus& status);

void draft_begin(detail::LakeScanDraft& draft,
                 std::uint8_t profile,
                 std::uint32_t profile_version,
                 rust::Str selector,
                 rust::Str label,
                 RawLakeStatus& status);
void draft_add_column(detail::LakeScanDraft& draft,
                      rust::Str name,
                      std::uint8_t type,
                      bool nullable,
                      bool has_field_id,
                      std::int32_t field_id,
                      std::uint8_t missing,
                      RawLakeStatus& status);
std::uint32_t draft_add_delete_file(detail::LakeScanDraft& draft,
                                    std::uint8_t kind,
                                    rust::Str location,
                                    std::uint64_t size,
                                    bool has_version,
                                    std::uint8_t version_kind,
                                    rust::Str version,
                                    RawLakeStatus& status);
void draft_add_file(detail::LakeScanDraft& draft,
                    rust::Str location,
                    std::uint64_t size,
                    bool has_version,
                    std::uint8_t version_kind,
                    rust::Str version,
                    bool ranged,
                    rust::Slice<const std::uint64_t> range_starts,
                    rust::Slice<const std::uint64_t> range_lengths,
                    bool has_row_count,
                    std::uint64_t row_count,
                    rust::Str delete_key,
                    std::uint8_t visibility,
                    rust::Slice<const std::uint32_t> delete_refs,
                    RawLakeStatus& status);
void draft_end(detail::LakeScanDraft& draft, RawLakeStatus& status);
rust::Vec<std::uint32_t> draft_file_delete_refs(const detail::LakeScanDraft& draft,
                                                std::size_t file);

void fragment_scan_begin(Fragment& fragment,
                         std::uint64_t scan_id,
                         std::uint8_t profile,
                         std::uint32_t profile_version,
                         rust::Str selector,
                         rust::Str label,
                         RawLakeStatus& status);
void fragment_scan_add_column(Fragment& fragment,
                              std::uint64_t scan_id,
                              rust::Str name,
                              std::uint8_t type,
                              bool nullable,
                              bool has_field_id,
                              std::int32_t field_id,
                              std::uint8_t missing,
                              RawLakeStatus& status);
std::uint32_t fragment_scan_add_delete_file(Fragment& fragment,
                                            std::uint64_t scan_id,
                                            std::uint8_t kind,
                                            rust::Str location,
                                            std::uint64_t size,
                                            bool has_version,
                                            std::uint8_t version_kind,
                                            rust::Str version,
                                            RawLakeStatus& status);
void fragment_scan_add_file(Fragment& fragment,
                            std::uint64_t scan_id,
                            rust::Str location,
                            std::uint64_t size,
                            bool has_version,
                            std::uint8_t version_kind,
                            rust::Str version,
                            bool ranged,
                            rust::Slice<const std::uint64_t> range_starts,
                            rust::Slice<const std::uint64_t> range_lengths,
                            bool has_row_count,
                            std::uint64_t row_count,
                            rust::Str delete_key,
                            std::uint8_t visibility,
                            rust::Slice<const std::uint32_t> delete_refs,
                            RawLakeStatus& status);
void fragment_scan_end(Fragment& fragment, std::uint64_t scan_id, RawLakeStatus& status);
void fragment_bind_object_stores(Fragment& fragment,
                                 const ObjectStoreSetHandle& set,
                                 RawLakeStatus& status);
void fragment_build_typed(Fragment& fragment,
                          const std::string& substrait_plan,
                          RawLakeStatus& status);
void fragment_prepare(Fragment& fragment, RawLakeStatus& status);
void fragment_run_typed(Fragment& fragment, RawLakeStatus& status);
std::size_t fragment_relay_from_typed(Fragment& fragment,
                                      Fragment& source,
                                      std::uint64_t source_stream_id,
                                      std::uint64_t input_stream_id,
                                      std::uint32_t sender_id,
                                      RawLakeStatus& status);
void fragment_result_to_arrow_typed(Fragment& fragment,
                                    std::size_t out_stream_addr,
                                    RawLakeStatus& status);

}  // namespace sirius::ffi
