#include "sirius-ffi/src/shim.hpp"

#include "sirius-ffi/src/bridge.rs.h"  // ObjectStoreConfigArgs (cxx-generated shared struct)

#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::ffi {

namespace {

// Runs `call` with a status of the engine's and copies it into the bridge's, also when `call`
// throws: the bridge reads the status of a call that failed.
template <typename Call>
decltype(auto) reporting(RawLakeStatus& out, Call&& call)
{
  LakeStatus status;
  struct copy_back {
    RawLakeStatus& out;
    const LakeStatus& status;
    ~copy_back()
    {
      out.present = status.present;
      out.cls     = status.cls;
      out.reason  = status.reason;
      out.phase   = status.phase;
    }
  } back{out, status};
  return call(status);
}

std::string_view view(rust::Str text) { return {text.data(), text.size()}; }

template <typename T>
std::span<const T> span_of(rust::Slice<const T> slice)
{
  return {slice.data(), slice.size()};
}

}  // namespace

std::shared_ptr<ObjectStoreConfig> make_object_store_config(const ObjectStoreConfigArgs& args)
{
  return std::make_shared<ObjectStoreConfig>(
    ObjectStoreConfig{.endpoint       = std::string(args.endpoint),
                      .region         = std::string(args.region),
                      .access_key     = std::string(args.access_key),
                      .secret_key     = std::string(args.secret_key),
                      .session_token  = std::string(args.session_token),
                      .transport      = args.transport,
                      .signing_mode   = args.signing_mode,
                      .ca_bundle_path = std::string(args.ca_bundle_path),
                      .uri_prefix     = std::string(args.uri_prefix)});
}

std::unique_ptr<Context> make_context_from_config_with_object_store(
  const std::string& config_path, std::shared_ptr<ObjectStoreConfig> cfg)
{
  return make_context_from_config(config_path, std::move(cfg));
}

void drop_object_store_prefix(const Context& ctx, const std::string& uri_prefix)
{
  ctx.drop_object_store(uri_prefix);
}

std::shared_ptr<ObjectStoreConfig> object_store_config_for_uri(const Context& ctx,
                                                               const std::string& uri)
{
  return ctx.object_store_config_for(uri);
}

std::uint32_t lake_abi_version() { return sirius_lake_abi_version_v1(); }

rust::Vec<LakeReasonRow> lake_compiled_reasons()
{
  rust::Vec<LakeReasonRow> rows;
  for (auto const& reason : lake_reason_catalog()) {
    rows.push_back(LakeReasonRow{
      reason.number, rust::String(reason.name.data(), reason.name.size()), reason.cls});
  }
  return rows;
}

std::unique_ptr<std::string> lake_scan_name_raw(std::uint64_t scan_id, RawLakeStatus& status)
{
  return reporting(status, [&](LakeStatus& s) { return lake_scan_name(scan_id, s); });
}

std::unique_ptr<ObjectStoreSetHandle> make_object_store_set_handle(
  rust::Slice<const ObjectStoreConfigArgs> configs)
{
  bool refused = false;
  return make_object_store_set_handle_checked(configs, refused);
}

std::unique_ptr<ObjectStoreSetHandle> make_object_store_set_handle_checked(
  rust::Slice<const ObjectStoreConfigArgs> configs, bool& refused)
{
  refused = false;
  try {
    std::vector<std::shared_ptr<ObjectStoreConfig>> snapshots;
    snapshots.reserve(configs.size());
    for (auto const& args : configs) {
      snapshots.push_back(make_object_store_config(args));
    }
    return std::make_unique<ObjectStoreSetHandle>(
      ObjectStoreSetHandle{make_object_store_set(snapshots)});
  } catch (const std::invalid_argument&) {
    // The factory refuses a configuration with this type; anything else it throws is not about
    // the configurations.
    refused = true;
    throw;
  }
}

bool object_store_set_handles_equal(const ObjectStoreSetHandle& a,
                                    const ObjectStoreSetHandle& b) noexcept
{
  return object_store_sets_equal(*a.set, *b.set);
}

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
                     RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) {
    detail::check_lake_file(files,
                            view(location),
                            size,
                            has_version,
                            version_kind,
                            view(version),
                            ranged,
                            ranges,
                            view(delete_key),
                            visibility,
                            delete_refs,
                            s);
  });
}

void lake_check_file_range(std::uint64_t size,
                           std::uint64_t start,
                           std::uint64_t length,
                           bool has_previous,
                           std::uint64_t previous_start,
                           std::uint64_t previous_end,
                           RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) {
    detail::check_lake_file_range(
      size, start, length, has_previous, previous_start, previous_end, s);
  });
}

void draft_begin(detail::LakeScanDraft& draft,
                 std::uint8_t profile,
                 std::uint32_t profile_version,
                 rust::Str selector,
                 rust::Str label,
                 RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) {
    draft.begin(profile, profile_version, view(selector), view(label), s);
  });
}

void draft_add_column(detail::LakeScanDraft& draft,
                      rust::Str name,
                      std::uint8_t type,
                      bool nullable,
                      bool has_field_id,
                      std::int32_t field_id,
                      std::uint8_t missing,
                      RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) {
    draft.add_column(view(name), type, nullable, has_field_id, field_id, missing, s);
  });
}

std::uint32_t draft_add_delete_file(detail::LakeScanDraft& draft,
                                    std::uint8_t kind,
                                    rust::Str location,
                                    std::uint64_t size,
                                    bool has_version,
                                    std::uint8_t version_kind,
                                    rust::Str version,
                                    RawLakeStatus& status)
{
  return reporting(status, [&](LakeStatus& s) {
    return draft.add_delete_file(
      kind, view(location), size, has_version, version_kind, view(version), s);
  });
}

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
                    RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) {
    draft.add_file(view(location),
                   size,
                   has_version,
                   version_kind,
                   view(version),
                   ranged,
                   span_of(range_starts),
                   span_of(range_lengths),
                   has_row_count,
                   row_count,
                   view(delete_key),
                   visibility,
                   span_of(delete_refs),
                   s);
  });
}

void draft_end(detail::LakeScanDraft& draft, RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) { draft.end(s); });
}

rust::Vec<std::uint32_t> draft_file_delete_refs(const detail::LakeScanDraft& draft,
                                                std::size_t file)
{
  rust::Vec<std::uint32_t> refs;
  for (auto const ref : draft.file_delete_refs(file)) {
    refs.push_back(ref);
  }
  return refs;
}

void fragment_scan_begin(Fragment& fragment,
                         std::uint64_t scan_id,
                         std::uint8_t profile,
                         std::uint32_t profile_version,
                         rust::Str selector,
                         rust::Str label,
                         RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) {
    fragment.scan_begin(scan_id, profile, profile_version, view(selector), view(label), s);
  });
}

void fragment_scan_add_column(Fragment& fragment,
                              std::uint64_t scan_id,
                              rust::Str name,
                              std::uint8_t type,
                              bool nullable,
                              bool has_field_id,
                              std::int32_t field_id,
                              std::uint8_t missing,
                              RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) {
    fragment.scan_add_column(
      scan_id, view(name), type, nullable, has_field_id, field_id, missing, s);
  });
}

std::uint32_t fragment_scan_add_delete_file(Fragment& fragment,
                                            std::uint64_t scan_id,
                                            std::uint8_t kind,
                                            rust::Str location,
                                            std::uint64_t size,
                                            bool has_version,
                                            std::uint8_t version_kind,
                                            rust::Str version,
                                            RawLakeStatus& status)
{
  return reporting(status, [&](LakeStatus& s) {
    return fragment.scan_add_delete_file(
      scan_id, kind, view(location), size, has_version, version_kind, view(version), s);
  });
}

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
                            RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) {
    fragment.scan_add_file(scan_id,
                           view(location),
                           size,
                           has_version,
                           version_kind,
                           view(version),
                           ranged,
                           span_of(range_starts),
                           span_of(range_lengths),
                           has_row_count,
                           row_count,
                           view(delete_key),
                           visibility,
                           span_of(delete_refs),
                           s);
  });
}

void fragment_scan_end(Fragment& fragment, std::uint64_t scan_id, RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) { fragment.scan_end(scan_id, s); });
}

void fragment_bind_object_stores(Fragment& fragment,
                                 const ObjectStoreSetHandle& set,
                                 RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) { fragment.bind_object_stores(set.set, s); });
}

void fragment_build_typed(Fragment& fragment,
                          const std::string& substrait_plan,
                          RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) { fragment.build(substrait_plan, s); });
}

void fragment_prepare(Fragment& fragment, RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) { fragment.prepare(s); });
}

void fragment_run_typed(Fragment& fragment, RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) { fragment.run(s); });
}

std::size_t fragment_relay_from_typed(Fragment& fragment,
                                      Fragment& source,
                                      std::uint64_t source_stream_id,
                                      std::uint64_t input_stream_id,
                                      std::uint32_t sender_id,
                                      RawLakeStatus& status)
{
  return reporting(status, [&](LakeStatus& s) {
    return fragment.relay_from(source, source_stream_id, input_stream_id, sender_id, s);
  });
}

void fragment_result_to_arrow_typed(Fragment& fragment,
                                    std::size_t out_stream_addr,
                                    RawLakeStatus& status)
{
  reporting(status, [&](LakeStatus& s) { fragment.result_to_arrow(out_stream_addr, s); });
}

}  // namespace sirius::ffi
