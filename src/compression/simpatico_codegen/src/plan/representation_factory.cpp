// SPDX-License-Identifier: Apache-2.0
//
// representation_factory.cpp — reconstruction of a compressed_representation from a compressor
// name and its named output columns. One throwing factory validates the channels and adopts them
// into the matching representation; the loader (reconstruct_representation) and the decoder
// (reconstruct_decode_representation) differ only in how a dictionary publishes its key width and
// in how they report errors.

#include "codegen/plan/operator_registry.hpp"
#include "codegen/plan/plan_interpreter.hpp"
#include "codegen/plan/plan_tree.hpp"
#include "codegen/plan/representation.hpp"
#include "decode/decode_session.hpp"
#include "operators/onpair_representation.hpp"
#include "util/host_observation.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/memory_resource>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace simpatico {

namespace {

using channel_columns = std::vector<std::unique_ptr<cudf::column>>;

[[noreturn]] void reject(std::string const& message) { throw std::invalid_argument(message); }

// Require exactly the `expected` channel names, in order.
void require_channels(std::string const& op,
                      std::vector<std::string> const& names,
                      std::initializer_list<char const*> expected)
{
  if (names.size() != expected.size() ||
      !std::equal(names.begin(), names.end(), expected.begin())) {
    std::string listed;
    for (auto const* name : expected)
      listed += (listed.empty() ? "" : ", ") + std::string{name};
    reject(op + " outputs must be named '" + listed + "'");
  }
}

// The single UINT8 `output` payload of an nvCOMP codec, with the uncompressed type, row count, and
// byte count from its leaf metadata, passed to `make` together with the adopted payload buffer.
template <typename Meta, typename Make>
std::unique_ptr<compressed_representation> make_payload(std::string const& codec,
                                                        std::vector<std::string> const& names,
                                                        channel_columns& channels,
                                                        leaf_meta_v const& metadata,
                                                        Make make)
{
  require_channels(codec, names, {"output"});
  auto const payload_type = channels[0]->type().id();
  if (payload_type != cudf::type_id::UINT8 && payload_type != cudf::type_id::UINT32 &&
      payload_type != cudf::type_id::UINT64) {
    reject(codec + " 'output' must be UINT8, UINT32 or UINT64");
  }
  auto const* meta = std::get_if<Meta>(&metadata);
  if (!meta) reject(codec + ": missing leaf metadata (uncompressed_size, original_type_id)");
  if constexpr (std::is_same_v<Meta, leaf_meta::ans> ||
                std::is_same_v<Meta, leaf_meta::nvcomp_cascaded>) {
    auto const error = detail::nvcomp_payload_compatibility_error(codec, meta->payload_format);
    if (!error.empty()) reject(error);
  }
  auto const type       = cudf::data_type{static_cast<cudf::type_id>(meta->original_type_id)};
  auto const bytes      = meta->uncompressed_size;
  auto const rows       = bytes > 0 && cudf::is_fixed_width(type)
                            ? static_cast<cudf::size_type>(bytes / cudf::size_of(type))
                            : 0;
  auto const compressed = static_cast<std::size_t>(channels[0]->size()) *
                          static_cast<std::size_t>(cudf::size_of(channels[0]->type()));
  auto payload = std::move(channels[0]->release().data);
  return make(*meta, type, rows, std::move(payload), compressed, bytes);
}

template <typename Rep, typename Meta>
std::unique_ptr<compressed_representation> make_simple_payload(
  std::string const& codec,
  std::vector<std::string> const& names,
  channel_columns& channels,
  leaf_meta_v const& metadata)
{
  return make_payload<Meta>(codec, names, channels, metadata, [](Meta const&, auto&&... args) {
    return std::make_unique<Rep>(std::forward<decltype(args)>(args)...);
  });
}

// A dictionary node's published sizes; -1 fields are unknown.
struct dictionary_hints {
  std::int64_t key_width;
  std::int32_t max_key_bytes;
  std::int64_t decoded_chars;
  bool key_width_read;
};

// Assemble the dictionary by adopting its channels. cuDF's factories retag unsigned indices (for
// example a narrow field a bitjoin decodes) as the signed type of the same width.
std::unique_ptr<compressed_representation> make_dictionary(std::vector<std::string> const& names,
                                                           channel_columns& channels,
                                                           std::optional<dictionary_hints> hints,
                                                           ::cuda::stream_ref stream,
                                                           ::cuda::mr::device_resource_ref mr)
{
  auto const key_width =
    hints ? std::optional<std::int64_t>{hints->key_width} : std::optional<std::int64_t>{};
  require_channels("dictionary", names, {"keys_offsets", "keys_chars", "indices"});
  auto const offsets_type = channels[0]->type().id();
  if ((offsets_type != cudf::type_id::INT32 && offsets_type != cudf::type_id::INT64) ||
      channels[1]->type().id() != cudf::type_id::UINT8) {
    reject("dictionary: invalid key offsets/chars types");
  }
  if (channels[0]->size() < 1 || channels[0]->null_count() != 0) {
    reject("dictionary: key offsets must be nonempty and null-free");
  }
  auto const keys = channels[0]->size() - 1;
  // A positive width fixes the chars extent exactly; anything else is corrupt metadata, not a shape
  // to decline, because the gather addresses the chars with it.
  if (key_width &&
      (*key_width < -1 || (*key_width > 0 && static_cast<std::int64_t>(channels[1]->size()) !=
                                               std::int64_t{keys} * *key_width))) {
    reject("dictionary: key width hint does not describe the key channels");
  }
  auto key_strings =
    cudf::make_strings_column(keys,
                              std::move(channels[0]),
                              strings_data_buffer(std::move(*channels[1]->release().data)),
                              0,
                              cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr));
  auto dictionary =
    cudf::make_dictionary_column(std::move(key_strings), std::move(channels[2]), stream, mr);
  if (!key_width) {
    return dictionary_compressed_representation::from_encoded_column(
      std::move(dictionary), stream, mr);
  }
  auto rep = std::make_unique<dictionary_compressed_representation>(std::move(dictionary));
  rep->constant_key_width      = *key_width;
  rep->constant_key_width_read = hints->key_width_read;
  rep->max_key_bytes           = hints->max_key_bytes;
  rep->decoded_chars           = hints->decoded_chars;
  return rep;
}

// Validate `channels` against the codec named `compressor_name` and adopt them into its
// representation. `hints` are the dictionary sizes to publish; when absent the width is measured on
// `stream`, which waits for the stream.
std::unique_ptr<compressed_representation> reconstruct(std::string const& compressor_name,
                                                       std::vector<std::string> const& names,
                                                       channel_columns channels,
                                                       leaf_meta_v const& meta,
                                                       std::optional<dictionary_hints> hints,
                                                       ::cuda::stream_ref stream,
                                                       ::cuda::mr::device_resource_ref mr)
{
  if (names.size() != channels.size() ||
      std::any_of(channels.begin(), channels.end(), [](auto const& column) { return !column; })) {
    reject("reconstruction: missing output channel for '" + compressor_name + "'");
  }
  auto const id = op_id_from_name(compressor_name);
  if (!id) reject("unsupported compressor '" + compressor_name + "' for reconstruction");
  switch (*id) {
    case OpId::Identity:
      if (channels.size() != 1) reject("identity expects exactly one output column");
      return std::make_unique<identity_compressed_representation>(std::move(channels[0]));
    case OpId::Dictionary: return make_dictionary(names, channels, hints, stream, mr);
    case OpId::Alp: {
      require_channels("alp", names, {"integers", "exceptions", "exception_positions", "metadata"});
      auto const integers   = channels[0]->type().id();
      auto const exceptions = channels[1]->type().id();
      if (!((integers == cudf::type_id::INT32 && exceptions == cudf::type_id::FLOAT32) ||
            (integers == cudf::type_id::INT64 && exceptions == cudf::type_id::FLOAT64)) ||
          channels[2]->type().id() != cudf::type_id::INT32 ||
          channels[3]->type().id() != cudf::type_id::UINT16 ||
          channels[1]->size() != channels[2]->size()) {
        reject("alp: invalid channel types or exception sizes");
      }
      // The exceptions keep the original float type by construction.
      return std::make_unique<alp_compressed_representation>(channels[1]->type(),
                                                             channels[0]->size(),
                                                             channels[3]->size(),
                                                             std::move(channels[0]),
                                                             std::move(channels[1]),
                                                             std::move(channels[2]),
                                                             std::move(channels[3]));
    }
    case OpId::AlpRd: {
      require_channels(
        "alp_rd",
        names,
        {"right_parts", "dict_indices", "dict", "metadata", "exceptions", "exception_positions"});
      auto const right = channels[0]->type().id();
      if ((right != cudf::type_id::UINT32 && right != cudf::type_id::UINT64) ||
          channels[1]->type().id() != cudf::type_id::UINT8 ||
          channels[2]->type().id() != cudf::type_id::UINT16 ||
          channels[3]->type().id() != cudf::type_id::UINT8 || channels[3]->size() < 1 ||
          channels[4]->type().id() != cudf::type_id::UINT16 ||
          channels[5]->type().id() != cudf::type_id::INT32 ||
          channels[4]->size() != channels[5]->size() ||
          channels[0]->size() != channels[1]->size()) {
        reject("alp_rd: invalid channel types or sizes");
      }
      // The right-part bit width is the single metadata byte, which an .hpln header also
      // records; only a caller without the header's record reads it back.
      std::uint8_t right_bw = 0;
      if (auto const* m = std::get_if<leaf_meta::alp_rd>(&meta)) {
        right_bw = m->right_bw;
      } else {
        read_device_bytes_completed(
          &right_bw, channels[3]->view().head<void>(), sizeof right_bw, stream);
      }
      auto const type = cudf::data_type{right == cudf::type_id::UINT64 ? cudf::type_id::FLOAT64
                                                                       : cudf::type_id::FLOAT32};
      // The decode shifts the dictionary's 16-bit left parts by right_bw into a value as wide
      // as the type.
      int const total_bits = right == cudf::type_id::UINT64 ? 64 : 32;
      if (right_bw < total_bits - 16 || right_bw >= total_bits) {
        reject("alp_rd: right-part bit width out of range");
      }
      auto const rows = channels[0]->size();
      return std::make_unique<alp_rd_compressed_representation>(type,
                                                                rows,
                                                                right_bw,
                                                                std::move(channels[0]),
                                                                std::move(channels[1]),
                                                                std::move(channels[2]),
                                                                std::move(channels[3]),
                                                                std::move(channels[4]),
                                                                std::move(channels[5]));
    }
    case OpId::StrSplit: {
      // chars is UINT8, or widened (UINT32/UINT64) to hold more than 2 GB under the 2^31-element
      // column cap (see str_split_compressor).
      require_channels("str_split", names, {"offsets", "chars"});
      auto const offsets = channels[0]->type().id();
      auto const chars   = channels[1]->type().id();
      if ((offsets != cudf::type_id::INT32 && offsets != cudf::type_id::INT64) ||
          (chars != cudf::type_id::UINT8 && chars != cudf::type_id::UINT32 &&
           chars != cudf::type_id::UINT64)) {
        reject("str_split: invalid channel types");
      }
      auto const rows = channels[0]->size() > 0 ? channels[0]->size() - 1 : 0;
      return std::make_unique<str_split_compressed_representation>(
        rows, std::move(channels[0]), std::move(channels[1]));
    }
    case OpId::Bitextract: {
      auto const suffix = strip_bitextract_prefix(compressor_name);
      auto spec         = parse_bitextract_spec(suffix ? *suffix : std::string_view{});
      if (spec.fields.empty() || spec.fields.size() != channels.size()) {
        reject("bitextract: bad spec or field count in '" + compressor_name + "'");
      }
      for (std::size_t i = 0; i < channels.size(); ++i) {
        if (spec.fields[i].name != names[i]) {
          reject("bitextract: output name mismatch at index " + std::to_string(i));
        }
      }
      return std::make_unique<bitextract_compressed_representation>(std::move(spec),
                                                                    std::move(channels));
    }
    case OpId::Ans:
      return make_payload<leaf_meta::ans>(
        "ans", names, channels, meta, [](auto const& ans, auto&&... args) {
          auto rep =
            std::make_unique<ans_compressed_representation>(std::forward<decltype(args)>(args)...);
          rep->payload_format = ans.payload_format;
          return rep;
        });
    case OpId::Snappy:
      return make_simple_payload<snappy_compressed_representation, leaf_meta::snappy>(
        "snappy", names, channels, meta);
    case OpId::OnPair: {
      require_channels("onpair", names, {"codes", "sidecar", "dict", "lens"});
      if (channels[0]->type().id() != cudf::type_id::UINT32 ||
          channels[1]->type().id() != cudf::type_id::UINT32 ||
          channels[2]->type().id() != cudf::type_id::UINT8 ||
          channels[3]->type().id() != cudf::type_id::UINT8) {
        reject("onpair: invalid channel types");
      }
      auto const* m = std::get_if<leaf_meta::onpair>(&meta);
      if (!m) reject("onpair: missing leaf metadata");
      return onpair_compressed_representation::from_channels(*m,
                                                             std::move(channels[0]),
                                                             std::move(channels[1]),
                                                             std::move(channels[2]),
                                                             std::move(channels[3]));
    }
    case OpId::Lz4:
      return make_simple_payload<lz4_compressed_representation, leaf_meta::lz4>(
        "lz4", names, channels, meta);
    case OpId::Deflate:
      return make_simple_payload<deflate_compressed_representation, leaf_meta::deflate>(
        "deflate", names, channels, meta);
    case OpId::Bitcomp:
      return make_payload<leaf_meta::bitcomp>(
        "bitcomp", names, channels, meta, [](auto const& bitcomp, auto&&... args) {
          return std::make_unique<bitcomp_compressed_representation>(
            std::forward<decltype(args)>(args)..., bitcomp.algorithm);
        });
    case OpId::NvcompCascaded:
      return make_payload<leaf_meta::nvcomp_cascaded>(
        "nvcomp_cascaded", names, channels, meta, [](auto const& cascaded, auto&&... args) {
          return std::make_unique<cascaded_compressed_representation>(
            std::forward<decltype(args)>(args)...,
            cascaded.num_deltas,
            cascaded.num_RLEs,
            cascaded.use_bp,
            cascaded.payload_format);
        });
    // The fused ops have no standalone reconstruction; the codegen decode path inverts them.
    case OpId::Bitpack:
    case OpId::Delta:
    case OpId::Rle:
    case OpId::For:
    case OpId::Zigzag: break;
  }
  reject("unsupported compressor '" + compressor_name + "' for reconstruction");
}

}  // namespace

std::unique_ptr<compressed_representation> reconstruct_representation(
  std::string const& compressor_name,
  std::vector<std::string> const& output_names,
  std::vector<std::unique_ptr<cudf::column>> outputs,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr,
  std::string* error_out,
  leaf_meta_v const& meta)
{
  try {
    return reconstruct(
      compressor_name, output_names, std::move(outputs), meta, std::nullopt, stream, mr);
  } catch (std::invalid_argument const& error) {
    if (error_out) *error_out = error.what();
    return nullptr;
  }
}

std::unique_ptr<compressed_representation> reconstruct_decode_representation(
  PlanNode const& node,
  std::vector<std::string> const& output_names,
  std::vector<std::unique_ptr<cudf::column>> channels,
  decode_frame& frame)
{
  return reconstruct(node.op,
                     output_names,
                     std::move(channels),
                     node.meta,
                     dictionary_hints{node.dictionary_key_width_hint,
                                      node.dictionary_max_key_bytes,
                                      node.dictionary_decoded_chars,
                                      node.dictionary_key_width_read},
                     frame.stream(),
                     frame.mr());
}

std::unique_ptr<cudf::column> identity_compressed_representation::decompress(
  decode_frame& frame) const
{
  if (channels_.size() != 1 || !channels_[0]) {
    throw std::invalid_argument("identity decode: missing stored column");
  }
  return std::make_unique<cudf::column>(*channels_[0], frame.stream(), frame.mr());
}

std::unique_ptr<cudf::column> decode_standalone(compressed_representation const& rep,
                                                decode_frame& frame)
{
  auto const* standalone = dynamic_cast<standalone_compressed_representation const*>(&rep);
  if (!standalone) {
    throw std::invalid_argument("decode standalone: representation requires the plan bridge");
  }
  return standalone->decompress(frame);
}

std::unique_ptr<cudf::column> decompress_standalone_representation(
  compressed_representation const* rep,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr,
  std::string* error_out)
{
  if (!rep) {
    if (error_out) *error_out = "decompress_standalone_representation: null representation";
    return nullptr;
  }
  auto const* standalone = dynamic_cast<standalone_compressed_representation const*>(rep);
  if (!standalone) {
    if (error_out)
      *error_out = "decompress_standalone_representation: representation of kind " +
                   std::to_string(static_cast<int>(rep->kind())) +
                   " is storage-only and requires the PlanTree decode bridge (e.g. DecodeWalk)";
    return nullptr;
  }
  return decode_one(column_decode_request{std::cref(*standalone)}, stream, mr);
}

}  // namespace simpatico
