// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "codegen/plan/bit_spec.hpp"  // bitfield_spec
#include "codegen/plan/leaf_desc.hpp"
#include "codegen/plan/operator_registry.hpp"  // ChannelId
#include "codegen/plan/plan_dsl.hpp"
#include "codegen/plan/representation.hpp"
#include "codegen/plan/validity.hpp"

#include <cudf/types.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace simpatico {

using NodeId = std::uint32_t;

// Structural identity of a dataflow value: the (producing node, output port) it
// leaves on. Decode keys and resolves values by this, never by a path string.
// Node 0 port 0 is the column input.
struct ValueId {
  NodeId node       = 0;
  ChannelId channel = 0;
};

inline bool operator==(ValueId a, ValueId b) { return a.node == b.node && a.channel == b.channel; }
inline bool operator!=(ValueId a, ValueId b) { return !(a == b); }

// Pack a ValueId into a unique 64-bit key (channel is a uint8, so node<<8 leaves
// no room for collision). Shared by the decode memo and the compress walk maps.
inline constexpr std::uint64_t value_id_key(ValueId v) noexcept
{
  return (static_cast<std::uint64_t>(v.node) << 8) | v.channel;
}

// Hasher so ValueId can key an unordered_map/set (the compress walk's columns /
// reprs / refcount tables).
struct ValueIdHash {
  std::size_t operator()(ValueId v) const noexcept
  {
    return static_cast<std::size_t>(value_id_key(v));
  }
};

struct PlanEdge {
  std::string channel;
  NodeId child = 0;
};

struct bitextract_attrs {
  std::vector<bitfield_spec> fields;
  cudf::data_type output_type{cudf::type_id::EMPTY};
};

struct bitjoin_input_ref {
  NodeId node = 0;
  std::string channel;
  std::optional<bit_range> range;
};

struct bitjoin_attrs {
  std::vector<bitjoin_input_ref> inputs;
  cudf::data_type output_type{cudf::type_id::EMPTY};
};

struct op_attrs {
  std::optional<bitextract_attrs> bitextract;
  std::optional<bitjoin_attrs> bitjoin;
  // A Bitpack from `bitpack_gcd`: its encoder detects the per-chunk divisor. Encode-only,
  // so it is not persisted; a divisor-free Bitpack decodes the same either way.
  bool bitpack_gcd = false;
  // A Dictionary from `dictionary_lowcard`: the caller asserts few distinct values, so the
  // encoder skips its cardinality check. Encode-only, like bitpack_gcd.
  bool dictionary_lowcard = false;
  // A Dictionary from `(keys=<token>)`: its STRING encoder starts from the keys cached under the
  // token and caches the keys it encodes with. Encode-only, like bitpack_gcd.
  std::optional<std::uint64_t> dictionary_keys;
  // An OnPair from `(dict=<token>)`: its encoder uses the dictionary cached under the token
  // as is. Encode-only, like bitpack_gcd.
  std::optional<std::uint64_t> onpair_dictionary;
};

struct PlanNode {
  std::string op;
  std::vector<PlanEdge> children;
  op_attrs attrs;

  // Producer metadata (populated by plan_tree_from_steps for decode). The
  // output_paths string keys are the node.channels buffer contract shared by
  // encode and decode.
  std::vector<std::string> output_names;  // port names in step order
  std::vector<std::string> output_paths;  // dotted paths this op produces

  // Structural identity of each value this op consumes, in field order: the
  // (node, port) each input is produced on. Both compress and decode resolve
  // cross-node values against this, so neither has to match DSL path strings.
  // For a single-input op this holds one entry; for a bitjoin, one per field.
  // Populated by compute_input_sources from the edge wiring + bitjoin attrs.
  std::vector<ValueId> input_sources;

  // Node-owned compressed representations. Two storage slots cover every shape:
  //
  //   * `rep` — this op's own single representation. Set for all JIT-fused ops
  //     (Delta/Rle/Bitpack/For/Zigzag).
  //
  //   * `channels` — terminal OUTPUT representations (identity / RawFused),
  //     keyed by their DSL output PATH. Set for a producing node's non-consumed
  //     outputs — e.g. `for`'s `references` channel or the RawFused `values`
  //     passthrough of an Rle or the `deltas` passthrough of a For.
  std::unique_ptr<compressed_representation> rep;
  std::unordered_map<std::string, std::unique_ptr<compressed_representation>> channels;

  // Per-node decode metadata populated by the compress walk from
  // rep->describe_meta(). Used by reconstruct_decode_representation to supply
  // information (e.g. uncompressed_size for ANS/Bitcomp) that cannot be
  // recovered from the stored channel buffers alone.
  leaf_meta_v meta{leaf_meta::none{}};

  // Byte width of a `dictionary` node's keys: > 0 when every key has that uniform width, 0 when the
  // keys are variable-width or empty, -1 when unknown. Written only before the tree is published:
  // the compress walk (plan/compress.cpp) copies the representation's prepared width, and the
  // reader (api/compressed_table_io.cpp) reads it from the header, or where that leaves it unknown
  // derives it from the self-stored representation or a supported identity `keys_offsets` leaf.
  // Consumed by
  // reconstruct_decode_representation (plan/representation_factory.cpp), which publishes it on the
  // decode-local representation and checks that a positive width matches the total key character
  // size, and by the dict_codes gather specialization (plan/decompress.cpp), which declines a value
  // <= 0.
  std::int64_t dictionary_key_width_hint = -1;
  // Set by the reader when a positive dictionary_key_width_hint came from the header rather than
  // the keys, so a decode that addresses the keys by it checks each key's offsets. Not serialized.
  bool dictionary_key_width_read = false;

  // A `dictionary` node's longest key in bytes and the chars its decode writes, -1 when unknown.
  // Measured by the encoder and serialized, so the small-dictionary decode reads neither back.
  std::int32_t dictionary_max_key_bytes = -1;
  std::int64_t dictionary_decoded_chars = -1;

  // Bytes allocated to a `dictionary` node's keys, -1 when unknown. Written by the
  // compress walk (plan/compress.cpp) before the tree is published and never serialized, so a
  // deserialized tree leaves it unknown. Consumed by probe_column.
  std::int64_t dictionary_keys_bytes = -1;

  // Keys of a `dictionary` node, -1 when unknown. Recorded and consumed like
  // dictionary_keys_bytes.
  std::int64_t dictionary_key_count = -1;
};

struct PlanTree {
  std::vector<PlanNode> nodes;

  // The column's validity, detached from the dataflow the nodes describe.
  // compress_column strips it off the input before the walk and decompress_column
  // reattaches it after, so no node -- and no plan DSL -- ever refers to it.
  // Default-constructed (all_valid) for a column with no nulls, which costs
  // nothing to carry.
  validity_sidecar validity;
};

std::optional<PlanTree> plan_tree_from_dsl(std::string_view dsl, std::string* error_out = nullptr);

// Build the canonical PlanTree from the parsed plan steps.
std::optional<PlanTree> plan_tree_from_steps(std::vector<plan_step> const& steps,
                                             std::string* error_out = nullptr);

// Populate every node's input_sources from the tree's edge wiring (and bitjoin attrs, which carry
// input order). Called after the tree is built from the DSL or deserialized, so decode has
// structural value identity without path strings. Throws std::invalid_argument if an edge or
// bitjoin input names a channel that its producing node does not output.
void compute_input_sources(PlanTree& tree);

// The output port that `channel` names on `node`, as numbered in input_sources, or nullopt if
// `node` does not exist or does not output `channel`. Node 0 (input) has no named outputs: any
// channel on it names its single value, port 0.
std::optional<ChannelId> output_port(PlanTree const& tree, NodeId node, std::string const& channel);

// The column stored by the identity leaf for `channel`, an output of `node` that no child consumes,
// or nullptr when the channel is consumed, absent, or stored by another codec.
cudf::column const* terminal_identity_channel(PlanNode const& node, std::string const& channel);

std::string dotted_label(PlanTree const& tree, NodeId node);

// Render a PlanTree back to plan DSL text (the inverse of plan_tree_from_dsl).
// Paths are derived structurally from the edge wiring, so this works on a tree
// deserialized from disk (which carries no DSL). Round-trips through
// parse_plan_dsl to an equivalent tree.
std::string render_plan_tree(PlanTree const& tree);

}  // namespace simpatico
