// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace simpatico {

struct compressor;  // defined in representation.hpp

// Stable identity of an operator *kind*. Doubles as the on-disk leaf tag
// (serialised as a uint8_t in the .hpln format). Values for leaf ops are
// fixed; structural pre-processing ops (Bitextract, StrSplit) have values
// that will never appear on disk and may be renumbered freely.
enum class OpId : std::uint8_t {
  // Leaf ops — values are stable wire-format tags (do not reorder/renumber).
  Delta          = 1,
  Rle            = 2,
  Dictionary     = 3,
  Bitpack        = 4,
  Identity       = 5,
  For            = 6,
  Snappy         = 7,
  Deflate        = 8,
  Lz4            = 9,
  Ans            = 10,
  Bitcomp        = 11,
  NvcompCascaded = 12,
  Alp            = 13,
  AlpRd          = 14,
  Zigzag         = 15,
  OnPair         = 18,  // OnPair string codec (leaf): GPU encode and FastPair decode
  // Structural / pre-processing ops — not serialised as leaf tags.
  Bitextract = 16,
  StrSplit   = 17,
  // Sentinel for unknown/unrecognised kinds read from file.
  Unknown = 255,
};

// Canonical position of a channel within its operator's fixed channel set.
using ChannelId = std::uint8_t;

// One row of the operator registry: the single source of truth tying an
// operator's DSL/diagnostic name, canonical output-channel order, and
// classification together. make_compressor / reconstruct_representation /
// all_compressor_names / the fusion + explorer predicates / DSL channel
// canonicalisation all derive from this table instead of maintaining their
// own scattered name lists.
struct OperatorInfo {
  OpId id;
  std::string_view name;  // canonical DSL / diagnostic name
  // Canonical channel order, mirroring the rep's named_channels(). Empty for
  // variable-arity ops (dictionary, bitextract) whose channels are not fixed.
  std::vector<std::string> channels;
  bool explorable;     // surfaced by all_compressor_names() (false = excluded, e.g. identity)
  bool terminal;       // emits an opaque byte payload that ends a cascade branch
  bool preprocessing;  // reshapes data without necessarily shrinking it
  bool codegen;        // inverted by the JIT codegen decode path, not a rep's decompress()
};

// The full registry, in catalog order.
std::vector<OperatorInfo> const& operator_registry();

// Registry row for an OpId.
OperatorInfo const& op_info(OpId id);

// The DSL name of a Bitpack that also folds a per-chunk divisor 2^a * 5^b out of its
// residuals. It parses to a "bitpack" node with op_attrs::bitpack_gcd set, so paths,
// persisted trees and the decoder see a plain Bitpack.
inline constexpr std::string_view kBitpackGcdName = "bitpack_gcd";

// The DSL name of a Dictionary whose caller asserts that at most a tenth of the rows are
// distinct, so its encoder skips the cardinality check. It parses to a "dictionary" node
// with op_attrs::dictionary_lowcard set; persisted trees and the decoder see a Dictionary.
inline constexpr std::string_view kDictionaryLowcardName = "dictionary_lowcard";

// A Dictionary's DSL name: `dictionary` or `dictionary_lowcard`, optionally followed by
// `(keys=<token>)`. A token names the cached keys a STRING column's encoder starts from, and
// under which it caches the keys it encodes with; like lowcard, it is encode-only.
struct dictionary_name {
  bool lowcard = false;
  std::optional<std::uint64_t> keys;
};

// The Dictionary that @p name spells, or nullopt if it spells none.
std::optional<dictionary_name> parse_dictionary_name(std::string_view name);

// The DSL name of an OnPair that parses each string on its own, under str_split.
inline constexpr std::string_view kOnPairStringsName = "onpair_strings";

// An OnPair's DSL name: `onpair` or `onpair_strings`, optionally followed by `(dict=<token>)`,
// which names the dictionary cached under the token (cache_onpair_dictionary) that the
// encoder uses as is. Encode-only, like a Dictionary's keys.
struct onpair_name {
  bool strings = false;
  std::optional<std::uint64_t> dictionary;
};

// The OnPair that @p name spells, or nullopt if it spells none.
std::optional<onpair_name> parse_onpair_name(std::string_view name);

// Resolve a DSL compressor name (including parameterised suffix forms) to its
// OpId, or nullopt if unrecognised.
std::optional<OpId> op_id_from_name(std::string const& name);

// Canonical output-channel order for `id`, or nullptr for variable-arity ops.
std::vector<std::string> const* canonical_channels(OpId id);

// Canonical index of `channel` within op `id`'s channel set, or nullopt.
std::optional<ChannelId> channel_id(OpId id, std::string_view channel);

// Operator names the explorer / sweep attempt, in catalog order. bitextract
// expands to its float aliases; non-explorable ops (identity, nvcomp_cascaded)
// are excluded.
std::vector<std::string> const& all_compressor_names();

// Terminal ops emit an opaque byte payload that ends a cascade branch.
bool is_terminal_compressor(std::string const& name);

// Preprocessing (transform) ops reshape data without necessarily shrinking it.
bool is_preprocessing_compressor(std::string const& name);

/// Resolve a DSL compressor name to a compressor instance, or nullptr if
/// the name is unknown. The fused ops (delta / rle / bitpack / for / zigzag) are
/// not here — they go through the JIT codegen encoder, not a compressor factory.
///
/// Factory-created names (including parameterised suffix forms):
///   identity, dictionary, str_split, alp, alp_rd, ans, snappy, lz4, deflate,
///   bitcomp[_default|_sparse], nvcomp_cascaded[_<opts>], bitextract_<spec>.
std::unique_ptr<compressor> make_compressor(std::string const& name);

}  // namespace simpatico
