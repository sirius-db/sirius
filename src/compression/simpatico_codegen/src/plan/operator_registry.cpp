// SPDX-License-Identifier: Apache-2.0
//
// The operator registry: one table describing every operator kind, plus the
// name/id/channel lookups and the make_compressor factory that derive from it.
// reconstruct_representation, all_compressor_names, the fusion/explorer
// predicates, and DSL channel canonicalisation all consult this table so the
// operator set has a single source of truth.

#include "codegen/plan/operator_registry.hpp"

#include "codegen/plan/plan_interpreter.hpp"
#include "codegen/plan/representation.hpp"
#include "operators/onpair_representation.hpp"

#include <nvcomp/version.h>

#include <charconv>
#include <stdexcept>  // IWYU pragma: keep
#include <string_view>

namespace simpatico {
namespace {

// Suffix after `prefix_` (i.e. the parameter part of a `<prefix>_<params>`
// name), or nullopt if `name` is not that parameterised form.
std::optional<std::string_view> after_prefix(std::string const& name, std::string_view prefix)
{
  if (name.size() > prefix.size() + 1 && name.compare(0, prefix.size(), prefix) == 0 &&
      name[prefix.size()] == '_') {
    return std::string_view(name).substr(prefix.size() + 1);
  }
  return std::nullopt;
}

}  // namespace

std::vector<OperatorInfo> const& operator_registry()
{
  // Catalog order: all_compressor_names() emits explorable ops in this order.
  // channels are canonical DSL output ports used for plan routing; {} =
  // variable-arity. Generic reps usually expose the same names through
  // named_channels(), while fused reps persist separate manifest buffers.
  // Decode-only transients such as Bitpack bp_offsets are never registry ports.
  // clang-format off
  // One row per operator; kept on a single line each (formatting disabled).
  //  id               name              channels                                                                 expl   term   pre    cg
  static const std::vector<OperatorInfo> kTable = {
    {OpId::Delta,          "delta",           {"differences"},                                                        true,  false, true,  true},
    {OpId::Rle,            "rle",             {"runs", "values"},                                                     true,  false, true,  true},
    {OpId::Bitpack,        "bitpack",         {"chunk_min", "chunk_count", "chunk_bits", "packed", "chunk_divisors"}, true,  false, false, true},
    {OpId::For,            "for",             {"deltas", "references"},                                               true,  false, true,  true},
    {OpId::Zigzag,         "zigzag",          {"zigzag"},                                                             true,  false, true,  true},
    {OpId::Dictionary,     "dictionary",      {},                                                                     true,  false, false, false},
    {OpId::Alp,            "alp",             {"integers", "exceptions", "exception_positions", "metadata"},          true,  false, true,  false},
    {OpId::AlpRd,          "alp_rd",          {"right_parts", "dict_indices", "dict", "metadata", "exceptions", "exception_positions"}, true, false, true, false},
    {OpId::Ans,            "ans",             {"output"},                                                             true,  true,  false, false},
    {OpId::Bitcomp,        "bitcomp",         {"output"},                                                             true,  true,  false, false},
    {OpId::Snappy,         "snappy",          {"output"},                                                             true,  true,  false, false},
    {OpId::Deflate,        "deflate",         {"output"},                                                             true,  true,  false, false},
    {OpId::Lz4,            "lz4",             {"output"},                                                             true,  true,  false, false},
    {OpId::OnPair,         "onpair",          {"codes", "sidecar", "dict", "lens"},                                   true,  true,  false, false},
    {OpId::Bitextract,     "bitextract",      {},                                                                     true,  false, true,  false},
    {OpId::Identity,       "identity",        {"data"},                                                               false, false, false, false},
    {OpId::NvcompCascaded, "nvcomp_cascaded", {"output"},                                                             false, false, false, false},
    {OpId::StrSplit,       "str_split",       {"offsets", "chars"},                                                   true,  false, true,  false},
  };
  // clang-format on
  return kTable;
}

OperatorInfo const& op_info(OpId id)
{
  for (auto const& e : operator_registry()) {
    if (e.id == id) return e;
  }
  // Unreachable: every OpId has a row.
  return operator_registry().front();
}

namespace {

// Reads an optional `(<key>=<token>)` suffix; false when @p suffix is anything else.
bool parse_token_suffix(std::string_view suffix,
                        std::string_view key,
                        std::optional<std::uint64_t>& token)
{
  if (suffix.empty()) return true;
  if (!suffix.starts_with('(') || !suffix.ends_with(')')) return false;
  suffix.remove_prefix(1);
  suffix.remove_suffix(1);
  if (!suffix.starts_with(key) || !suffix.substr(key.size()).starts_with('=')) return false;
  suffix.remove_prefix(key.size() + 1);
  std::uint64_t value     = 0;
  auto const [end, error] = std::from_chars(suffix.data(), suffix.data() + suffix.size(), value);
  if (error != std::errc{} || end != suffix.data() + suffix.size()) return false;
  token = value;
  return true;
}

}  // namespace

std::optional<dictionary_name> parse_dictionary_name(std::string_view name)
{
  dictionary_name out;
  if (name.starts_with(kDictionaryLowcardName)) {
    out.lowcard = true;
    name.remove_prefix(kDictionaryLowcardName.size());
  } else if (name.starts_with("dictionary")) {
    name.remove_prefix(std::string_view("dictionary").size());
  } else {
    return std::nullopt;
  }
  if (!parse_token_suffix(name, "keys", out.keys)) return std::nullopt;
  return out;
}

std::optional<onpair_name> parse_onpair_name(std::string_view name)
{
  onpair_name out;
  if (name.starts_with(kOnPairStringsName)) {
    out.strings = true;
    name.remove_prefix(kOnPairStringsName.size());
  } else if (name.starts_with("onpair")) {
    name.remove_prefix(std::string_view("onpair").size());
  } else {
    return std::nullopt;
  }
  if (!parse_token_suffix(name, "dict", out.dictionary)) return std::nullopt;
  return out;
}

std::optional<OpId> op_id_from_name(std::string const& name)
{
  // Parameterised bitextract family: any `bitextract_<spec>` (spec validity is
  // re-checked at construction/reconstruction).
  if (strip_bitextract_prefix(name)) return OpId::Bitextract;

  for (auto const& e : operator_registry()) {
    if (name == e.name) return e.id;
  }

  if (name == kBitpackGcdName) return OpId::Bitpack;
  if (parse_dictionary_name(name)) return OpId::Dictionary;

  // Parameterised suffix families sharing a bare-name entry above.
  if (after_prefix(name, "bitcomp")) return OpId::Bitcomp;
  if (after_prefix(name, "nvcomp_cascaded")) return OpId::NvcompCascaded;
  if (parse_onpair_name(name)) return OpId::OnPair;
  return std::nullopt;
}

std::vector<std::string> const* canonical_channels(OpId id)
{
  auto const& ch = op_info(id).channels;
  return ch.empty() ? nullptr : &ch;
}

std::optional<ChannelId> channel_id(OpId id, std::string_view channel)
{
  auto const& ch = op_info(id).channels;
  for (std::size_t i = 0; i < ch.size(); ++i) {
    if (ch[i] == channel) return static_cast<ChannelId>(i);
  }
  return std::nullopt;
}

std::vector<std::string> const& all_compressor_names()
{
  static std::vector<std::string> const names = [] {
    std::vector<std::string> out;
    for (auto const& op : operator_registry()) {
      if (!op.explorable) continue;
      // bitextract's DSL names are its float aliases, not the bare op name.
      if (op.id == OpId::Bitextract) {
        out.emplace_back("bitextract_f32");
        out.emplace_back("bitextract_f64");
      } else {
        out.emplace_back(op.name);
      }
    }
    return out;
  }();
  return names;
}

bool is_terminal_compressor(std::string const& name)
{
  auto id = op_id_from_name(name);
  return id && op_info(*id).terminal;
}

bool is_preprocessing_compressor(std::string const& name)
{
  auto id = op_id_from_name(name);
  return id && op_info(*id).preprocessing;
}

// A node is codegen-fusable iff its OperatorInfo (registry table above) carries
// the `codegen` flag.
bool is_codegen_compressor(std::string const& op)
{
  auto id = op_id_from_name(op);
  return id && op_info(*id).codegen;
}

// Resolve a DSL compressor name to a compressor instance, or nullptr if the
// name is unknown or its parameters are malformed. The fused ops
// (delta/rle/bitpack/for/zigzag) return nullptr here — they go through the JIT
// codegen encoder, not a compressor factory.
std::unique_ptr<compressor> make_compressor(std::string const& name)
{
  auto id = op_id_from_name(name);
  if (!id) return nullptr;
  switch (*id) {
    case OpId::Unknown: return nullptr;
    case OpId::Identity: return std::make_unique<identity_compressor>();
    case OpId::Dictionary: {
      auto const dictionary = parse_dictionary_name(name);
      return std::make_unique<dictionary_compressor>(dictionary->lowcard, dictionary->keys);
    }
    case OpId::StrSplit: return std::make_unique<str_split_compressor>();
    case OpId::Alp: return std::make_unique<alp_compressor>();
    case OpId::AlpRd: return std::make_unique<alp_rd_compressor>();
    case OpId::Ans: return std::make_unique<ans_compressor>();
    case OpId::Snappy: return std::make_unique<snappy_compressor>();
    case OpId::OnPair: {
      auto onpair                   = std::make_unique<onpair_compressor>();
      onpair->config.string_aligned = parse_onpair_name(name)->strings;
      return onpair;
    }
    case OpId::Lz4: return std::make_unique<lz4_compressor>();
    case OpId::Deflate: return std::make_unique<deflate_compressor>();
    case OpId::Bitextract: {
      if (auto suffix = strip_bitextract_prefix(name)) {
        if (!parse_bitextract_spec(*suffix).fields.empty()) {
          return std::make_unique<bitextract_compressor>(*suffix);
        }
      }
      return nullptr;
    }
    case OpId::Bitcomp: {
      // Bare `bitcomp` (and `bitcomp_default`) select algorithm 0;
      // `bitcomp_sparse` selects nvcomp's sparse algorithm.
      if (name == "bitcomp") return std::make_unique<bitcomp_compressor>();
      int algorithm = 0;
      if (auto suffix = after_prefix(name, "bitcomp");
          suffix && parse_bitcomp_suffix(*suffix, &algorithm)) {
        return std::make_unique<bitcomp_compressor>(algorithm);
      }
      return nullptr;
    }
    case OpId::NvcompCascaded: {
#if NVCOMP_VER_MAJOR >= 6
      throw std::runtime_error("nvcomp_cascaded: unavailable with nvCOMP 6");
#else
      // `nvcomp_cascaded` — nvcomp default opts; `nvcomp_cascaded_<N>D<M>R<K>B` — explicit opts.
      if (name == "nvcomp_cascaded") return std::make_unique<cascaded_compressor>();
      int deltas = 0, rles = 0, bp = 0;
      if (auto suffix = after_prefix(name, "nvcomp_cascaded");
          suffix && parse_nvcomp_cascaded_suffix(*suffix, &deltas, &rles, &bp)) {
        return std::make_unique<cascaded_compressor>(deltas, rles, bp);
      }
      return nullptr;
#endif
    }
    // Codegen-fused ops are built by the JIT encoder, not this factory.
    case OpId::Delta:
    case OpId::Rle:
    case OpId::Bitpack:
    case OpId::For:
    case OpId::Zigzag: return nullptr;
  }
  return nullptr;
}

}  // namespace simpatico
