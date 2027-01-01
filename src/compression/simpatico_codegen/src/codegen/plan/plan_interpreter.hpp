// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "codegen/plan/leaf_desc.hpp"
#include "codegen/plan/plan_dsl.hpp"
#include "codegen/plan/plan_tree.hpp"
#include "codegen/plan/representation.hpp"
#include "codegen/selection/chunk_row_set.hpp"
#include "codegen/selection/selection.hpp"
#include "codegen/util/stream_pool.hpp"

#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <cuda/memory_resource>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace simpatico {

/// Builder for assembling a PlanTree from codegen output.
///
/// `leaves` maps each fused op's PlanTree NodeId to its produced rep (which the
/// compress driver moves onto `tree.nodes[nodeid].rep`).
///
/// `raw_passthrough_leaves` holds entries for synthesised Raw passthrough leaves
/// that have no PlanTree op of their own.  Each entry carries:
///   - `parent_id`   : the parent node's PlanTree NodeId
///   - `channel_name`: the output channel name under which the rep is stored
///                     ("values" for RLE parents, "deltas" for FOR parents)
///   - `rep`         : the codegen_fused_representation holding the raw buffers
///
/// The compress driver parks each rep on
/// `tree.nodes[parent_id].channels[channel_output_path]`.
struct RawPassthroughLeaf {
  NodeId parent_id;
  std::string channel_name;
  std::unique_ptr<compressed_representation> rep;
};

struct fused_leaf_builder {
  std::unordered_map<NodeId, std::unique_ptr<compressed_representation>> leaves;
  std::vector<RawPassthroughLeaf> raw_passthrough_leaves;
};

/// True if `op` is a codegen-fusable operator name
/// (delta / rle / bitpack / for / zigzag).
bool is_codegen_compressor(std::string const& op);

/// Compress a single column using the plan DSL.  Returns nullptr on error.
/// The lower-level building block behind the table-level
/// ``simpatico::compress_with_plan``.
///
/// Runs entirely on ``stream`` (single-stream per column).  Cross-column
/// parallelism is the caller's concern: fan one column per worker thread,
/// each on its own stream.  Intermediate device buffers are released
/// eagerly as the tree walk consumes them.
std::unique_ptr<PlanTree> compress_column(cudf::column_view input,
                                          std::string_view plan_dsl,
                                          ::cuda::stream_ref stream,
                                          ::cuda::mr::device_resource_ref mr,
                                          std::string* error_out);

/// The plan tree compress_column builds for @p column under ``input -> identity``, adopting the
/// column's buffers instead of copying them when its shape allows, which leaves @p column null.
/// Otherwise the buffers are copied and @p column is left as it was. Either way the null mask is
/// copied. Returns nullptr on error.
std::unique_ptr<PlanTree> store_owned_column(std::unique_ptr<cudf::column>& column,
                                             ::cuda::stream_ref stream,
                                             ::cuda::mr::device_resource_ref mr,
                                             std::string* error_out);

/// Compress a single column with ONE operator and return the resulting
/// ``compressed_representation``.  A thin wrapper for the BFS explorer:
///
/// * Non-fused (identity, dictionary, alp, ans, snappy, lz4, …): delegates
///   to ``make_compressor(op_name)->compress()``.
/// * Fused (delta / rle / bitpack / for / zigzag): builds a single-node
///   PlanTree and invokes ``encode_fused_subtree``.
///
/// Returns nullptr and sets ``*error_out`` on failure.  The caller can then
/// use ``compressed_representation::named_channels()`` for BFS child outputs
/// and ``compressed_representation::compressed_size_bytes()`` for scoring.
std::unique_ptr<compressed_representation> compress_single_op(std::string const& op_name,
                                                              cudf::column_view input,
                                                              ::cuda::stream_ref stream,
                                                              ::cuda::mr::device_resource_ref mr,
                                                              std::string* error_out);

/// Per-column decode-time row selection
/// (`enable_fused_scan_filter`). Built by the wave-2 orchestrator in
/// table decode orchestration AFTER the combine + CNT wave fixed the
/// survivor count; never active on the default path (gate off ⇒ callers pass
/// nullptr and behavior is byte-identical).
struct decode_selection {
  /// Combined AND-of-all-conjuncts scan mask; CNT already ran. Opaque to the
  /// decode driver — only forwarded to the masked JIT launch as kernel
  /// arguments (see codegen/selection/selection.hpp).
  sirius::codegen::selection_mask const* mask = nullptr;
  /// Survivor row count (popcount of @c mask); >= 0 once the CNT wave ran.
  std::int64_t survivor_count = -1;
  /// INT32 survivor row indices, size == @c survivor_count. Built ONCE per
  /// batch by the selection wave's mask→indices kernel and shared by every
  /// column that needs them. Read on the @c full route and by the index walk.
  cudf::column_view survivor_indices{};
  /// How this column produces its compacted output. One value, so the modes
  /// cannot contradict each other and a plan that supports none of them simply
  /// takes @c full. The @c full route is legal on any decodable plan; compacted
  /// routes must match @c probe_column(tree).compact_route. A mismatch is
  /// refused, never silently decoded full width.
  ///
  /// @c str_split has NO generic in-walk fallback (compacted offsets cannot
  /// feed the ordinary str_split reconstruct): if its dedicated route declines,
  /// the call reports an error without retrying partially submitted decoding.
  sirius::codegen::decode_route route = sirius::codegen::decode_route::full;
  /// Walk the survivor index list instead of the mask bits — the cheaper
  /// enumeration once few rows survive. Only meaningful for
  /// @c decode_route::bitpack_mask; delta roots IGNORE it (the index walk
  /// rejects them at render) and a dictionary codes region is unaffected. The
  /// orchestrator supplies @c survivor_indices; absent/size-mismatched maps use
  /// the mask walk. An index map that is used must be nonnullable INT32 data.
  bool enumerate_by_index = false;
  /// Query-local decision tracing, passed through the decode session to launchers.
  bool diagnostics = false;
  /// A selection that arrived AFTER the scan — post-join survivor rows, bucketed
  /// per chunk (codegen/selection/chunk_row_set.hpp). Mutually exclusive with
  /// @c mask in practice: a late selection has no mask to have been balloted
  /// from, which is the whole reason this form exists, so @c survivor_count must
  /// be set from the row set and the mask may be null.
  ///
  /// Only @c decode_route::bitpack_mask is served this way. The other routes
  /// read the mask directly (str_split reconstruct, dictionary gather) or need
  /// the survivor index list (@c full), and are refused rather than silently
  /// decoded full width — the same footing the index walk was introduced on.
  sirius::codegen::chunk_row_set const* rows = nullptr;
  /// Wider type the consumer will restore this column to (e.g. DECIMAL64 for a DECIMAL32-stored
  /// column). A bitpack-rooted compacted decode then writes that type directly instead of the
  /// stored type, saving the caller's separate widening cast. Ignored unless it is a same-family,
  /// same-scale widening of the decoded type.
  std::optional<cudf::data_type> output_type;
  /// The caller compacts the column's stripped validity itself, against this
  /// same selection. Off by default, which refuses a nullable column outright:
  /// the stored bitmask spans the whole chunk and a compacted output does not,
  /// so anything that returns one against the other silently misaligns validity
  /// with values.
  bool caller_reattaches_validity = false;

  [[nodiscard]] bool active() const noexcept
  {
    return (mask != nullptr || rows != nullptr) && survivor_count >= 0;
  }
  /// Any compacted route: the result column must be survivor-sized.
  [[nodiscard]] bool compacted() const noexcept
  {
    return sirius::codegen::route_decodes_compacted(route);
  }
};

/// Decompress a plan tree produced by compress_column. DecodeWalk performs a
/// single reverse walk: each codegen-fused subtree root is inverted by one
/// fused decode launch and every other step by its rep's
/// own decompress(). Runs entirely on ``stream`` and returns only after completion.
/// Host validation failures return nullptr with @p error_out set. Execution failures
/// attempt to complete submitted work and then propagate the original exception.
/// @param pred  Optional set-membership directive. When non-null and active the
///              result is a BOOL8 column of the same row count carrying
///              `value ∈ pred->equals_any` instead of the reconstructed column
///              (see @c decode_predicate). A dictionary-rooted tree resolves it
///              against the key set and never gathers the chars; every other
///              shape decodes normally and compares afterwards, which is correct
///              but no cheaper — gate on @c column_decode_caps::can_answer_equality.
/// @param sel   Optional decode-time row selection (see
///              @c decode_selection). When non-null and active the result holds
///              only the mask's survivor rows: a compacted route decodes
///              compacted in-kernel, @c full decodes full width and is
///              gathered. Composition with @p pred (a survivor-sized BOOL8 at a
///              mask-source slot): allowed for @c dict_codes (the predicate is
///              answered over the compacted codes) and for @c full (full-width
///              BOOL8, then the survivor gather); refused for the write-skipping
///              routes, which never materialize the value to compare. The
///              result is then BOOL8[survivor_count] — enforced by a belt.
///              Non-null columns are required — a null-masked decode fails
///              loudly (never corrupts).
std::unique_ptr<cudf::column> decompress_column(PlanTree const& tree,
                                                ::cuda::stream_ref stream,
                                                ::cuda::mr::device_resource_ref mr,
                                                std::string* error_out,
                                                decode_predicate const* pred = nullptr,
                                                decode_selection const* sel  = nullptr);

/// Most bytes (offsets plus chars) the keys of a DICTIONARY32 output may take. A chunk whose
/// dictionary is larger decodes to its strings instead: every later copy of a dictionary column,
/// by a gather, a mask, or a split, copies its keys whole.
inline constexpr std::size_t dictionary_output_max_keys_bytes = std::size_t{512} * 1024;

/// The bytes allocated to the STRING keys of DICTIONARY32 @p dictionary, known on the host without
/// waiting on a stream; zero for one without a keys child, as a zero-row dictionary may be.
std::size_t dictionary_keys_bytes(cudf::column const& dictionary);

/// What one plan can do for a decode beyond reconstructing its column.
///
/// One probe, so a capability and the route that implements it cannot drift
/// apart: @c compact_route == @c full IS "cannot decode compacted", and only a
/// bitpack root can evaluate a predicate while decoding, which is exactly
/// @c bitpack_mask.
struct column_decode_caps {
  /// The route this plan's shape takes under a selection mask:
  ///   bitpack_mask — a `bitpack` root (mask_consume on the root region),
  ///   delta_mask   — a delta->bitpack root (the same launcher renders it),
  ///   dict_codes   — a non-null `dictionary` root whose `indices` channel is
  ///                  bitpack-compressed: the codes decode under the mask and
  ///                  only the surviving keys are gathered — the biggest win
  ///                  for dictionary string payloads, whose chars gather scales
  ///                  linearly with selectivity,
  ///   str_split    — a non-null `str_split` root whose `chars` channel is
  ///                  TERMINAL (raw/identity — entropy-coded chars cannot be
  ///                  byte-gathered without a full decompress) and whose
  ///                  `offsets` channel is a plain bitpack child. Deeper
  ///                  offsets chains (e.g. delta->rle->bitpack) and
  ///                  widened (>2 GB, non-UINT8) chars stay `full` — widen only
  ///                  in lockstep with the renderer's masked
  ///                  offsets-reconstruction coverage,
  ///   full         — everything else: decode full width, then gather.
  /// Validity (a non-empty PlanTree::validity) does not change the route: a
  /// selection over a nullable column decodes the null-free values and needs
  /// @c decode_selection::caller_reattaches_validity.
  sirius::codegen::decode_route compact_route = sirius::codegen::decode_route::full;

  /// The plan resolves a set-membership predicate WITHOUT materialising the
  /// column — its root value is produced by a `dictionary` node, so the
  /// predicate is answered against the keys, or by a `str_split` whose chars are
  /// an `onpair_strings` leaf, so it is answered by comparing codes. Pushing a
  /// predicate into any other plan is correct but pointless: it only moves the
  /// comparison.
  bool can_answer_equality = false;

  /// The bytes of the keys of the `dictionary` value root, when the compress walk recorded them;
  /// see PlanNode::dictionary_keys_bytes.
  std::optional<std::size_t> dictionary_keys_bytes;
  /// The distinct values of the `dictionary` value root, when the compress walk recorded them;
  /// see PlanNode::dictionary_key_count.
  std::optional<std::size_t> dictionary_key_count;

  /// The root decodes into a lane of at most 64 bits. The range ballot compares in int64, so a
  /// wider lane (DECIMAL128) can decode compacted but cannot ballot a range.
  bool range_comparable_lane = true;

  /// The plan can ballot its rows into selection-mask words, which the render
  /// supports for bitpack roots of at most 64 bits only.
  [[nodiscard]] bool can_produce_mask() const noexcept
  {
    return compact_route == sirius::codegen::decode_route::bitpack_mask && range_comparable_lane;
  }
};

/// Probe @p tree once for everything a decode needs to know about it.
column_decode_caps probe_column(PlanTree const& tree);

/// A column whose plan a reader can decode as it reads each row, as Meld's units do: what the
/// reader binds in place of the decoded column.
struct fused_column_encoding {
  /// The text of the `codec.scheme` that decodes it (codegen/bridge/meld_backend.hpp). Its element
  /// type is @c type's storage, a float's being the integer of its width.
  std::string scheme;
  /// The type the plan decodes to.
  cudf::data_type type{};
  std::int64_t num_rows = 0;
  struct buffer {
    void const* data  = nullptr;
    std::size_t bytes = 0;
  };
  /// Device buffers, one per channel in the order the scheme binds them.
  std::vector<buffer> channels;
  /// The rows' validity bitmask; absent when no row is NULL.
  buffer validity;
  std::int64_t null_count = 0;
};

/// The encoding of @p tree's column, or nothing unless its value is one fused region of the codecs
/// Meld decodes (bitpack, FOR, zigzag, raw) with every channel stored as it is, each bitpack with
/// the word offsets its rep keeps, of a signed integer or float type, and not all NULL. Every
/// buffer is the plan tree's, which must outlive every read.
std::optional<fused_column_encoding> fused_encoding_of(PlanTree const& tree,
                                                       ::cuda::stream_ref stream);

/// Wave 1: decode @p tree's root bitpack region fused with the inclusive
/// decoded-domain range @p pred, writing selection-mask words into
/// @p mask_words — NO column output is allocated or written. @p mask_words
/// must hold ``selection_mask::AllocWordsFor(num_rows)`` words; every word of
/// every covered chunk is written (out-of-range lanes ballot to 0, so tail
/// bits are zero by construction). A null row ballots 0. Returns false + @p error_out when the plan
/// or destination fails host validation. Returns true only after mask writes complete.
/// Execution failures throw; mask contents must not be used after a failed call.
bool decompress_column_selection_mask(PlanTree const& tree,
                                      sirius::codegen::range_predicate pred,
                                      std::uint32_t* mask_words,
                                      ::cuda::stream_ref stream,
                                      ::cuda::mr::device_resource_ref mr,
                                      std::string* error_out);

/// Reconstruct a compressed_representation from named output columns: validate the names, arity,
/// and types for the compressor name (or the ``bitextract_<spec>`` prefix) and adopt the columns.
/// ``meta`` carries per-node decode metadata (e.g. ``leaf_meta::ans`` / ``leaf_meta::bitcomp`` with
/// ``uncompressed_size`` and ``original_type_id``) that cannot be recovered from the channel
/// buffers alone. A dictionary measures and publishes its key width before returning, waiting for
/// @p stream. Used when loading stored representations; the decoder rebuilds representations with
/// reconstruct_decode_representation (`decode/decode_session.hpp`), which shares this validation.
/// Returns nullptr with @p error_out set when the channels do not describe the compressor.
std::unique_ptr<compressed_representation> reconstruct_representation(
  std::string const& compressor_name,
  std::vector<std::string> const& output_names,
  std::vector<std::unique_ptr<cudf::column>> outputs,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr,
  std::string* error_out,
  leaf_meta_v const& meta = leaf_meta::none{});

}  // namespace simpatico
