#pragma once

#include "codegen/bridge/fused_tree_build.hpp"
#include "codegen/jit/fused_tree.hpp"
#include "codegen/plan/plan_interpreter.hpp"
#include "codegen/plan/plan_tree.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <cuda/stream>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace simpatico {

class decode_frame;

struct CodegenHead {
  std::shared_ptr<codegen::jit::FusedTree> tree;
  // PlanTree node ids covered by the fused region (non-raw-passthrough only),
  // in DFS-preorder. Lets the compress walk mark them done and find the
  // region's boundary outputs (child edges leaving the covered set).
  std::vector<NodeId> covered_nodes;
  // Full DFS-preorder origins (index == jit node_id), including synthesised Raw
  // passthrough leaves. Used by launch_encode_fused_tree to key reps by NodeId.
  std::vector<FusedNodeOrigin> preorder;
};

/// JIT-encode the maximal {delta,rle,bitpack,FOR,zigzag} subtree rooted at
/// PlanTree node ``start_node`` from a contiguous int32/int64 column. Extracts
/// the fusable region, then writes its reps into ``builder`` (NodeId-keyed in
/// builder.leaves; raw passthrough reps in builder.raw_passthrough_leaves);
/// entropy tails on the region's boundary outputs are scheduled by the caller's
/// compress walk. Returns false without setting ``error_out`` when ``start_node``
/// roots no fusable region (caller runs the generic path), true on success. If
/// ``head_out`` is non-null it receives the extracted CodegenHead so the caller
/// can inspect covered_nodes.
///
bool encode_fused_subtree(PlanTree const& tree,
                          NodeId start_node,
                          cudf::column_view input_col,
                          ::cuda::stream_ref stream,
                          rmm::device_async_resource_ref mr,
                          fused_leaf_builder& builder,
                          std::string* error_out,
                          CodegenHead* head_out = nullptr);

/// Launch an already-built encode head for ``input_col`` and assemble its
/// compressed leaves in ``builder``.
bool launch_encode_fused_tree(CodegenHead const& head,
                              cudf::column_view const& input_col,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref const& mr,
                              fused_leaf_builder& builder,
                              std::string* error_out);

/// Launch an already-prepared fused decode tree. ``labeled`` must contain all persisted buffers;
/// decode-only scratch is allocated and released on the frame's stream, and the frame keeps the
/// kernel loaded through session completion. Inputs and output must either be released in the
/// frame's stream order or remain borrowed through that completion. Errors propagate; this function
/// never completes the stream.
void launch_decode_fused_tree(codegen::jit::FusedTree const& tree,
                              codegen::jit::LabeledBuffers const& labeled,
                              char const* dtype,
                              std::int64_t num_rows,
                              void* out,
                              decode_frame& frame);

/// A bitpack node's `bp_offsets`, which decoders read its packed words through: `num_chunks + 1`
/// int32 word offsets of its chunks, from its `chunk_count` and `chunk_bits`, written on `stream`.
rmm::device_buffer bitpack_word_offsets(void const* chunk_count,
                                        void const* chunk_bits,
                                        std::int32_t num_chunks,
                                        ::cuda::stream_ref stream,
                                        rmm::device_async_resource_ref mr);

}  // namespace simpatico
