//! Convert a resolved StarRocks FILES() fragment using the public libSirius builder.
use sirius::{Comparison, DataType, Expression, Field, Plan, PlanError, PlanNode, Schema};
use starrocks_thrift::data_sinks::{TDataSinkType, TResultSinkType};
use starrocks_thrift::exprs::{TExpr, TExprNode, TExprNodeType};
use starrocks_thrift::internal_service::{TExecPlanFragmentParams, TScanRangeParams};
use starrocks_thrift::opcodes::TExprOpcode;
use starrocks_thrift::plan_nodes::{TPlanNode, TPlanNodeType};
use starrocks_thrift::planner::TPlanFragment;
use starrocks_thrift::types::{TPrimitiveType, TTypeDesc};

use crate::descriptor_table::{DescriptorTable, SlotKey};
use crate::error::{Result as TranslationResult, TranslateError};
use crate::row_layout::RowLayout;
use crate::scan_paths::{ScanFile, ScanFilePaths};
use crate::type_mapper::scalar_primitive;

/// Conversion can fail when interpreting the assignment or constructing the public plan.
#[derive(Debug, thiserror::Error)]
pub enum NativePlanError {
    /// Invalid or unsupported StarRocks fragment.
    #[error(transparent)]
    Fragment(#[from] TranslateError),
    /// Error returned by the libSirius plan builder.
    #[error(transparent)]
    Builder(#[from] PlanError),
}

type Result<T> = std::result::Result<T, NativePlanError>;
type NativeDescriptors = DescriptorTable<(DataType, bool)>;

/// Construct a scan/filter plan for one complete, local Parquet file. The caller must
/// resolve cached descriptors and merge batch parameters before calling this function.
/// Construction does not open the file or require a context or GPU.
pub fn build_sirius_plan(params: &TExecPlanFragmentParams) -> Result<Plan> {
    let fragment = params
        .fragment
        .as_ref()
        .ok_or_else(|| TranslateError::malformed("missing fragment"))?;
    check_result_sink(fragment)?;
    let nodes = &fragment
        .plan
        .as_ref()
        .ok_or_else(|| TranslateError::malformed("missing plan"))?
        .nodes;
    let (scan, tuple_id) = scan_leaf(nodes)?;
    let raw = params
        .desc_tbl
        .as_ref()
        .ok_or_else(|| TranslateError::malformed("missing resolved descriptor table"))?;
    let desc = DescriptorTable::from_thrift(raw, |ty, nullable| Ok((data_type(ty)?, nullable)))?;
    let layout = RowLayout::from_tuples(&desc, &[tuple_id])?;
    let mut root = parquet_scan(params, scan, tuple_id, &desc)?;
    for node in nodes.iter().rev() {
        check_filter_node(node, tuple_id)?;
        for conjunct in node.conjuncts.iter().flatten() {
            // Each column reference must be scoped to its immediate input in the builder.
            root = root.filter(&expression(conjunct, &root, &layout)?)?;
        }
    }
    check_output(fragment.output_exprs.as_deref(), &layout, &root.schema())?;
    Ok(Plan::from_root(&root)?)
}

fn check_result_sink(fragment: &TPlanFragment) -> TranslationResult<()> {
    let sink = fragment
        .output_sink
        .as_ref()
        .ok_or_else(|| TranslateError::malformed("missing output sink"))?;
    if sink.type_ != TDataSinkType::RESULT_SINK
        || sink.result_sink.as_ref().is_some_and(|result| {
            !matches!(result.type_, None | Some(TResultSinkType::MYSQL_PROTOCAL))
                || result.is_binary_row == Some(true)
        })
    {
        return Err(TranslateError::malformed(
            "native plans require a MySQL text result sink",
        ));
    }
    Ok(())
}

fn scan_leaf(nodes: &[TPlanNode]) -> TranslationResult<(&TPlanNode, i32)> {
    // Thrift lists nodes in preorder. The supported tree is a chain of SELECT nodes over a scan.
    let (scan, filters) = nodes
        .split_last()
        .ok_or_else(|| TranslateError::malformed("empty plan"))?;
    if scan.node_type != TPlanNodeType::FILE_SCAN_NODE || scan.num_children != 0 {
        return Err(unsupported(scan, "expected a leaf FILE_SCAN_NODE"));
    }
    let file = scan
        .file_scan_node
        .as_ref()
        .ok_or_else(|| TranslateError::malformed("missing FILE_SCAN_NODE payload"))?;
    if file.partition_exprs.as_ref().is_some_and(|v| !v.is_empty())
        || file.partition_infos.as_ref().is_some_and(|v| !v.is_empty())
    {
        return Err(unsupported(scan, "partitioned file scans are unsupported"));
    }
    for node in filters {
        if node.node_type != TPlanNodeType::SELECT_NODE || node.num_children != 1 {
            return Err(unsupported(
                node,
                "only unary filters over the scan are supported",
            ));
        }
    }
    Ok((scan, file.tuple_id))
}

fn parquet_scan(
    params: &TExecPlanFragmentParams,
    scan: &TPlanNode,
    tuple_id: i32,
    desc: &NativeDescriptors,
) -> Result<PlanNode> {
    let ids = desc.materialized_slot_ids(tuple_id)?;
    let fields = ids
        .iter()
        .map(|id| {
            let slot = desc.slot(tuple_id, *id)?;
            let (data_type, nullable) = slot
                .slot_type
                .ok_or_else(|| TranslateError::descriptor("missing scan column type"))?;
            Ok(Field {
                name: &slot.col_name,
                data_type,
                nullable,
            })
        })
        .collect::<TranslationResult<Vec<_>>>()?;
    let schema = Schema::new(&fields)?;
    let paths = ScanFilePaths::from_fragment_checked(params, desc, |id, ranges| {
        if id != scan.node_id && !ranges.is_empty() {
            return Err(TranslateError::malformed(format!(
                "unexpected scan assignment for node {id}"
            )));
        }
        check_assignment(ranges, desc, tuple_id, &ids)
    })?;
    let [ScanFile { path, range: None }] = paths.for_node(scan.node_id) else {
        return Err(unsupported(
            scan,
            "expected one complete local Parquet file; partial or multi-file scans are unsupported",
        )
        .into());
    };
    Ok(PlanNode::scan_parquet(local_path(path)?, &schema)?)
}

fn check_filter_node(node: &TPlanNode, tuple_id: i32) -> TranslationResult<()> {
    if node.limit != -1 {
        return Err(unsupported(node, "row limit is unsupported"));
    }
    if node.row_tuples != [tuple_id] || node.nullable_tuples != [false] {
        return Err(unsupported(node, "expected the scan's row tuple"));
    }
    if node
        .common
        .as_ref()
        .and_then(|common| common.heavy_exprs.as_ref())
        .is_some_and(|exprs| !exprs.is_empty())
        || node
            .select_node
            .as_ref()
            .and_then(|select| select.common_slot_map.as_ref())
            .is_some_and(|slots| !slots.is_empty())
    {
        return Err(unsupported(node, "computed slots are unsupported"));
    }
    if node
        .filter_null_value_columns
        .as_ref()
        .is_some_and(|cols| !cols.is_empty())
        || node
            .probe_runtime_filters
            .as_ref()
            .is_some_and(|filters| !filters.is_empty())
    {
        return Err(unsupported(
            node,
            "null-column and runtime filters are unsupported",
        ));
    }
    Ok(())
}

fn check_output(output: Option<&[TExpr]>, layout: &RowLayout, schema: &Schema) -> Result<()> {
    if let Some(output) = output {
        if output.len() != layout.len() {
            return Err(
                TranslateError::malformed("output projection changes the scan width").into(),
            );
        }
        for (index, expr) in output.iter().enumerate() {
            let [slot] = expr.nodes.as_slice() else {
                return Err(
                    TranslateError::malformed("computed output projection is unsupported").into(),
                );
            };
            if slot_index(slot, layout)? != index
                || data_type(&slot.type_)? != schema.field(index)?.data_type
            {
                return Err(TranslateError::malformed(
                    "output must preserve scan column order and types",
                )
                .into());
            }
        }
    }
    Ok(())
}

fn unsupported(node: &TPlanNode, reason: &'static str) -> TranslateError {
    TranslateError::UnsupportedPlanNode {
        node_id: node.node_id,
        node_type: node.node_type,
        reason,
    }
}

// ScanFilePaths already checks direct FILES_QUERY access, format, local authority,
// passthrough expressions, file size, overlaps and complete coverage. Verify that
// this particular scan also preserves the file column order and types.
fn check_assignment(
    ranges: &[TScanRangeParams],
    desc: &NativeDescriptors,
    tuple: i32,
    ids: &[i32],
) -> TranslationResult<()> {
    for range in ranges.iter().filter(|range| range.empty != Some(true)) {
        let broker = range
            .scan_range
            .broker_scan_range
            .as_ref()
            .ok_or_else(|| TranslateError::malformed("expected a FILES() broker scan range"))?;
        let mapping = &broker.params;
        if mapping.dest_tuple_id != tuple
            || mapping.src_slot_ids.len() != ids.len()
            || broker.ranges.iter().any(|file| {
                file.num_of_columns_from_file
                    .is_some_and(|count| usize::try_from(count).ok() != Some(ids.len()))
            })
        {
            return Err(TranslateError::malformed(
                "file assignment does not match the scan tuple and column count",
            ));
        }
        for (dest, src) in ids.iter().zip(&mapping.src_slot_ids) {
            let dest_slot = desc.slot(tuple, *dest)?;
            let src_slot = desc.slot(mapping.src_tuple_id, *src)?;
            if let Some(exprs) = &mapping.expr_of_dest_slot {
                let bound = exprs
                    .get(dest)
                    .and_then(|expr| match expr.nodes.as_slice() {
                        [node]
                            if node.node_type == TExprNodeType::SLOT_REF
                                && node.num_children == 0 =>
                        {
                            node.slot_ref.as_ref()
                        }
                        _ => None,
                    });
                if !bound.is_some_and(|slot| {
                    slot.tuple_id == mapping.src_tuple_id && slot.slot_id == *src
                }) {
                    return Err(TranslateError::malformed(
                        "scan column must directly reference its assigned file slot",
                    ));
                }
            }
            if mapping
                .dest_sid_to_src_sid_without_trans
                .as_ref()
                .and_then(|slots| slots.get(dest))
                .is_some_and(|id| id != src)
            {
                return Err(TranslateError::malformed(
                    "scan passthrough mapping disagrees with the assigned file slot",
                ));
            }
            if dest_slot.col_name != src_slot.col_name
                || dest_slot.slot_type.map(|v| v.0) != src_slot.slot_type.map(|v| v.0)
            {
                return Err(TranslateError::malformed(
                    "scan column mapping changes the file column order or type",
                ));
            }
        }
    }
    Ok(())
}

/// Strip the validated local file scheme before passing native path bytes to libSirius.
fn local_path(path: &str) -> TranslationResult<&str> {
    if let Some((scheme, rest)) = path.split_once(':')
        && scheme.eq_ignore_ascii_case("file")
    {
        let path = match rest.strip_prefix("//") {
            Some(authority_and_path) => authority_and_path
                .find('/')
                .map(|i| &authority_and_path[i..]),
            None => Some(rest),
        };
        return path
            .filter(|p| p.starts_with('/'))
            .ok_or_else(|| TranslateError::malformed("file URI must have an absolute path"));
    }
    Ok(path)
}

fn data_type(ty: &TTypeDesc) -> TranslationResult<DataType> {
    match scalar_primitive(ty)? {
        TPrimitiveType::BIGINT => Ok(DataType::Int64),
        TPrimitiveType::BOOLEAN => Ok(DataType::Boolean),
        primitive => Err(TranslateError::UnsupportedType {
            primitive: Some(primitive),
            node_type: None,
            reason: "native plans support only BIGINT and BOOLEAN",
        }),
    }
}

fn slot_index(node: &TExprNode, layout: &RowLayout) -> TranslationResult<usize> {
    if node.node_type != TExprNodeType::SLOT_REF || node.num_children != 0 {
        return Err(TranslateError::UnsupportedExpression {
            node_type: node.node_type,
            reason: "expected a direct column reference",
        });
    }
    let slot = node
        .slot_ref
        .as_ref()
        .ok_or_else(|| TranslateError::malformed("missing slot reference"))?;
    layout.resolve(SlotKey::new(slot.tuple_id, slot.slot_id))
}

fn expression(expr: &TExpr, input: &PlanNode, layout: &RowLayout) -> Result<Expression> {
    // The FE sends preorder. Reading backwards builds children first without recursion.
    let mut operands: Vec<Expression> = Vec::new();
    for node in expr.nodes.iter().rev() {
        if node.is_index_only_filter == Some(true) {
            return Err(TranslateError::UnsupportedExpression {
                node_type: node.node_type,
                reason: "index-only predicates cannot be evaluated as row filters",
            }
            .into());
        }
        let missing = || TranslateError::malformed("predicate is missing an operand or literal");
        let value = match (node.node_type, node.num_children) {
            (TExprNodeType::SLOT_REF, 0) => input.column(slot_index(node, layout)?)?,
            (TExprNodeType::BOOL_LITERAL, 0) => {
                Expression::literal_boolean(node.bool_literal.as_ref().ok_or_else(missing)?.value)?
            }
            (TExprNodeType::INT_LITERAL, 0) => {
                Expression::literal_int64(node.int_literal.as_ref().ok_or_else(missing)?.value)?
            }
            (TExprNodeType::BINARY_PRED, 2) => {
                let op = match node.opcode {
                    Some(TExprOpcode::EQ) => Comparison::Equal,
                    Some(TExprOpcode::NE) => Comparison::NotEqual,
                    Some(TExprOpcode::LT) => Comparison::Less,
                    Some(TExprOpcode::LE) => Comparison::LessEqual,
                    Some(TExprOpcode::GT) => Comparison::Greater,
                    Some(TExprOpcode::GE) => Comparison::GreaterEqual,
                    _ => {
                        return Err(TranslateError::UnsupportedExpression {
                            node_type: node.node_type,
                            reason: "unsupported comparison opcode",
                        }
                        .into());
                    }
                };
                let left = operands.pop().ok_or_else(missing)?;
                let right = operands.pop().ok_or_else(missing)?;
                left.compare(op, &right)?
            }
            _ => {
                return Err(TranslateError::UnsupportedExpression {
                    node_type: node.node_type,
                    reason: "unsupported native expression or arity",
                }
                .into());
            }
        };
        if value.data_type() != data_type(&node.type_)? {
            return Err(TranslateError::malformed(
                "expression type differs from its declared StarRocks type",
            )
            .into());
        }
        operands.push(value);
    }
    if operands.len() != 1 {
        return Err(TranslateError::malformed("expected one predicate expression").into());
    }
    Ok(operands.pop().unwrap())
}
