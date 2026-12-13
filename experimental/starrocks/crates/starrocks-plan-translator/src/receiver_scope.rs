//! Tuple ownership for a receipt-qualified, scanless gather receiver. The ordinary
//! translator does not need this proof; it already mapped the complete descriptor table.

use std::collections::HashSet;

use starrocks_thrift::data_sinks::{TDataSink, TDataSinkType, TResultSinkType};
use starrocks_thrift::exprs::{TExpr, TExprNode, TExprNodeType};
use starrocks_thrift::internal_service::TExecPlanFragmentParams;
use starrocks_thrift::partitions::TPartitionType;
use starrocks_thrift::plan_nodes::{TPlanNode, TPlanNodeType};

use crate::agg_phase::{self, AggPhase};
use crate::lake_translate::holds;

/// Returns `None` if any payload can read a tuple we have not accounted for.
pub(super) fn used_tuples(params: &TExecPlanFragmentParams) -> Option<HashSet<i32>> {
    let fragment = params.fragment.as_ref()?;
    let plan = fragment.plan.as_ref()?;
    let exec = params.params.as_ref()?;
    let partition = &fragment.partition;
    if !mysql_result_only(fragment.output_sink.as_ref()?)
        || partition.type_ != TPartitionType::UNPARTITIONED
        || holds(&partition.partition_exprs)
        || holds(&partition.partition_infos)
        || holds(&partition.bucket_properties)
        || holds(&fragment.query_global_dicts)
        || holds(&fragment.load_global_dicts)
        || fragment
            .query_global_dict_exprs
            .as_ref()
            .is_some_and(|m| !m.is_empty())
        || fragment.cache_param.is_some()
        || fragment.group_execution_param.is_some()
        || exec.runtime_filter_params.is_some()
        || !exec.per_node_scan_ranges.is_empty()
        || exec
            .node_to_per_driver_seq_scan_ranges
            .as_ref()
            .is_some_and(|m| !m.is_empty())
        || !(1..=3).contains(&plan.nodes.len())
    {
        return None;
    }

    // Walk leaf first: one exchange, optionally a merge aggregate, optionally a final
    // projection. Check the payload as well as the tag: Thrift does not encode a union.
    let mut used = HashSet::new();
    let mut ids = HashSet::new();
    for (i, node) in plan.nodes.iter().rev().enumerate() {
        if !plain_node(node) || !ids.insert(node.node_id) || node.row_tuples.is_empty() {
            return None;
        }
        used.extend(&node.row_tuples);
        collect_exprs(&mut used, node.conjuncts.iter().flatten())?;
        match (
            node.node_type,
            node.num_children,
            &node.exchange_node,
            &node.agg_node,
            &node.project_node,
        ) {
            (TPlanNodeType::EXCHANGE_NODE, 0, Some(exchange), None, None) if i == 0 => {
                if exchange.input_row_tuples.is_empty() {
                    return None;
                }
                // Gather qualification has already ruled out sort_info and partitioned inputs.
                used.extend(&exchange.input_row_tuples);
            }
            (TPlanNodeType::AGGREGATION_NODE, 1, None, Some(agg), None) if i == 1 => {
                if agg_phase::classify(node.node_id, node.node_type, agg).ok()? != AggPhase::Merge
                    || agg.intermediate_tuple_id != agg.output_tuple_id
                    || holds(&agg.build_runtime_filters)
                    || holds(&agg.group_by_min_max)
                {
                    return None;
                }
                for measure in &agg.aggregate_functions {
                    let call = measure.nodes.first()?.fn_.as_ref()?;
                    if call.name.function_name != "sum"
                        || call
                            .aggregate_fn
                            .as_ref()
                            .is_some_and(|f| f.is_distinct == Some(true))
                    {
                        return None;
                    }
                }
                used.extend([agg.intermediate_tuple_id, agg.output_tuple_id]);
                collect_exprs(
                    &mut used,
                    agg.grouping_exprs
                        .iter()
                        .flatten()
                        .chain(&agg.aggregate_functions)
                        .chain(agg.intermediate_aggr_exprs.iter().flatten()),
                )?;
            }
            (TPlanNodeType::PROJECT_NODE, 1, None, None, Some(project))
                if i > 0 && i + 1 == plan.nodes.len() =>
            {
                collect_exprs(
                    &mut used,
                    project
                        .slot_map
                        .as_ref()?
                        .values()
                        .chain(project.common_slot_map.iter().flat_map(|m| m.values())),
                )?;
            }
            _ => return None,
        }
    }
    collect_exprs(&mut used, fragment.output_exprs.iter().flatten())?;
    Some(used)
}

fn collect_exprs<'a>(
    used: &mut HashSet<i32>,
    exprs: impl Iterator<Item = &'a TExpr>,
) -> Option<()> {
    for expr in exprs {
        // The wire is preorder. A missing child (even in a non-output expression) leaves
        // its tuple use unknown; an extra root is not part of this expression either.
        let mut pending = 1usize;
        for node in &expr.nodes {
            pending = pending
                .checked_sub(1)?
                .checked_add(usize::try_from(node.num_children).ok()?)?;
            collect_node(used, node)?;
        }
        if pending != 0 {
            return None;
        }
    }
    Some(())
}

fn collect_node(used: &mut HashSet<i32>, node: &TExprNode) -> Option<()> {
    if node.tuple_is_null_pred.is_some()
        || node.vslot_ref.is_some()
        || node.output_column.is_some()
        || node.dict_query_expr.is_some()
        || node.dictionary_get_expr.is_some()
        || node.fn_call_expr.is_some()
    {
        return None;
    }
    match node.node_type {
        TExprNodeType::SLOT_REF => {
            used.insert(node.slot_ref.as_ref()?.tuple_id);
        }
        TExprNodeType::AGG_EXPR
        | TExprNodeType::FUNCTION_CALL
        | TExprNodeType::CLONE_EXPR
        | TExprNodeType::BOOL_LITERAL
        | TExprNodeType::INT_LITERAL
        | TExprNodeType::FLOAT_LITERAL
        | TExprNodeType::STRING_LITERAL
        | TExprNodeType::NULL_LITERAL
        | TExprNodeType::DECIMAL_LITERAL
        | TExprNodeType::DATE_LITERAL
        | TExprNodeType::BINARY_PRED
        | TExprNodeType::COMPOUND_PRED
        | TExprNodeType::CAST_EXPR
        | TExprNodeType::IS_NULL_PRED
        | TExprNodeType::ARITHMETIC_EXPR
        | TExprNodeType::IN_PRED
        | TExprNodeType::CASE_EXPR
            if node.slot_ref.is_none() => {}
        _ => return None,
    }
    Some(())
}

fn mysql_result_only(sink: &TDataSink) -> bool {
    matches!(sink, TDataSink {
        type_: TDataSinkType::RESULT_SINK, result_sink, sink_id: _,
        stream_sink: None, mysql_table_sink: None, export_sink: None, olap_table_sink: None,
        memory_scratch_sink: None, multi_cast_stream_sink: None, schema_table_sink: None,
        iceberg_table_sink: None, hive_table_sink: None, table_function_table_sink: None,
        dictionary_cache_sink: None, multi_olap_table_sinks, split_stream_sink: None,
    } if !holds(multi_olap_table_sinks)
        && result_sink.as_ref().is_none_or(|r| matches!(r.type_, None | Some(TResultSinkType::MYSQL_PROTOCAL))
            && r.is_binary_row != Some(true) && r.file_options.is_none() && r.format.is_none()))
}

// Keep this pattern exhaustive: when the IDL gains a node payload, decide whether it
// carries expressions or tuple IDs before it can accompany a scoped descriptor table.
fn plain_node(node: &TPlanNode) -> bool {
    matches!(node, TPlanNode {
        node_id: _, node_type: _, num_children: _, limit: _, row_tuples: _, nullable_tuples: _,
        conjuncts: _, compact_data: _, resource_profile: _, use_vectorized: _,
        agg_node: _, exchange_node: _, project_node: _, need_create_tuple_columns: None | Some(false),
        common, probe_runtime_filters, local_rf_waiting_set, filter_null_value_columns,
        hash_join_node: None, sort_node: None, merge_node: None, mysql_scan_node: None,
        olap_scan_node: None, file_scan_node: None, schema_scan_node: None, meta_scan_node: None,
        analytic_node: None, union_node: None, es_scan_node: None, repeat_node: None,
        assert_num_rows_node: None, intersect_node: None, except_node: None, merge_join_node: None,
        raw_values_node: None, hdfs_scan_node: None, table_function_node: None, decode_node: None,
        jdbc_scan_node: None, connector_scan_node: None, cross_join_node: None, lake_scan_node: None,
        nestloop_join_node: None, stream_scan_node: None, stream_join_node: None, stream_agg_node: None,
        select_node: None, fetch_node: None, look_up_node: None, cache_stats_scan_node: None,
    } if common.as_ref().and_then(|c| c.heavy_exprs.as_ref()).is_none_or(|m| m.is_empty())
        && !holds(probe_runtime_filters)
        && local_rf_waiting_set.as_ref().is_none_or(|s| s.is_empty())
        && !holds(filter_null_value_columns))
}
