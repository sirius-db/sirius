//! Replay real, resolved FE assignments without creating an engine context.

use sirius::{Comparison, DataType, Expression, Field, Plan, PlanNode, PlanNodeKind, Schema};
use starrocks_plan_translator::{NativePlanError, TranslateError, build_sirius_plan};
use starrocks_thrift::exprs::{TBoolLiteral, TExprNodeType};
use starrocks_thrift::internal_service::TExecPlanFragmentParams;
use starrocks_thrift::opcodes::TExprOpcode;
use starrocks_thrift::plan_nodes::TBrokerScanRange;
use starrocks_thrift::plan_nodes::{TPlanNode, TPlanNodeType};
use thrift::protocol::{TBinaryInputProtocol, TSerializable};

const IDS: &[u8] = include_bytes!("fixtures/1cn-files-filter/scan.bin");
const SCORES: &[u8] = include_bytes!("fixtures/1cn-files-filter/scores.bin");

fn decode(bytes: &[u8]) -> TExecPlanFragmentParams {
    TExecPlanFragmentParams::read_from_in_protocol(&mut TBinaryInputProtocol::new(bytes, true))
        .unwrap()
}

fn nodes(params: &mut TExecPlanFragmentParams) -> &mut Vec<TPlanNode> {
    &mut params
        .fragment
        .as_mut()
        .unwrap()
        .plan
        .as_mut()
        .unwrap()
        .nodes
}

fn broker(params: &mut TExecPlanFragmentParams) -> &mut TBrokerScanRange {
    params
        .params
        .as_mut()
        .unwrap()
        .per_node_scan_ranges
        .get_mut(&0)
        .unwrap()[0]
        .scan_range
        .broker_scan_range
        .as_mut()
        .unwrap()
}

// Compare the builder descriptions to also check predicate operand order without
// coupling the fixture to a specific version of the diagnostic text format.
fn assert_integer_filter(
    plan: &Plan,
    schema: &Schema,
    path: &str,
    index: usize,
    op: Comparison,
    literal: i64,
) {
    let scan = PlanNode::scan_parquet(path, schema).unwrap();
    let pred = scan
        .column(index)
        .unwrap()
        .compare(op, &Expression::literal_int64(literal).unwrap())
        .unwrap();
    let expected = Plan::from_root(&scan.filter(&pred).unwrap()).unwrap();
    assert_eq!(plan.describe(), expected.describe());
}

#[test]
fn replay_fe_scan_and_filter() {
    let plan = build_sirius_plan(&decode(IDS)).unwrap();
    let root = plan.root();
    assert_eq!(root.kind(), PlanNodeKind::Filter);
    assert_eq!(root.input().unwrap().kind(), PlanNodeKind::ParquetScan);
    let schema = root.schema();
    assert_eq!(schema.field_count(), 1);
    assert_eq!(
        schema.field(0).unwrap(),
        Field {
            name: "id",
            data_type: DataType::Int64,
            nullable: true
        }
    );
    assert_integer_filter(
        &plan,
        &schema,
        "/tmp/sirius-2838/ids.parquet",
        0,
        Comparison::Greater,
        10,
    );
}

#[test]
fn replay_different_file_schema_column_and_predicate() {
    let plan = build_sirius_plan(&decode(SCORES)).unwrap();
    let schema = plan.root().schema();
    assert_eq!(schema.field_count(), 2);
    assert_eq!(
        schema.field(0).unwrap(),
        Field {
            name: "active",
            data_type: DataType::Boolean,
            nullable: true
        }
    );
    assert_eq!(
        schema.field(1).unwrap(),
        Field {
            name: "score",
            data_type: DataType::Int64,
            nullable: true
        }
    );
    assert_integer_filter(
        &plan,
        &schema,
        "/tmp/sirius-2838/scores.parquet",
        1,
        Comparison::LessEqual,
        7,
    );
}

#[test]
fn bare_scan_preserves_schema_and_accepts_implicit_full_output() {
    let mut params = decode(SCORES);
    nodes(&mut params)[0].conjuncts = None;
    params.fragment.as_mut().unwrap().output_exprs = None;
    let root = build_sirius_plan(&params).unwrap().root();
    assert_eq!(root.kind(), PlanNodeKind::ParquetScan);
    assert!(root.input().is_none());
    assert_eq!(root.schema().field_count(), 2);
}

#[test]
fn select_over_scan_scopes_each_predicate_to_its_input() {
    let mut params = decode(IDS);
    let mut select = nodes(&mut params)[0].clone();
    select.node_type = TPlanNodeType::SELECT_NODE;
    select.node_id = 1;
    select.num_children = 1;
    select.file_scan_node = None;
    select.conjuncts.as_mut().unwrap()[0].nodes[0].opcode = Some(TExprOpcode::NE);
    nodes(&mut params).insert(0, select);
    let plan = build_sirius_plan(&params).unwrap();
    assert_eq!(plan.root().kind(), PlanNodeKind::Filter);
    assert_eq!(plan.root().input().unwrap().kind(), PlanNodeKind::Filter);
}

#[test]
fn refuses_partial_file_even_when_it_is_the_only_assignment() {
    let mut params = decode(IDS);
    let range = &mut broker(&mut params).ranges[0];
    range.start_offset = 1;
    range.size -= 1;
    assert!(
        build_sirius_plan(&params)
            .unwrap_err()
            .to_string()
            .contains("partial")
    );
}

#[test]
fn refuses_cast_limit_and_changed_output() {
    let mut cast = decode(IDS);
    nodes(&mut cast)[0].conjuncts.as_mut().unwrap()[0].nodes[0].node_type =
        TExprNodeType::CAST_EXPR;
    assert!(
        build_sirius_plan(&cast)
            .unwrap_err()
            .to_string()
            .contains("expression")
    );

    let mut limited = decode(IDS);
    nodes(&mut limited)[0].limit = 5;
    assert!(
        build_sirius_plan(&limited)
            .unwrap_err()
            .to_string()
            .contains("limit")
    );

    let mut reordered = decode(SCORES);
    reordered
        .fragment
        .as_mut()
        .unwrap()
        .output_exprs
        .as_mut()
        .unwrap()
        .swap(0, 1);
    let err = build_sirius_plan(&reordered).unwrap_err();
    assert!(err.is_unsupported());
    assert!(err.to_string().contains("order"));
}

#[test]
fn boolean_column_and_literal_obey_builder_comparison_rules() {
    let mut params = decode(SCORES);
    let active = params
        .fragment
        .as_ref()
        .unwrap()
        .output_exprs
        .as_ref()
        .unwrap()[0]
        .nodes[0]
        .clone();
    let predicate = &mut nodes(&mut params)[0].conjuncts.as_mut().unwrap()[0].nodes;
    let integer_literal = predicate[2].clone();
    predicate[1] = active.clone();
    predicate[2].type_ = active.type_;
    predicate[2].node_type = TExprNodeType::BOOL_LITERAL;
    predicate[2].int_literal = None;
    predicate[2].bool_literal = Some(TBoolLiteral::new(true));
    for op in [TExprOpcode::EQ, TExprOpcode::NE] {
        nodes(&mut params)[0].conjuncts.as_mut().unwrap()[0].nodes[0].opcode = Some(op);
        assert_eq!(
            build_sirius_plan(&params).unwrap().root().kind(),
            PlanNodeKind::Filter
        );
    }
    for op in [
        TExprOpcode::LT,
        TExprOpcode::LE,
        TExprOpcode::GT,
        TExprOpcode::GE,
    ] {
        nodes(&mut params)[0].conjuncts.as_mut().unwrap()[0].nodes[0].opcode = Some(op);
        let err = build_sirius_plan(&params).unwrap_err();
        assert!(err.is_unsupported());
        assert!(matches!(
            err,
            NativePlanError::Fragment(TranslateError::UnsupportedExpression { .. })
        ));
    }
    nodes(&mut params)[0].conjuncts.as_mut().unwrap()[0].nodes[2] = integer_literal;
    assert!(!build_sirius_plan(&params).unwrap_err().is_unsupported());
}

#[test]
fn refuses_a_slot_from_the_wrong_tuple_even_when_the_slot_id_exists() {
    let mut params = decode(SCORES);
    let reference = nodes(&mut params)[0].conjuncts.as_mut().unwrap()[0].nodes[1]
        .slot_ref
        .as_mut()
        .unwrap();
    reference.tuple_id = 1;
    reference.slot_id = 1;
    assert!(
        build_sirius_plan(&params)
            .unwrap_err()
            .to_string()
            .contains("row layout")
    );
}

#[test]
fn traversal_rejects_disconnected_scans_and_missing_select_input() {
    let mut params = decode(IDS);
    let scan = nodes(&mut params)[0].clone();
    nodes(&mut params).push(scan);
    assert!(
        build_sirius_plan(&params)
            .unwrap_err()
            .to_string()
            .contains("unexpected input")
    );

    nodes(&mut params).truncate(1);
    let select = &mut nodes(&mut params)[0];
    select.node_type = TPlanNodeType::SELECT_NODE;
    select.num_children = 1;
    select.file_scan_node = None;
    let err = build_sirius_plan(&params).unwrap_err();
    assert!(!err.is_unsupported());
    assert!(err.to_string().contains("exactly one input"));
}

#[test]
fn operators_reject_incorrect_declared_child_counts() {
    let mut params = decode(IDS);
    nodes(&mut params)[0].num_children = 1;
    assert!(
        build_sirius_plan(&params)
            .unwrap_err()
            .to_string()
            .contains("child count")
    );

    let mut select = nodes(&mut params)[0].clone();
    nodes(&mut params)[0].num_children = 0;
    select.node_type = TPlanNodeType::SELECT_NODE;
    select.num_children = 2;
    select.file_scan_node = None;
    nodes(&mut params).insert(0, select);
    assert!(
        build_sirius_plan(&params)
            .unwrap_err()
            .to_string()
            .contains("child count")
    );
}

#[test]
fn literal_left_comparison_preserves_operand_order() {
    let mut params = decode(IDS);
    let predicate = &mut nodes(&mut params)[0].conjuncts.as_mut().unwrap()[0].nodes;
    predicate.swap(1, 2);
    predicate[0].opcode = Some(TExprOpcode::LT);
    let plan = build_sirius_plan(&params).unwrap();
    let scan =
        PlanNode::scan_parquet("/tmp/sirius-2838/ids.parquet", &plan.root().schema()).unwrap();
    let pred = Expression::literal_int64(10)
        .unwrap()
        .compare(Comparison::Less, &scan.column(0).unwrap())
        .unwrap();
    let expected = Plan::from_root(&scan.filter(&pred).unwrap()).unwrap();
    assert_eq!(plan.describe(), expected.describe());
}

#[test]
fn output_errors_distinguish_unsupported_shapes_from_missing_payloads() {
    let mut params = decode(IDS);
    let predicate = nodes(&mut params)[0].conjuncts.as_ref().unwrap()[0].clone();
    params.fragment.as_mut().unwrap().output_exprs = Some(vec![predicate]);
    let err = build_sirius_plan(&params).unwrap_err();
    assert!(err.is_unsupported());
    assert_eq!(
        err.to_string(),
        "unsupported output projection: native plans support only direct column outputs"
    );

    let mut params = decode(IDS);
    params
        .fragment
        .as_mut()
        .unwrap()
        .output_exprs
        .as_mut()
        .unwrap()[0]
        .nodes[0]
        .slot_ref = None;
    assert!(!build_sirius_plan(&params).unwrap_err().is_unsupported());
    let mut params = decode(IDS);
    params
        .fragment
        .as_mut()
        .unwrap()
        .output_sink
        .as_mut()
        .unwrap()
        .result_sink
        .as_mut()
        .unwrap()
        .is_binary_row = Some(true);
    assert!(build_sirius_plan(&params).unwrap_err().is_unsupported());
    params.fragment.as_mut().unwrap().output_sink = None;
    assert!(!build_sirius_plan(&params).unwrap_err().is_unsupported());
}

#[test]
fn scan_errors_distinguish_projection_from_contradictory_metadata() {
    let mut params = decode(SCORES);
    let mapping = &mut broker(&mut params).params;
    mapping.src_slot_ids.swap(0, 1);
    assert!(build_sirius_plan(&params).unwrap_err().is_unsupported());

    let mut params = decode(SCORES);
    let mapping = &mut broker(&mut params).params;
    let (&dest, expr) = mapping
        .expr_of_dest_slot
        .as_ref()
        .unwrap()
        .iter()
        .next()
        .unwrap();
    let source = expr.nodes[0].slot_ref.as_ref().unwrap().slot_id;
    let other = *mapping
        .src_slot_ids
        .iter()
        .find(|id| **id != source)
        .unwrap();
    mapping
        .dest_sid_to_src_sid_without_trans
        .get_or_insert_with(Default::default)
        .insert(dest, other);
    let err = build_sirius_plan(&params).unwrap_err();
    assert!(!err.is_unsupported());
    assert!(err.to_string().contains("contradicts"));

    let mut params = decode(IDS);
    broker(&mut params).ranges[0].start_offset = -1;
    assert!(!build_sirius_plan(&params).unwrap_err().is_unsupported());
}

#[test]
fn valid_branching_operator_reports_unsupported_before_visiting_its_scans() {
    let mut params = decode(IDS);
    let scan = nodes(&mut params)[0].clone();
    let mut join = scan.clone();
    join.node_type = TPlanNodeType::HASH_JOIN_NODE;
    join.num_children = 2;
    *nodes(&mut params) = vec![join, scan.clone(), scan];
    let err = build_sirius_plan(&params).unwrap_err();
    assert!(err.is_unsupported());
    assert!(matches!(
        err,
        NativePlanError::Fragment(TranslateError::UnsupportedPlanNode {
            node_type: TPlanNodeType::HASH_JOIN_NODE,
            ..
        })
    ));
}
