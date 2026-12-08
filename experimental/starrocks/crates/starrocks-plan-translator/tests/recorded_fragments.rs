//! Translates fragments the StarRocks FE actually sent.
//!
//! The fixtures under `tests/fixtures/` are `TExecPlanFragmentParams` in thrift binary protocol,
//! re-encoded from `SIRIUS_CN_DUMP_FRAGMENTS` dumps by `tests/fixtures/debug_to_thrift.py`.
//! Each directory holds one recorded query's fragments, or the fragments of the queries one
//! change unblocked.

use starrocks_plan_translator::{ExchangeInput, PlanTranslator, TranslateError, TranslatedPlan};
use starrocks_thrift::internal_service::TExecPlanFragmentParams;
use starrocks_thrift::plan_nodes::TPlanNodeType;
use thrift::protocol::{TBinaryInputProtocol, TSerializable};

/// `SELECT region, SUM(amount) FROM FILES(...) GROUP BY region` on 2 CNs: a leaf fragment
/// (file scan, partial SUM, HASH_PARTITIONED sink on `region`), a merge fragment (EXCHANGE 2,
/// merge SUM, UNPARTITIONED sink) and a gather fragment (EXCHANGE 4, result sink).
const TWO_CN_GROUP_BY: &str = "2cn-files-group-by";
/// Two-phase aggregation fragments that used to fail with "two-phase aggregation supports SUM
/// only".
const TWO_PHASE_AGG: &str = "tpch-sf1000-two-phase-agg";
/// Fragments with RIGHT SEMI joins, which used to fail with "hash join type is unsupported".
const SEMI_ANTI_JOIN: &str = "tpch-sf1000-semi-anti-join";
/// Aggregation fragments whose tuples pin the FE's column-order contract.
const AGG_COLUMN_ORDER: &str = "tpch-sf1000-agg-column-order";
/// Two-phase AVG fragments, which used to fail with "two-phase aggregation supports SUM, COUNT,
/// MIN and MAX only".
const TWO_PHASE_AVG: &str = "tpch-sf1000-two-phase-avg";
/// Fragments whose slot refs name a tuple the input row doesn't carry, which used to fail with
/// "slot N (tuple T) is not part of the row layout". The BE finds a slot ref's column by slot id
/// alone (`Chunk::get_column_by_slot_id`), so those plans are valid.
const SLOT_LAYOUT: &str = "tpch-sf1000-slot-layout";
/// Fragments whose decimal expressions, sums and comparisons stay DECIMAL.
const DECIMAL: &str = "tpch-sf1000-decimal";

/// Reads a recorded fragment from a fixture directory.
fn load(dir: &str, name: &str) -> TExecPlanFragmentParams {
    let path = format!(
        "{}/tests/fixtures/{dir}/{name}.bin",
        env!("CARGO_MANIFEST_DIR")
    );
    let bytes = std::fs::read(&path).unwrap_or_else(|err| panic!("{path}: {err}"));
    let mut protocol = TBinaryInputProtocol::new(bytes.as_slice(), true);
    TExecPlanFragmentParams::read_from_in_protocol(&mut protocol)
        .unwrap_or_else(|err| panic!("{path}: {err}"))
}

/// Translates a recorded fragment with every exchange bound to a stream whose columns are named
/// by position, the way a CN in exchange mode binds them.
fn translate(dir: &str, name: &str) -> Result<TranslatedPlan, TranslateError> {
    let params = load(dir, name);
    let inputs: Vec<ExchangeInput> = params
        .fragment
        .as_ref()
        .and_then(|fragment| fragment.plan.as_ref())
        .unwrap()
        .nodes
        .iter()
        .filter(|node| node.node_type == TPlanNodeType::EXCHANGE_NODE)
        .map(|node| ExchangeInput {
            node_id: node.node_id,
            stream_view: format!("sirius_stream_{}", node.node_id),
            names: None,
        })
        .collect();
    PlanTranslator::new().translate_fragment_with_exchange_inputs(&params, &inputs)
}

/// Returns every extension function name the plan declares.
fn function_names(plan: &TranslatedPlan) -> Vec<String> {
    use substrait::proto::extensions::simple_extension_declaration::MappingType;
    plan.plan
        .extensions
        .iter()
        .filter_map(|declaration| match declaration.mapping_type.as_ref() {
            Some(MappingType::ExtensionFunction(function)) => Some(function.name.clone()),
            _ => None,
        })
        .collect()
}

/// Returns the DuckDB column types the plan declares for exchange `node_id`'s stream.
fn stream_types(plan: &TranslatedPlan, node_id: i32) -> Vec<String> {
    plan.stream_inputs
        .iter()
        .find(|input| input.node_id == node_id)
        .unwrap_or_else(|| panic!("no stream declared for exchange {node_id}"))
        .columns
        .iter()
        .map(|column| column.ty.clone())
        .collect()
}

/// Returns the column names the plan declares for exchange `node_id`'s stream.
fn stream_names(plan: &TranslatedPlan, node_id: i32) -> Vec<String> {
    plan.stream_inputs
        .iter()
        .find(|input| input.node_id == node_id)
        .unwrap_or_else(|| panic!("no stream declared for exchange {node_id}"))
        .columns
        .iter()
        .map(|column| column.name.clone())
        .collect()
}

/// The leaf partially sums per region and hash-partitions its output on `region`.
#[test]
fn group_by_leaf_partial_sum_hash_partitions_on_region() {
    let plan = translate(TWO_CN_GROUP_BY, "leaf").unwrap();
    assert!(function_names(&plan).contains(&"sum".to_string()));
    assert!(plan.stream_inputs.is_empty());
    assert_eq!(plan.output_partition_columns, Some(vec![0]));
}

/// The merge reads the leaves' partial sums from exchange 2 and sums them again. It translates
/// without its leaf senders, so the exchange's columns are named by position.
#[test]
fn group_by_merge_sums_partial_sums_from_the_exchange() {
    let plan = translate(TWO_CN_GROUP_BY, "merge").unwrap();
    assert!(function_names(&plan).contains(&"sum".to_string()));
    assert_eq!(stream_names(&plan, 2), ["c0", "c1"]);
    assert_eq!(stream_types(&plan, 2), ["VARCHAR", "BIGINT"]);
    assert_eq!(plan.output_partition_columns, None);
}

/// The gather only reads exchange 4 into the result sink. It translates without its merge
/// sender, so the exchange's columns are named by position.
#[test]
fn group_by_gather_reads_the_exchange() {
    let plan = translate(TWO_CN_GROUP_BY, "gather").unwrap();
    assert!(function_names(&plan).is_empty());
    assert_eq!(stream_names(&plan, 4), ["c0", "c1"]);
    assert_eq!(stream_types(&plan, 4), ["VARCHAR", "BIGINT"]);
    assert_eq!(plan.output_partition_columns, None);
}

/// A sender-supplied name list must still be as wide as the exchange row.
#[test]
fn group_by_gather_refuses_sender_names_of_another_width() {
    let params = load(TWO_CN_GROUP_BY, "gather");
    let input = ExchangeInput {
        node_id: 4,
        stream_view: "sirius_stream_4".to_string(),
        names: Some(vec!["only".to_string()]),
    };
    let err = PlanTranslator::new()
        .translate_fragment_with_exchange_inputs(&params, &[input])
        .unwrap_err();
    assert!(
        err.to_string()
            .contains("has 2 fields but exchange input has 1 names"),
        "{err}"
    );
}

/// One recorded TPC-H fragment for each translator rule: its directory, its name, and for each
/// exchange it reads the types its stream must have, which are what the sender ships. The
/// hand-built plans in `translate.rs` test each rule in detail; these show that what the FE
/// really sends translates.
const RECORDED: &[(&str, &str, &[(i32, &[&str])])] = &[
    // Two-phase COUNT: the merge sums the partial counts.
    (TWO_PHASE_AGG, "q13-merge", &[(10, &["BIGINT", "BIGINT"])]),
    // Two-phase MIN: the partial minimums cross the exchange in the input's type.
    (
        TWO_PHASE_AGG,
        "q02-merge",
        &[(15, &["INTEGER", "DECIMAL(15,2)"])],
    ),
    // Two-phase AVG: the sender, and the merge that reads each AVG as a sum and a count.
    (TWO_PHASE_AVG, "q01-partial", &[]),
    (
        TWO_PHASE_AVG,
        "q01-merge",
        &[(
            3,
            &[
                "VARCHAR",
                "VARCHAR",
                "DECIMAL(38,2)",
                "DECIMAL(38,2)",
                "DECIMAL(38,4)",
                "DECIMAL(38,6)",
                "DOUBLE",
                "BIGINT",
                "DOUBLE",
                "BIGINT",
                "DOUBLE",
                "BIGINT",
                "BIGINT",
            ],
        )],
    ),
    // A RIGHT SEMI join that keeps the supplier side.
    (
        SEMI_ANTI_JOIN,
        "q20-root",
        &[(15, &["INTEGER"]), (22, &["INTEGER", "VARCHAR", "VARCHAR"])],
    ),
    // The aggregation's columns in descriptor order, the revenue sum last.
    (
        AGG_COLUMN_ORDER,
        "q10-merge",
        &[(
            18,
            &[
                "INTEGER",
                "VARCHAR",
                "DECIMAL(15,2)",
                "VARCHAR",
                "VARCHAR",
                "VARCHAR",
                "VARCHAR",
                "DECIMAL(38,4)",
            ],
        )],
    ),
    // Slot refs that name a tuple the exchange row does not carry.
    (
        SLOT_LAYOUT,
        "q16-dedupe-count",
        &[(11, &["INTEGER", "VARCHAR", "VARCHAR", "INTEGER"])],
    ),
    // q15 compares two exact DECIMAL(38,4) sums, so its `=` holds on every run.
    (
        DECIMAL,
        "q15-join",
        &[
            (3, &["INTEGER", "DECIMAL(38,4)"]),
            (14, &["DECIMAL(38,4)"]),
            (18, &["INTEGER", "VARCHAR", "VARCHAR", "VARCHAR"]),
        ],
    ),
    // q14 divides two decimal sums.
    (
        DECIMAL,
        "q14-merge",
        &[(8, &["DECIMAL(38,4)", "DECIMAL(38,4)"])],
    ),
];

#[test]
fn recorded_tpch_fragments_translate_and_read_their_senders_types() {
    for (dir, name, streams) in RECORDED {
        let plan = translate(dir, name).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!(plan.stream_inputs.len(), streams.len(), "{name}");
        for (node, types) in *streams {
            assert_eq!(stream_types(&plan, *node), *types, "{name} exchange {node}");
        }
    }
}
