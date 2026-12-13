//! StarRocks plan-fragment to Substrait translation.
//!
//! This crate converts a StarRocks `TExecPlanFragmentParams` (the Thrift plan a
//! StarRocks frontend ships to a backend) into a `substrait` `Plan`. It is meant
//! as a foundation more operators are built on, so it favours explicit, checked
//! invariants over breadth: it translates one fragment at a time, and everything
//! outside the supported surface returns a structured [`TranslateError`] that
//! names the offending node/type — so the next contributor knows exactly what to
//! implement next. An `EXCHANGE_NODE` is a fragment boundary: it translates to a
//! stream read of `sirius_stream_<node_id>` when the compute node binds an
//! [`ExchangeInput`].
//!
//! # Wire format: flat preorder
//!
//! StarRocks encodes both plan trees (`TPlan.nodes`) and expression trees
//! (`TExpr.nodes`) as a *flat* list of nodes in preorder: each node carries a
//! `num_children` count, and its children are the nodes that immediately follow
//! it (depth-first). The translators rebuild the tree with a cursor
//! (`PlanNodeCursor` / `ExprNodeCursor`) that recursively consumes exactly
//! `num_children` nodes per parent, then asserts via `ensure_consumed` that the
//! whole slice was consumed. A malformed plan — a wrong child count, trailing
//! nodes, or an under-run — is rejected as [`TranslateError::MalformedPlan`]
//! instead of silently producing a truncated tree. **Any new node translator
//! must preserve this invariant.**
//!
//! # Supported surface
//!
//! | Plan node            | Substrait relation |
//! |----------------------|--------------------|
//! | `FILE_SCAN_NODE`     | `ReadRel` (local files) |
//! | `HDFS_SCAN_NODE`     | `ReadRel` (the table of its declared lake scan), or a refusal |
//! | `SELECT_NODE`        | `FilterRel`        |
//! | `PROJECT_NODE`       | `ProjectRel` (common slots materialized first as hidden `ProjectRel`s) |
//! | `AGGREGATION_NODE`   | `AggregateRel` (one-phase, or two-phase `SUM` via `agg_phase`) |
//! | `EXCHANGE_NODE`      | `ReadRel` (named table = the engine's `sirius_stream_<node_id>` view) |
//! | `SORT_NODE`          | `ProjectRel` (sort tuple) + `SortRel` (global row-number top-N only) |
//! | `HASH_JOIN_NODE`      | `JoinRel` (inner/outer/left-semi; left/right anti as outer join + `is_null` filter, null-aware left anti as mark join + `not`) |
//! | `NESTLOOP_JOIN_NODE` | `JoinRel` (constant-key inner) + optional `FilterRel`, inner/cross only |
//!
//! Node-level `conjuncts` (scan/filter predicates, HAVING, post-join filters) become a
//! `FilterRel` over the node's output on every supported node.
//!
//! Any node's non-negative `limit` (plus a sort offset) becomes a `FetchRel` on top of its
//! relation.
//!
//! | Expression node   | Substrait expression |
//! |-------------------|----------------------|
//! | `SLOT_REF`        | field reference (resolved against the input `RowLayout`) |
//! | `*_LITERAL`       | width-matched typed literal (incl. `DATE_LITERAL` as epoch days) |
//! | `BINARY_PRED`     | comparison function (`equal`, `not_equal`, `lt`, `lte`, `gt`, `gte`) |
//! | `COMPOUND_PRED`   | boolean function (`and`, `or`, `not`) |
//! | `CAST_EXPR`       | cast (throwing failure behavior) |
//! | `IS_NULL_PRED`    | `is_null` / `is_not_null` |
//! | `ARITHMETIC_EXPR` | `add`/`subtract`/`multiply`/`divide`/`modulus` (decimal operands in FP64) |
//! | `IN_PRED`         | singular-or-list (wrapped in `not` for `NOT IN`) |
//! | `CASE_EXPR`       | if-then chain (no leading case operand) |
//! | `FUNCTION_CALL`   | allowlisted scalar functions (`like`, `if`, `substring`, `year`, ...) |
//!
//! `ifnull` accepts only builtin `70204` with signature `(BIGINT, BIGINT) -> BIGINT`.
//! Both arguments and the result must match that signature. The translator emits
//! `CAST(coalesce(a, b) AS BIGINT)` with a throwing cast: DuckDB can widen `sum(BIGINT)`
//! to `HUGEINT`, but the result of this call must fit the declared slot.
//!
//! Aggregate functions (`sum`, `count`, `min`, `max`, `avg`, and the
//! `multi_distinct_*` distinct forms) are decomposed by `expr_translator::aggregate_call` for
//! `AggregateRel` measures. Two-phase plans accept **SUM only** (partial and merge both stay
//! `sum`); every other aggregate, distinct forms included, is rejected in a partial/merge node.
//!
//! Type mapping lives in `type_mapper`. Intentional v1 omissions return
//! [`TranslateError::UnsupportedType`]: `LARGEINT` (128-bit), `DECIMAL256` and
//! decimal precision &gt; 38 (both exceed the i128 decimal encoding), and
//! non-scalar type nodes. `JSON`/`VARIANT` are surfaced as strings until richer
//! support lands.
//!
//! A scanless gather root with a matching two-member receipt and a bound exchange can
//! leave a scalar `NULL_TYPE` unmapped only in a tuple it provably never reads. Every
//! materialized slot of a used tuple is checked. The sender sees the full descriptor table.
//!
//! Decimal arithmetic is **not exact**. `ARITHMETIC_EXPR` over decimal operands, and decimal
//! `sum`/`avg`, are evaluated in FP64 because the GPU expression and aggregate paths cannot
//! consume decimal arithmetic; decimal slots of precision &gt; 18 likewise map to FP64. Results
//! are not cast back, so a column the frontend declared DECIMAL can arrive as a double and
//! differ from StarRocks in its final digits.
//!
//! # Adding a node
//!
//! 1. Add a match arm in `PlanNodeRel`/`NodeExpr` routing to a translator.
//! 2. Build the Substrait relation/expression, translating children first.
//! 3. Build the relation and its `RowLayout` together. Each emitted column has
//!    a slot binding or an anonymous entry; expressions resolve against child layouts.
//! 4. Register any extension function through [`ExtensionRegistry`], which
//!    de-duplicates anchors by `(urn, name)`.

use std::collections::{HashMap, HashSet};
use std::fmt;

use prost::Message;
use starrocks_thrift::exprs::{TExpr, TExprNodeType};
use starrocks_thrift::internal_service::TExecPlanFragmentParams;
use starrocks_thrift::partitions::TPartitionType;
use starrocks_thrift::plan_nodes::TPlanNodeType;
use starrocks_thrift::types::{TPrimitiveType, TTypeNodeType};
use substrait::proto::extensions::simple_extension_declaration;
use substrait::proto::extensions::{SimpleExtensionDeclaration, SimpleExtensionUrn};
use substrait::proto::{Plan, PlanRel, RelRoot, plan_rel};

// These modules are crate-internal plumbing. The public surface this foundation
// commits to is intentionally small: `PlanTranslator`, `translate_fragment`,
// `TranslatedPlan`, `TranslateError`, and the extension registry. Widen a module
// to `pub` only when a real consumer needs it.
pub(crate) mod agg_phase;
pub(crate) mod descriptor_table;
pub mod error;
mod expr_translator;
mod lake;
mod lake_evidence;
mod lake_translate;
mod node_translator;
mod receiver_scope;
mod row_layout;
mod scan_paths;
pub(crate) mod type_mapper;

use descriptor_table::{DescriptorTable, SlotInfo, SlotKey};
use error::Result;
pub use error::TranslateError;
pub use lake::{
    CnReason, FactorySettings, LakeClassKind, LakeColumnDecl, LakeDeleteDecl, LakeDeleteKindKind,
    LakeFileDecl, LakeMissingKind, LakeOutcome, LakeProfileKind, LakeRanges, LakeScanDecl,
    LakeTypeKind, LakeVisibilityKind, ReasonCode, RedactedStore, StoreProperties,
};
pub use lake_evidence::{
    AssignmentReceipt, AttemptKey, CatalogKind, DeleteKindEvidence, EdgeEvidence, FieldEvidence,
    FieldSource, FileEvidence, HostConfig, MemberEvidence, MemberRole, ProducerEvidence,
    QUALIFIED_FE_BUILD, RangeEvidence, ScanEvidence, ScanSource,
};
use lake_translate::LakeInputs;
pub use lake_translate::lake_scan_table_name;
use scan_paths::ScanFilePaths;

/// Substrait comparison function extension URN used for scalar predicates.
pub const URN_COMPARISON: &str = "extension:io.substrait:functions_comparison";
/// Substrait boolean function extension URN used for compound predicates.
pub const URN_BOOLEAN: &str = "extension:io.substrait:functions_boolean";
/// Substrait arithmetic function extension URN.
pub const URN_ARITHMETIC: &str = "extension:io.substrait:functions_arithmetic";
/// Substrait string function extension URN.
pub const URN_STRING: &str = "extension:io.substrait:functions_string";
/// Substrait datetime function extension URN.
pub const URN_DATETIME: &str = "extension:io.substrait:functions_datetime";
/// Substrait aggregate function extension URN.
pub const URN_AGGREGATE: &str = "extension:io.substrait:functions_aggregate_generic";

/// Result of translating one StarRocks plan fragment.
pub struct TranslatedPlan {
    /// Structured Substrait protobuf plan.
    pub plan: Plan,
    /// Root output names as emitted in the Substrait plan.
    pub output_names: Vec<String>,
    /// For a fragment whose data-stream sink is HASH_PARTITIONED: the output column index of
    /// each partition key, in the sink's partition-expression order. `None` for UNPARTITIONED
    /// / result sinks.
    pub output_partition_columns: Option<Vec<usize>>,
    /// One entry per exchange node lowered to a stream read. The caller declares these on the
    /// engine before handing it the plan: a stream has no file to infer a schema from.
    pub stream_inputs: Vec<StreamInputSchema>,
    /// The scans the plan reads by a declared name. A plan that has any is handed to the engine
    /// as a submission, with these declarations, and never as plan bytes alone.
    pub lake_scans: Vec<LakeScanDecl>,
    /// The object stores the declared scans may read from.
    pub store_properties: Vec<StoreProperties>,
    /// Every `hdfs_scan_range` of the declared scans as the frontend sent it, in the order of
    /// its own list. No order is claimed between two lists.
    pub raw_ranges: Vec<RawRange>,
    /// The stream a fragment that is not a root sends its rows to: the exchange its data
    /// stream sink names. It is the id of the stream on both sides of the edge. `None` for a
    /// fragment with another sink.
    pub output_stream: Option<i32>,
}

/// The assignment map a scan range was sent in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RangeMap {
    /// `per_node_scan_ranges`.
    PerNode,
    /// `node_to_per_driver_seq_scan_ranges`.
    PerDriverSequence,
}

/// One `hdfs_scan_range` of a declared scan, as the frontend sent it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawRange {
    pub map: RangeMap,
    /// The scan node the range is assigned to.
    pub node_id: i32,
    /// The driver sequence of the list, for a range of the per-driver map.
    pub driver: Option<i32>,
    /// The position of the range in its own list.
    pub index: usize,
    /// The location in the producer's exact spelling.
    pub location: String,
    pub offset: i64,
    pub length: i64,
    pub file_length: i64,
}

/// The input stream bound to one StarRocks exchange node.
#[derive(Clone, Debug)]
pub struct ExchangeInput {
    /// Receiver `EXCHANGE_NODE` id.
    pub node_id: i32,
    /// Name of the engine view this exchange's input stream is read through.
    pub stream_view: String,
    /// Sender output names, which become the stream's column names. Bound by position: one per
    /// column of the exchange's `input_row_tuples`, in row order.
    pub names: Vec<String>,
}

/// The schema one exchange's input stream must be declared with, as the plan reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamInputSchema {
    /// Receiver `EXCHANGE_NODE` id, which is also the engine-side stream id.
    pub node_id: i32,
    /// Name of the engine view the plan reads this stream through.
    pub stream_view: String,
    /// Columns in plan order.
    pub columns: Vec<StreamInputColumn>,
}

/// One column of a declared input stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamInputColumn {
    /// Column name, matching the read's base schema.
    pub name: String,
    /// DuckDB type name the engine parses when declaring the stream.
    pub ty: String,
}

impl TranslatedPlan {
    /// Encodes the Substrait plan to protobuf bytes on demand.
    pub fn to_substrait_bytes(&self) -> Vec<u8> {
        self.plan.encode_to_vec()
    }
}

impl fmt::Debug for TranslatedPlan {
    /// Renders the translated plan using its protobuf debug representation.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranslatedPlan")
            .field("output_names", &self.output_names)
            .field("output_partition_columns", &self.output_partition_columns)
            .field("stream_inputs", &self.stream_inputs)
            .field("lake_scans", &ShownScans(&self.lake_scans))
            .field("store_properties", &self.store_properties)
            .field("raw_ranges", &self.raw_ranges.len())
            .field("output_stream", &self.output_stream)
            .field("plan", &self.plan)
            .finish()
    }
}

/// What is shown of declared scans: their ids, profiles and counts. A location or an entity
/// tag of a file is never shown.
struct ShownScans<'a>(&'a [LakeScanDecl]);

impl fmt::Debug for ShownScans<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = f.debug_list();
        for scan in self.0 {
            list.entry(&format_args!(
                "scan {}: {:?}, {} columns, {} files, {} delete files",
                scan.scan_id,
                scan.profile,
                scan.columns.len(),
                scan.files.len(),
                scan.delete_files.len()
            ));
        }
        list.finish()
    }
}

/// Reusable StarRocks plan-fragment translator.
#[derive(Clone, Debug)]
pub struct PlanTranslator {
    /// Producer string embedded in emitted Substrait plans.
    producer: String,
}

impl PlanTranslator {
    /// Creates a translator with the default Sirius producer string.
    pub fn new() -> Self {
        Self {
            producer: "sirius-starrocks-plan-translator".to_string(),
        }
    }

    /// Creates a translator with a caller-provided Substrait producer string.
    pub fn with_producer(producer: impl Into<String>) -> Self {
        Self {
            producer: producer.into(),
        }
    }

    /// Translates a StarRocks execution fragment into a Substrait plan.
    ///
    /// Equivalent to [`Self::translate_fragment_with_exchange_inputs`] with no bound streams, so
    /// a fragment containing an `EXCHANGE_NODE` is refused until the compute node binds one.
    /// No receipt is given, so a fragment with an `HDFS_SCAN_NODE` is refused as
    /// `cn_lake_missing_evidence`: such a scan is declared or refused, and never read by the
    /// name of its table.
    pub fn translate_fragment(&self, params: &TExecPlanFragmentParams) -> Result<TranslatedPlan> {
        self.translate_fragment_with_exchange_inputs(params, &[])
    }

    /// Translates a fragment whose exchange nodes read the given input streams.
    ///
    /// `exchange_inputs` holds at most one entry per receiver `EXCHANGE_NODE` id; a duplicate id
    /// is a [`TranslateError`]. Entries naming no exchange in the plan are ignored. Every exchange
    /// that is lowered is reported in [`TranslatedPlan::stream_inputs`], and the caller must
    /// declare those streams on the engine.
    pub fn translate_fragment_with_exchange_inputs(
        &self,
        params: &TExecPlanFragmentParams,
        exchange_inputs: &[ExchangeInput],
    ) -> Result<TranslatedPlan> {
        let (host, attempt) = (HostConfig::default(), AttemptKey::default());
        let lake = LakeInputs {
            host: &host,
            attempt: &attempt,
            receipt: None,
            bound_exchanges: Vec::new(),
        };
        self.translate_core(params, exchange_inputs, &lake)
    }

    /// Translates a fragment whose scans of lake tables are declared to the engine.
    ///
    /// Every `HDFS_SCAN_NODE` becomes a declared scan in [`TranslatedPlan::lake_scans`], read
    /// in the plan by [`lake_scan_table_name`], or the fragment is refused with
    /// [`TranslateError::Lake`]. `host` is what the host designates for this compute node.
    /// `attempt` is the ticket of the attempt, which the caller selects independently of the
    /// receipt. `receipt` is the evidence of that attempt; without one a fragment that has
    /// such a scan is refused.
    pub fn translate_fragment_with_receipt(
        &self,
        params: &TExecPlanFragmentParams,
        host: &HostConfig,
        attempt: &AttemptKey,
        receipt: Option<&AssignmentReceipt>,
    ) -> Result<TranslatedPlan> {
        self.translate_fragment_with_exchange_inputs_and_receipt(
            params,
            &[],
            host,
            attempt,
            receipt,
        )
    }

    /// [`Self::translate_fragment_with_receipt`] for a fragment whose exchange nodes read the
    /// given input streams.
    pub fn translate_fragment_with_exchange_inputs_and_receipt(
        &self,
        params: &TExecPlanFragmentParams,
        exchange_inputs: &[ExchangeInput],
        host: &HostConfig,
        attempt: &AttemptKey,
        receipt: Option<&AssignmentReceipt>,
    ) -> Result<TranslatedPlan> {
        let lake = LakeInputs {
            host,
            attempt,
            receipt,
            bound_exchanges: exchange_inputs.iter().map(|input| input.node_id).collect(),
        };
        self.translate_core(params, exchange_inputs, &lake)
    }

    fn translate_core(
        &self,
        params: &TExecPlanFragmentParams,
        exchange_inputs: &[ExchangeInput],
        lake: &LakeInputs<'_>,
    ) -> Result<TranslatedPlan> {
        let fragment = params
            .fragment
            .as_ref()
            .ok_or(TranslateError::MissingField {
                context: "TExecPlanFragmentParams",
                field: "fragment",
            })?;
        let plan = fragment.plan.as_ref().ok_or(TranslateError::MissingField {
            context: "TPlanFragment",
            field: "plan",
        })?;
        let desc_tbl = params
            .desc_tbl
            .as_ref()
            .ok_or(TranslateError::MissingField {
                context: "TExecPlanFragmentParams",
                field: "desc_tbl",
            })?;

        let scans_lake = plan
            .nodes
            .iter()
            .any(|node| node.node_type == TPlanNodeType::HDFS_SCAN_NODE);
        let desc = DescriptorTable::try_from(desc_tbl).map_err(|err| match err {
            // A type the plan cannot carry, in a fragment that scans a lake table: the scan is
            // one a declared scan does not serve.
            TranslateError::UnsupportedType { .. } if scans_lake => {
                TranslateError::lake(CnReason::UNSUPPORTED_SCAN, None, "slot_type")
            }
            // A slot of such a fragment whose type the frontend did not state.
            TranslateError::MissingField {
                context: "TSlotDescriptor",
                field: "slotType",
            } if scans_lake => TranslateError::lake(CnReason::MISSING_EVIDENCE, None, "slot_type"),
            // A slot of such a fragment that does not say which slot it is, or of which tuple.
            TranslateError::MissingField {
                context: "TSlotDescriptor",
                field: "id",
            } if scans_lake => {
                TranslateError::lake(CnReason::INVALID_ASSIGNMENT, None, "slot_descriptors.id")
            }
            TranslateError::MissingField {
                context: "TSlotDescriptor",
                field: "parent",
            } if scans_lake => TranslateError::lake(
                CnReason::INVALID_ASSIGNMENT,
                None,
                "slot_descriptors.parent",
            ),
            err => err,
        });
        // The scans of lake tables are declared, or the fragment is refused, before anything
        // else looks at their ranges.
        let (desc, lake) = match desc {
            Ok(desc) => {
                let binding = lake_translate::bind(params, plan, desc_tbl, &desc, lake)?;
                (desc, binding)
            }
            Err(
                strict @ TranslateError::UnsupportedType {
                    primitive: Some(TPrimitiveType::NULL_TYPE),
                    node_type: Some(TTypeNodeType::SCALAR),
                    ..
                },
            ) if !scans_lake => {
                match lake_translate::qualifies_scanless_receiver(params, plan, lake) {
                    Ok(true) => {}
                    Err(refusal @ TranslateError::Lake { .. }) => return Err(refusal),
                    _ => return Err(strict),
                }
                let desc = receiver_scope::used_tuples(params)
                    .and_then(|used| DescriptorTable::for_receiver(desc_tbl, &used))
                    .ok_or(strict)?;
                // The qualified receiver declares no scans or stores of its own.
                (desc, lake_translate::LakeBinding::default())
            }
            Err(err) => return Err(err),
        };
        let scan_paths = ScanFilePaths::from_fragment(params, &desc, &lake.node_ids())?;
        let exchange_inputs =
            exchange_inputs
                .iter()
                .try_fold(HashMap::new(), |mut map, input| {
                    match map.insert(input.node_id, input) {
                        None => Ok(map),
                        Some(_) => Err(TranslateError::malformed(format!(
                            "exchange node {} is bound to more than one input stream",
                            input.node_id
                        ))),
                    }
                })?;
        let mut registry = ExtensionRegistry::new();
        let node_translator::TranslatedFragment {
            root: mut translated,
            stream_inputs,
        } = node_translator::translate_plan(
            plan,
            &desc,
            &scan_paths,
            &exchange_inputs,
            &lake,
            &mut registry,
        )?;

        // In a fragment with declared scans an output that only passes a column on is named
        // as that column. Other fragments keep the names they had.
        let aliases = if lake.is_empty() {
            HashMap::new()
        } else {
            node_translator::slot_aliases(plan)
        };
        let output_names = if let Some(output_exprs) = fragment
            .output_exprs
            .as_ref()
            .filter(|output_exprs| !output_exprs.is_empty())
        {
            let names = output_exprs
                .iter()
                .enumerate()
                .map(|(idx, expr)| {
                    output_name_for_expr(expr, &desc, &aliases)
                        .unwrap_or_else(|| format!("expr_{idx}"))
                })
                .collect::<Vec<_>>();
            translated =
                node_translator::project_exprs(translated, output_exprs, &desc, &mut registry)?;
            names
        } else {
            translated.output_names(&desc)?
        };

        let output_names = unique_names(output_names).collect::<Vec<_>>();

        let output_partition_columns = match fragment
            .output_sink
            .as_ref()
            .and_then(|sink| sink.stream_sink.as_ref())
            .map(|stream_sink| &stream_sink.output_partition)
        {
            Some(partition) if partition.type_ == TPartitionType::HASH_PARTITIONED => {
                if fragment
                    .output_exprs
                    .as_ref()
                    .is_some_and(|exprs| !exprs.is_empty())
                {
                    return Err(TranslateError::malformed(
                        "a hash-partitioned stream sink with output_exprs cannot map its \
                         partition keys onto the sink row (never emitted by the FE)",
                    ));
                }
                let exprs = partition.partition_exprs.as_deref().unwrap_or_default();
                if exprs.is_empty() {
                    return Err(TranslateError::malformed(
                        "a hash-partitioned stream sink carries no partition expressions",
                    ));
                }
                let mut columns = Vec::with_capacity(exprs.len());
                for expr in exprs {
                    let slot_ref = match expr.nodes.as_slice() {
                        [node] if node.node_type == TExprNodeType::SLOT_REF => {
                            node.slot_ref.as_ref()
                        }
                        _ => None,
                    };
                    let Some(slot_ref) = slot_ref else {
                        return Err(TranslateError::malformed(
                            "a hash-partition key is not a bare slot reference; hashing a \
                             transformed key would silently split equal keys across senders",
                        ));
                    };
                    columns.push(
                        translated.resolve(SlotKey::new(slot_ref.tuple_id, slot_ref.slot_id))?,
                    );
                }
                Some(columns)
            }
            _ => None,
        };

        let (extension_urns, extensions) = registry.into_extensions();
        let substrait_plan = Plan {
            // Source the spec version from the `substrait` crate so it tracks the
            // generated proto types instead of drifting on dependency bumps (a
            // hardcoded literal silently diverges from the crate it describes).
            version: Some(substrait::version::version_with_producer(
                self.producer.clone(),
            )),
            extension_urns,
            extensions,
            relations: vec![PlanRel {
                rel_type: Some(plan_rel::RelType::Root(RelRoot {
                    input: Some(translated.into_rel()),
                    names: output_names.clone(),
                })),
            }],
            ..Default::default()
        };

        let (lake_scans, raw_ranges, store_properties) = lake.into_parts();
        let output_stream = fragment
            .output_sink
            .as_ref()
            .and_then(|sink| sink.stream_sink.as_ref())
            .map(|stream_sink| stream_sink.dest_node_id);
        Ok(TranslatedPlan {
            plan: substrait_plan,
            output_names,
            output_partition_columns,
            stream_inputs,
            lake_scans,
            store_properties,
            raw_ranges,
            output_stream,
        })
    }
}

impl Default for PlanTranslator {
    /// Creates a translator with the default Sirius producer string.
    fn default() -> Self {
        Self::new()
    }
}

/// Registry for Substrait extension URN and function anchors emitted by this translator.
#[derive(Default)]
pub struct ExtensionRegistry {
    /// URN declarations in anchor allocation order.
    urns: Vec<SimpleExtensionUrn>,
    /// Function declarations in anchor allocation order.
    functions: Vec<SimpleExtensionDeclaration>,
    /// Allocated URN anchors keyed by URN.
    urn_map: HashMap<String, u32>,
    /// Allocated function anchors keyed by extension URN and function name.
    function_map: HashMap<(String, String), u32>,
    /// Next Substrait URN anchor to allocate.
    next_urn_anchor: u32,
    /// Next Substrait function anchor to allocate.
    next_function_anchor: u32,
}

impl ExtensionRegistry {
    /// Creates an empty registry with Substrait anchors starting at one.
    pub fn new() -> Self {
        Self {
            next_urn_anchor: 1,
            next_function_anchor: 1,
            ..Default::default()
        }
    }

    /// Registers or reuses a function anchor for a Substrait extension function.
    pub fn register_function(&mut self, urn: &str, name: &str) -> u32 {
        let function_key = (urn.to_string(), name.to_string());
        if let Some(anchor) = self.function_map.get(&function_key) {
            return *anchor;
        }
        let urn_anchor = self.ensure_urn(urn);
        let function_anchor = self.next_function_anchor;
        self.next_function_anchor += 1;
        self.functions.push(SimpleExtensionDeclaration {
            mapping_type: Some(
                simple_extension_declaration::MappingType::ExtensionFunction(
                    simple_extension_declaration::ExtensionFunction {
                        extension_urn_reference: urn_anchor,
                        function_anchor,
                        name: name.to_string(),
                    },
                ),
            ),
        });
        self.function_map.insert(function_key, function_anchor);
        function_anchor
    }

    /// Registers or reuses a URN anchor for an extension URN.
    fn ensure_urn(&mut self, urn: &str) -> u32 {
        if let Some(anchor) = self.urn_map.get(urn) {
            return *anchor;
        }
        let anchor = self.next_urn_anchor;
        self.next_urn_anchor += 1;
        self.urns.push(SimpleExtensionUrn {
            extension_urn_anchor: anchor,
            urn: urn.to_string(),
        });
        self.urn_map.insert(urn.to_string(), anchor);
        anchor
    }

    /// Consumes the registry into the vectors expected by `substrait::proto::Plan`.
    fn into_extensions(self) -> (Vec<SimpleExtensionUrn>, Vec<SimpleExtensionDeclaration>) {
        (self.urns, self.functions)
    }
}

/// Translates a StarRocks execution fragment using the default reusable translator.
pub fn translate_fragment(params: &TExecPlanFragmentParams) -> Result<TranslatedPlan> {
    PlanTranslator::new().translate_fragment(params)
}

/// Uses a simple slot-reference output expression as its root output name.
fn output_name_for_expr(
    expr: &TExpr,
    desc: &DescriptorTable,
    aliases: &HashMap<(i32, i32), (i32, i32)>,
) -> Option<String> {
    match expr.nodes.as_slice() {
        [node] if node.node_type == TExprNodeType::SLOT_REF => {
            let slot_ref = node.slot_ref.as_ref()?;
            // A slot of a projection that passes another slot on has no name of its own.
            let mut key = (slot_ref.tuple_id, slot_ref.slot_id);
            for _ in 0..aliases.len() {
                match aliases.get(&key) {
                    Some(source) => key = *source,
                    None => break,
                }
            }
            desc.slot(key.0, key.1).ok().map(SlotInfo::output_name)
        }
        _ => None,
    }
}

/// Returns collision-free root names while preserving first occurrence spelling.
fn unique_names(names: impl IntoIterator<Item = String>) -> impl Iterator<Item = String> {
    let mut used = HashSet::<String>::new();
    let mut next_suffix = HashMap::<String, usize>::new();
    names.into_iter().map(move |name| {
        if used.insert(name.clone()) {
            return name;
        }

        let suffix = next_suffix.entry(name.clone()).or_insert(1);
        loop {
            let candidate = format!("{}_{}", name, *suffix);
            *suffix += 1;
            if used.insert(candidate.clone()) {
                return candidate;
            }
        }
    })
}
