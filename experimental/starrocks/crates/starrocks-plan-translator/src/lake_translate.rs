//! Translation of an `HDFS_SCAN_NODE` into a declared lake scan.
//!
//! A scan of a file external table or of an Iceberg table is declared to the engine with its
//! columns, its files and their deletes, and the plan reads it by the name the engine reserves
//! for the scan's id. Nothing of a declaration is guessed: the profile and the table come from
//! a consistent node, tuple, table and range assignment, and what the fragment cannot show —
//! that the assignment is complete, that the files cannot change, which names are exact, where
//! the value of a field comes from — comes from the receipt of the attempt. Every field of the
//! scan node and of a range is used as it is meant, is proved irrelevant, or refuses the scan.
//! A refusal precedes every read: it is never turned into an ordinary named read.

use std::collections::{BTreeMap, BTreeSet};

use starrocks_thrift::cloud_configuration::{TCloudConfiguration, TCloudType};
use starrocks_thrift::data_sinks::TDataSinkType;
use starrocks_thrift::descriptors::{TDescriptorTable, THdfsFileFormat, TTableDescriptor};
use starrocks_thrift::internal_service::{
    TExecPlanFragmentParams, TPlanFragmentExecParams, TScanRangeParams,
};
use starrocks_thrift::partitions::TPartitionType;
use starrocks_thrift::plan_nodes::{
    THdfsScanNode, THdfsScanRange, TIcebergDeleteFile, TPlan, TPlanNode, TPlanNodeType,
};
use starrocks_thrift::types::{
    TIcebergFileContent, TPrimitiveType, TTableType, TTypeDesc, TTypeNodeType,
};

use crate::descriptor_table::DescriptorTable;
use crate::error::{Result, TranslateError};
use crate::lake::{
    CnReason, LakeColumnDecl, LakeDeleteDecl, LakeDeleteKindKind, LakeFileDecl, LakeMissingKind,
    LakeProfileKind, LakeRanges, LakeScanDecl, LakeTypeKind, LakeVisibilityKind, StoreProperties,
};
use crate::lake_evidence::{
    AssignmentReceipt, AttemptKey, CatalogKind, DeleteKindEvidence, EdgeEvidence, FieldEvidence,
    FieldSource, FileEvidence, HostConfig, MemberEvidence, MemberRole, QUALIFIED_FE_BUILD,
    ScanEvidence, ScanSource,
};
use crate::{RangeMap, RawRange};

/// What a caller gives beside a fragment for its scans of lake tables.
pub(crate) struct LakeInputs<'a> {
    pub(crate) host: &'a HostConfig,
    /// The ticket of the attempt, selected independently of the receipt.
    pub(crate) attempt: &'a AttemptKey,
    pub(crate) receipt: Option<&'a AssignmentReceipt>,
    /// The exchanges of the fragment that the caller bound to an input stream.
    pub(crate) bound_exchanges: Vec<i32>,
}

/// The declared scans of a fragment.
#[derive(Default)]
pub(crate) struct LakeBinding {
    /// The declaration of each `HDFS_SCAN_NODE`, in plan order.
    scans: Vec<(i32, LakeScanDecl)>,
    raw_ranges: Vec<RawRange>,
    store_properties: Vec<StoreProperties>,
}

impl LakeBinding {
    /// The id under which the scan of node `node_id` is declared.
    pub(crate) fn scan_id(&self, node_id: i32) -> Option<u64> {
        self.scans
            .iter()
            .find(|(node, _)| *node == node_id)
            .map(|(_, scan)| scan.scan_id)
    }

    /// Whether the fragment has no declared scan.
    pub(crate) fn is_empty(&self) -> bool {
        self.scans.is_empty()
    }

    /// The nodes whose scans are declared.
    pub(crate) fn node_ids(&self) -> BTreeSet<i32> {
        self.scans.iter().map(|(node, _)| *node).collect()
    }

    /// The declarations, every range as it was sent, and the stores.
    pub(crate) fn into_parts(self) -> (Vec<LakeScanDecl>, Vec<RawRange>, Vec<StoreProperties>) {
        (
            self.scans.into_iter().map(|(_, scan)| scan).collect(),
            self.raw_ranges,
            self.store_properties,
        )
    }
}

/// The name of the table a plan reads to consume the declared scan `scan_id`. The engine
/// reserves it; the compute node checks this spelling against the engine it links.
pub fn lake_scan_table_name(scan_id: u64) -> String {
    format!("sirius_lake_scan_{scan_id}")
}

fn invalid(node: i32, what: &'static str) -> TranslateError {
    TranslateError::lake(CnReason::INVALID_ASSIGNMENT, Some(node), what)
}

fn missing(node: Option<i32>, what: &'static str) -> TranslateError {
    TranslateError::lake(CnReason::MISSING_EVIDENCE, node, what)
}

fn unsupported(node: i32, what: &'static str) -> TranslateError {
    TranslateError::lake(CnReason::UNSUPPORTED_SCAN, Some(node), what)
}

fn store(node: i32, what: &'static str) -> TranslateError {
    TranslateError::lake(CnReason::UNSUPPORTED_STORE, Some(node), what)
}

fn topology(what: &'static str) -> TranslateError {
    TranslateError::lake(CnReason::UNSUPPORTED_TOPOLOGY, None, what)
}

/// The request contradicts the receipt or itself in something that is not one scan's.
fn contradicts(what: &'static str) -> TranslateError {
    TranslateError::lake(CnReason::INVALID_ASSIGNMENT, None, what)
}

/// A strong entity tag, by the rule the engine opens a file with: a quoted string without the
/// weak prefix, and between the quotes only the bytes 0x21, 0x23 to 0x7E and 0x80 and above —
/// no space, quote, control or DEL.
fn strong(tag: &str) -> bool {
    let bytes = tag.as_bytes();
    bytes.len() >= 2
        && bytes[0] == b'"'
        && bytes[bytes.len() - 1] == b'"'
        && bytes[1..bytes.len() - 1]
            .iter()
            .all(|byte| matches!(byte, 0x21 | 0x23..=0x7e | 0x80..))
}

/// Every range the frontend assigned belongs to a scan that reads it. An `hdfs_scan_range` is
/// the range of an `HDFS_SCAN_NODE` of the plan and of nothing else, and a range of such a
/// node selects no other kind of scan. A range that fails this is never left to another way
/// of reading.
fn reconcile_assignments(exec: &TPlanFragmentExecParams, plan: &TPlan) -> Result<()> {
    let per_driver = exec
        .node_to_per_driver_seq_scan_ranges
        .iter()
        .flatten()
        .flat_map(|(node, lists)| lists.values().map(move |list| (*node, list)));
    let per_node = exec
        .per_node_scan_ranges
        .iter()
        .map(|(node, list)| (*node, list));
    for (node_id, list) in per_node.chain(per_driver) {
        let lake = plan
            .nodes
            .iter()
            .any(|node| node.node_id == node_id && node.node_type == TPlanNodeType::HDFS_SCAN_NODE);
        for params in list {
            let range = &params.scan_range;
            if range.hdfs_scan_range.is_some() && !lake {
                return Err(invalid(node_id, "hdfs_scan_range"));
            }
            let other = range.internal_scan_range.is_some()
                || range.kudu_scan_token.is_some()
                || range.broker_scan_range.is_some()
                || range.es_scan_range.is_some()
                || range.binlog_scan_range.is_some();
            if lake && other {
                return Err(invalid(node_id, "scan_range"));
            }
        }
    }
    Ok(())
}

/// Checks assignment and membership evidence before any descriptor is used. `None` is an
/// ordinary fragment, not evidence that the fragment is the receiver of a gather.
fn qualify_fragment<'p, 'r>(
    params: &'p TExecPlanFragmentParams,
    plan: &TPlan,
    nodes: &[&TPlanNode],
    inputs: &LakeInputs<'r>,
) -> Result<Option<(&'p TPlanFragmentExecParams, &'r AssignmentReceipt)>> {
    // The id of a scan of a lake table is the id of no other node of the plan: a range that is
    // assigned to it has one owner.
    for node in nodes {
        let owners = plan
            .nodes
            .iter()
            .filter(|other| other.node_id == node.node_id);
        if owners.count() != 1 {
            return Err(invalid(node.node_id, "node_id"));
        }
    }
    if let Some(exec) = params.params.as_ref() {
        reconcile_assignments(exec, plan)?;
    }
    let Some(receipt) = inputs.receipt else {
        return match nodes.first() {
            None => Ok(None),
            Some(node) => Err(missing(Some(node.node_id), "receipt")),
        };
    };
    if nodes.is_empty() && receipt.scans.is_empty() {
        // A receipt that declares no scan is no evidence of a producer. The one standalone
        // instance keeps the ordinary path; a member of an attempt of several is refused
        // here, before anything of its fragment is admitted without the checks below.
        if receipt.members.len() > 1 {
            return Err(missing(None, "receipt.scans"));
        }
        return Ok(None);
    }
    let exec = params.params.as_ref().ok_or(TranslateError::MissingField {
        context: "TExecPlanFragmentParams",
        field: "params",
    })?;
    let instance = (exec.fragment_instance_id.hi, exec.fragment_instance_id.lo);
    qualify_attempt(params, plan, inputs, receipt, instance)?;
    // The scans the receipt gives this instance are scans of this fragment. In a gather the
    // receipt also holds the scans of the other instance.
    for evidence in receipt
        .scans
        .iter()
        .filter(|scan| scan.instance == instance)
    {
        if !nodes.iter().any(|node| node.node_id == evidence.node_id) {
            return Err(invalid(evidence.node_id, "receipt.scans.node_id"));
        }
    }
    Ok(Some((exec, receipt)))
}

/// The caller found no lake scan nodes. Reuse the checks that can refuse even a scanless
/// fragment, including stray assignments when no receipt was supplied.
pub(super) fn qualifies_scanless_receiver(
    params: &TExecPlanFragmentParams,
    plan: &TPlan,
    inputs: &LakeInputs<'_>,
) -> Result<bool> {
    let Some((_, receipt)) = qualify_fragment(params, plan, &[], inputs)? else {
        return Ok(false);
    };
    let [first, second] = receipt.members.as_slice() else {
        return Ok(false);
    };
    Ok(has_result_sink(params)
        && inputs.bound_exchanges.len() == 1
        && first.address == second.address)
}

/// Declares the scans of the fragment's `HDFS_SCAN_NODE`s, or refuses the fragment. A fragment
/// that has no such node and belongs to no attempt with declared scans is left as it is.
pub(crate) fn bind(
    params: &TExecPlanFragmentParams,
    plan: &TPlan,
    desc_tbl: &TDescriptorTable,
    desc: &DescriptorTable,
    inputs: &LakeInputs<'_>,
) -> Result<LakeBinding> {
    let nodes: Vec<&TPlanNode> = plan
        .nodes
        .iter()
        .filter(|node| node.node_type == TPlanNodeType::HDFS_SCAN_NODE)
        .collect();
    let Some((exec, receipt)) = qualify_fragment(params, plan, &nodes, inputs)? else {
        return Ok(LakeBinding::default());
    };
    let instance = (exec.fragment_instance_id.hi, exec.fragment_instance_id.lo);
    let mut binding = LakeBinding::default();
    let mut settings: Option<StoreSettings> = None;
    for node in nodes {
        let node_id = node.node_id;
        let mut evidence = receipt
            .scans
            .iter()
            .filter(|scan| scan.node_id == node_id && scan.instance == instance);
        let Some(evidence) = evidence.next() else {
            return Err(missing(Some(node_id), "receipt.scans"));
        };
        if receipt
            .scans
            .iter()
            .filter(|scan| scan.node_id == node_id)
            .count()
            != 1
        {
            return Err(invalid(node_id, "receipt.scans.node_id"));
        }
        let scan = node
            .hdfs_scan_node
            .as_ref()
            .ok_or_else(|| invalid(node_id, "hdfs_scan_node"))?;
        let declared = declare(
            node,
            scan,
            exec,
            desc_tbl,
            desc,
            receipt,
            evidence,
            &mut binding.raw_ranges,
        )?;
        let node_settings = store_settings(node_id, scan.cloud_configuration.as_ref())?;
        match &settings {
            Some(first) if *first != node_settings => {
                return Err(invalid(node_id, "cloud_configuration"));
            }
            _ => settings = Some(node_settings),
        }
        binding.scans.push((node_id, declared));
    }
    if let Some(settings) = settings {
        binding.store_properties = inputs
            .host
            .authorized_prefixes
            .iter()
            .map(|prefix| {
                StoreProperties::new(
                    &settings.endpoint,
                    &settings.region,
                    &settings.access_key,
                    &settings.secret_key,
                    prefix,
                )
                .with_session_token(&settings.session_token)
            })
            .collect();
    }
    Ok(binding)
}

/// What holds for the attempt as a whole: the receipt is of this ticket, the frontend is the
/// qualified one, the host designated where scans may read, and the fragment is a member of
/// one of the two graphs that are served: the one, standalone instance of an attempt, or one
/// of the two instances of a gather.
fn qualify_attempt(
    params: &TExecPlanFragmentParams,
    plan: &TPlan,
    inputs: &LakeInputs<'_>,
    receipt: &AssignmentReceipt,
    instance: (i64, i64),
) -> Result<()> {
    // The ticket is of the query the request names.
    if let Some(exec) = params.params.as_ref()
        && (exec.query_id.hi, exec.query_id.lo)
            != (inputs.attempt.query_hi, inputs.attempt.query_lo)
    {
        return Err(contradicts("query_id"));
    }
    if receipt.attempt != *inputs.attempt {
        return Err(missing(None, "receipt.attempt"));
    }
    let producer = &receipt.producer;
    if producer.fe_build != QUALIFIED_FE_BUILD {
        return Err(missing(None, "receipt.producer.fe_build"));
    }
    if producer.incremental_scan_ranges {
        return Err(missing(None, "receipt.producer.incremental_scan_ranges"));
    }
    if producer.iceberg_identity_column_optimize {
        return Err(missing(
            None,
            "receipt.producer.iceberg_identity_column_optimize",
        ));
    }
    if inputs.host.authorized_prefixes.is_empty() {
        return Err(missing(None, "host.authorized_prefixes"));
    }
    match receipt.members.as_slice() {
        [member] => qualify_standalone(params, plan, receipt, member, instance),
        [first, second] => {
            let members = (first, second);
            qualify_gather(params, plan, inputs, receipt, members, instance)
        }
        _ => Err(topology("receipt.members")),
    }
}

/// Whether the compute node serves everything an instance needs of it.
fn served(member: &MemberEvidence) -> bool {
    member
        .required_services
        .iter()
        .all(|service| service == "brpc")
}

/// Whether the fragment's sink is the result sink of a query.
fn has_result_sink(params: &TExecPlanFragmentParams) -> bool {
    params
        .fragment
        .as_ref()
        .and_then(|fragment| fragment.output_sink.as_ref())
        .is_some_and(|sink| sink.type_ == TDataSinkType::RESULT_SINK)
}

/// The exchanges a fragment receives from.
fn exchanges(plan: &TPlan) -> Vec<&TPlanNode> {
    plan.nodes
        .iter()
        .filter(|node| node.node_type == TPlanNodeType::EXCHANGE_NODE)
        .collect()
}

/// The one, complete, standalone instance of an attempt: a root with a result sink that
/// receives from no one and sends to no one.
fn qualify_standalone(
    params: &TExecPlanFragmentParams,
    plan: &TPlan,
    receipt: &AssignmentReceipt,
    member: &MemberEvidence,
    instance: (i64, i64),
) -> Result<()> {
    if member.role != MemberRole::Root || member.sends_to.is_some() || member.exchange_id.is_some()
    {
        return Err(topology("receipt.members.role"));
    }
    if !served(member) {
        return Err(topology("receipt.members.required_services"));
    }
    if !exchanges(plan).is_empty() {
        return Err(topology("EXCHANGE_NODE"));
    }
    if !has_result_sink(params) {
        return Err(topology("output_sink"));
    }
    // What the request says of the attempt does not contradict its one member: it is the
    // only instance on this node and the only sender of its fragment, the first; it sends to
    // no one and no one sends to it. What the request does not say contradicts nothing.
    if let Some(exec) = params.params.as_ref() {
        if exec.instances_number.is_some_and(|count| count != 1) {
            return Err(contradicts("instances_number"));
        }
        only_sender(exec)?;
        if exec
            .destinations
            .as_ref()
            .is_some_and(|list| !list.is_empty())
        {
            return Err(contradicts("destinations"));
        }
        if !exec.per_exch_num_senders.is_empty() {
            return Err(contradicts("per_exch_num_senders"));
        }
    }
    if member.instance != instance {
        return Err(missing(None, "receipt.members.instance"));
    }
    if receipt.scans.iter().any(|scan| scan.instance != instance) {
        return Err(missing(None, "receipt.scans.instance"));
    }
    Ok(())
}

/// An instance is the only sender of its fragment, the first, where the request says so.
fn only_sender(exec: &TPlanFragmentExecParams) -> Result<()> {
    if exec.num_senders.is_some_and(|count| count != 1) {
        return Err(contradicts("num_senders"));
    }
    if exec.sender_id.is_some_and(|id| id != 0) {
        return Err(contradicts("sender_id"));
    }
    Ok(())
}

/// One of the two instances of a gather: a root with a result sink and no scan, and the one
/// sender that scans and sends everything it produces to the root's one exchange, unpartitioned
/// and unmerged. The receipt says who is who; a fragment that is not what the receipt calls
/// its instance contradicts it, and a graph the receipt describes otherwise is not served.
fn qualify_gather(
    params: &TExecPlanFragmentParams,
    plan: &TPlan,
    inputs: &LakeInputs<'_>,
    receipt: &AssignmentReceipt,
    (first, second): (&MemberEvidence, &MemberEvidence),
    instance: (i64, i64),
) -> Result<()> {
    // The fragment is what the receipt calls its instance: the root has the result sink.
    let me = [first, second]
        .into_iter()
        .find(|member| member.instance == instance)
        .ok_or_else(|| contradicts("receipt.members.instance"))?;
    if (me.role == MemberRole::Root) != has_result_sink(params) {
        return Err(contradicts("receipt.members.role"));
    }
    let (root, sender) = match (first.role, second.role) {
        (MemberRole::Root, MemberRole::Sender) => (first, second),
        (MemberRole::Sender, MemberRole::Root) => (second, first),
        _ => return Err(topology("receipt.members.role")),
    };
    let Some(exchange) = sender.exchange_id else {
        return Err(topology("receipt.members.exchange_id"));
    };
    if root.sends_to.is_some()
        || root.exchange_id.is_some()
        || root.instance == sender.instance
        || sender.sends_to != Some(root.instance)
    {
        return Err(topology("receipt.members.sends_to"));
    }
    if !served(root) || !served(sender) {
        return Err(topology("receipt.members.required_services"));
    }
    // The root has no scan: every scan of the attempt is the sender's.
    for scan in &receipt.scans {
        if scan.instance == root.instance {
            return Err(topology("receipt.scans.instance"));
        }
        if scan.instance != sender.instance {
            return Err(missing(None, "receipt.scans.instance"));
        }
    }
    let exec = params.params.as_ref();
    // Both instances are on this node; what the request does not say contradicts nothing.
    if exec.is_some_and(|exec| exec.instances_number.is_some_and(|count| count != 2)) {
        return Err(contradicts("instances_number"));
    }
    if let Some(exec) = exec {
        only_sender(exec)?;
    }
    let received = exchanges(plan);
    if instance == root.instance {
        let [node] = received.as_slice() else {
            return Err(topology("EXCHANGE_NODE"));
        };
        if node.node_id != exchange {
            return Err(contradicts("EXCHANGE_NODE"));
        }
        // The root reads what its sender produced as a stream: a caller that binds none does
        // not run the two instances together, and the root alone is not served.
        if !inputs.bound_exchanges.contains(&exchange) {
            return Err(topology("exchange_inputs"));
        }
        // A gather: the exchange neither merges sorted senders nor is it partitioned.
        let merges = node.exchange_node.as_ref().is_some_and(|node| {
            node.sort_info.is_some()
                || node
                    .partition_type
                    .is_some_and(|partition| partition != TPartitionType::UNPARTITIONED)
        });
        if merges {
            return Err(topology("exchange_node"));
        }
        if let Some(exec) = exec {
            let senders = &exec.per_exch_num_senders;
            if !senders.is_empty() && (senders.len() != 1 || senders.get(&exchange) != Some(&1)) {
                return Err(contradicts("per_exch_num_senders"));
            }
            if exec
                .destinations
                .as_ref()
                .is_some_and(|list| !list.is_empty())
            {
                return Err(contradicts("destinations"));
            }
        }
        Ok(())
    } else {
        let stream = params
            .fragment
            .as_ref()
            .and_then(|fragment| fragment.output_sink.as_ref())
            .filter(|sink| sink.type_ == TDataSinkType::DATA_STREAM_SINK)
            .and_then(|sink| sink.stream_sink.as_ref())
            .ok_or_else(|| contradicts("output_sink"))?;
        if stream.dest_node_id != exchange {
            return Err(contradicts("stream_sink.dest_node_id"));
        }
        if stream.output_partition.type_ != TPartitionType::UNPARTITIONED {
            return Err(topology("stream_sink.output_partition"));
        }
        if stream.is_merge == Some(true) {
            return Err(topology("stream_sink.is_merge"));
        }
        if !received.is_empty() {
            return Err(topology("EXCHANGE_NODE"));
        }
        if let Some(exec) = exec {
            // It sends to the root, where the receipt says the root is, and to no one else.
            let [destination] = exec.destinations.as_deref().unwrap_or_default() else {
                return Err(contradicts("destinations"));
            };
            let to = &destination.fragment_instance_id;
            if (to.hi, to.lo) != root.instance {
                return Err(contradicts("destinations"));
            }
            let at_root = destination.brpc_server.as_ref().is_some_and(|server| {
                server.hostname.parse() == Ok(root.address.ip())
                    && u16::try_from(server.port) == Ok(root.address.port())
            });
            if !at_root {
                return Err(contradicts("destinations.brpc_server"));
            }
            if !exec.per_exch_num_senders.is_empty() {
                return Err(contradicts("per_exch_num_senders"));
            }
        }
        Ok(())
    }
}

/// Whether a list that may be absent holds anything.
pub(super) fn holds<T>(list: &Option<Vec<T>>) -> bool {
    list.as_ref().is_some_and(|list| !list.is_empty())
}

/// Whether a text that may be absent holds anything.
fn set(text: &Option<String>) -> bool {
    text.as_ref().is_some_and(|text| !text.is_empty())
}

/// The fields of the scan node. Filters the parent node carries are translated with the node;
/// what only prunes — the min/max conjuncts and their tuple — is dropped, and the explain
/// strings, the table's label and the cache options are not read.
fn check_node(node_id: i32, scan: &THdfsScanNode) -> Result<()> {
    let refused = [
        (
            scan.d_e_p_r_e_c_a_t_e_d_collection_conjuncts
                .as_ref()
                .is_some_and(|map| !map.is_empty()),
            "collection_conjuncts",
        ),
        (
            scan.d_e_p_r_e_c_a_t_e_d_dictionary_filter_conjuncts
                .as_ref()
                .is_some_and(|map| !map.is_empty()),
            "dictionary_filter_conjuncts",
        ),
        (holds(&scan.partition_conjuncts), "partition_conjuncts"),
        (holds(&scan.hive_column_names), "hive_column_names"),
        (scan.case_sensitive == Some(false), "case_sensitive"),
        (
            scan.can_use_min_max_opt == Some(true),
            "can_use_min_max_opt",
        ),
        (
            scan.use_partition_column_value_only == Some(true),
            "use_partition_column_value_only",
        ),
        (scan.can_use_count_opt == Some(true), "can_use_count_opt"),
        (scan.mor_tuple_id.is_some(), "mor_tuple_id"),
        (set(&scan.serialized_table), "serialized_table"),
        (set(&scan.serialized_predicate), "serialized_predicate"),
        (scan.load_column_stats == Some(true), "load_column_stats"),
        (set(&scan.metadata_table_type), "metadata_table_type"),
        (holds(&scan.extended_slot_ids), "extended_slot_ids"),
        (holds(&scan.bucket_properties), "bucket_properties"),
    ];
    match refused.iter().find(|(refuse, _)| *refuse) {
        Some((_, what)) => Err(unsupported(node_id, what)),
        None => Ok(()),
    }
}

/// The fields of a range that say the file is read in another way, or that rows come from
/// elsewhere. A flag that is present and false refuses nothing; a payload does, whatever its
/// flag says. The modification time, the cache options, the candidate node, the record count,
/// the first-split mark and the min/max values prune or schedule and are not read.
fn check_range(node_id: i32, range: &THdfsScanRange) -> Result<()> {
    let refused = [
        (
            range.file_format != Some(THdfsFileFormat::PARQUET),
            "file_format",
        ),
        (range.text_file_desc.is_some(), "text_file_desc"),
        (range.partition_id.is_some_and(|id| id >= 0), "partition_id"),
        (holds(&range.hudi_logs), "hudi_logs"),
        (
            range.use_hudi_jni_reader == Some(true),
            "use_hudi_jni_reader",
        ),
        (
            range.use_paimon_jni_reader == Some(true),
            "use_paimon_jni_reader",
        ),
        (set(&range.paimon_split_info), "paimon_split_info"),
        (set(&range.paimon_predicate_info), "paimon_predicate_info"),
        (
            range.use_odps_jni_reader == Some(true),
            "use_odps_jni_reader",
        ),
        (
            range
                .odps_split_infos
                .as_ref()
                .is_some_and(|map| !map.is_empty()),
            "odps_split_infos",
        ),
        (
            range.use_iceberg_jni_metadata_reader == Some(true),
            "use_iceberg_jni_metadata_reader",
        ),
        (set(&range.serialized_split), "serialized_split"),
        (
            range.use_kudu_jni_reader == Some(true),
            "use_kudu_jni_reader",
        ),
        (set(&range.kudu_master), "kudu_master"),
        (set(&range.kudu_scan_token), "kudu_scan_token"),
        (
            range.use_avro_jni_reader == Some(true),
            "use_avro_jni_reader",
        ),
        (
            range.skip_header.is_some_and(|rows| rows > 0),
            "skip_header",
        ),
        (
            holds(&range.identity_partition_slot_ids),
            "identity_partition_slot_ids",
        ),
        (
            holds(&range.delete_column_slot_ids),
            "delete_column_slot_ids",
        ),
        (range.paimon_deletion_file.is_some(), "paimon_deletion_file"),
        (
            range
                .extended_columns
                .as_ref()
                .is_some_and(|map| !map.is_empty()),
            "extended_columns",
        ),
        (
            range.partition_value.as_ref().is_some_and(|partition| {
                partition.file_format.is_some()
                    || holds(&partition.partition_key_exprs)
                    || partition.location.is_some()
            }),
            "partition_value",
        ),
        (
            range.deletion_vector_descriptor.is_some(),
            "deletion_vector_descriptor",
        ),
        (range.bucket_id.is_some(), "bucket_id"),
        (range.first_row_id.is_some(), "first_row_id"),
    ];
    match refused.iter().find(|(refuse, _)| *refuse) {
        Some((_, what)) => Err(unsupported(node_id, what)),
        None => Ok(()),
    }
}

/// One data file as its ranges name it, in the order they were sent.
struct WireFile<'a> {
    location: String,
    file_length: i64,
    ranges: Vec<(u64, u64)>,
    /// The delete files its ranges list: `None` when the list is absent.
    deletes: Option<Vec<&'a TIcebergDeleteFile>>,
    /// The count of the file's rows, when a range states one.
    record_count: Option<i64>,
}

/// The table a scan reads.
enum Table<'a> {
    Plain,
    Iceberg {
        location: &'a str,
        schema: Vec<(i32, &'a str)>,
    },
}

/// Declares the scan of one node.
#[allow(clippy::too_many_arguments)]
fn declare(
    node: &TPlanNode,
    scan: &THdfsScanNode,
    exec: &TPlanFragmentExecParams,
    desc_tbl: &TDescriptorTable,
    desc: &DescriptorTable,
    receipt: &AssignmentReceipt,
    evidence: &ScanEvidence,
    raw_ranges: &mut Vec<RawRange>,
) -> Result<LakeScanDecl> {
    let node_id = node.node_id;
    if !evidence.complete_once {
        return Err(missing(Some(node_id), "receipt.scans.complete_once"));
    }
    // The scan's tuple is the one row of the node, and it names one table: a tuple or a
    // table that is described twice names none.
    let tuple_id = match (scan.tuple_id, node.row_tuples.as_slice()) {
        (Some(tuple), [row]) if tuple == *row => tuple,
        (None, [row]) => *row,
        _ => return Err(invalid(node_id, "tuple_id")),
    };
    let mut tuples = desc_tbl
        .tuple_descriptors
        .iter()
        .filter(|tuple| tuple.id == Some(tuple_id));
    let table_id = match (tuples.next(), tuples.next()) {
        (Some(tuple), None) => tuple.table_id,
        _ => None,
    }
    .ok_or_else(|| invalid(node_id, "tuple.table_id"))?;
    let mut tables = desc_tbl
        .table_descriptors
        .as_deref()
        .unwrap_or_default()
        .iter()
        .filter(|table| table.id == table_id);
    let (Some(descriptor), None) = (tables.next(), tables.next()) else {
        return Err(invalid(node_id, "table_descriptors"));
    };
    let table = table_of(node_id, descriptor)?;
    let catalog = match (&table, &evidence.source) {
        (Table::Plain, ScanSource::PlainFiles { .. }) => CatalogKind::FileTable,
        (Table::Iceberg { .. }, ScanSource::Iceberg { .. }) => CatalogKind::Iceberg,
        _ => return Err(invalid(node_id, "receipt.scans.source")),
    };
    if receipt.producer.catalog_kind != catalog {
        return Err(invalid(node_id, "receipt.producer.catalog_kind"));
    }
    check_node(node_id, scan)?;

    let files = wire_files(node_id, exec, &table, table_id, raw_ranges, evidence)?;
    let (immutable, inventory, sidecars) = match &evidence.source {
        ScanSource::PlainFiles {
            immutable,
            inventory,
            ..
        } => (*immutable, inventory, [].as_slice()),
        ScanSource::Iceberg {
            immutable,
            inventory,
            sidecars,
            ..
        } => (*immutable, inventory, sidecars.as_slice()),
    };
    if files.len() != inventory.len() {
        return Err(invalid(node_id, "receipt.scans.source.inventory"));
    }
    // A tag that is given is a strong entity tag, and a file that can change has one: the
    // engine opens the file by it.
    let tags = || {
        inventory
            .iter()
            .chain(sidecars)
            .map(|file| file.strong_etag.as_deref())
    };
    if tags().flatten().any(|tag| !strong(tag)) || (!immutable && tags().any(|tag| tag.is_none())) {
        return Err(missing(Some(node_id), "receipt.scans.source.immutable"));
    }

    let (profile, columns, deletes) = match &evidence.source {
        ScanSource::PlainFiles { exact_names, .. } => {
            if files.iter().any(|file| holds_deletes(&file.deletes)) {
                return Err(invalid(node_id, "delete_files"));
            }
            let columns = columns(node_id, tuple_id, desc_tbl, desc, |name, _| {
                if exact_names.iter().any(|exact| exact == name) {
                    Ok((None, LakeMissingKind::Required))
                } else {
                    Err(missing(Some(node_id), "receipt.scans.source.exact_names"))
                }
            })?;
            (LakeProfileKind::ParquetFiles, columns, Deletes::default())
        }
        ScanSource::Iceberg {
            snapshot_id,
            metadata_location,
            sidecars,
            delete_kinds,
            edges,
            fields,
            ..
        } => {
            let Table::Iceberg { schema, .. } = &table else {
                unreachable!("the source was matched with the table above");
            };
            if *snapshot_id <= 0 || metadata_location.is_empty() {
                return Err(missing(Some(node_id), "receipt.scans.source.snapshot_id"));
            }
            let columns = columns(node_id, tuple_id, desc_tbl, desc, |name, ty| {
                iceberg_field(node_id, name, ty, schema, fields)
            })?;
            let deletes = deletes(node_id, &files, sidecars, delete_kinds, edges)?;
            (LakeProfileKind::Iceberg, columns, deletes)
        }
    };

    let mut declared = Vec::with_capacity(files.len());
    for (index, file) in files.iter().enumerate() {
        let known = inventory
            .iter()
            .find(|known| known.location == file.location)
            .ok_or_else(|| invalid(node_id, "receipt.scans.source.inventory"))?;
        let size = u64::try_from(file.file_length).unwrap_or_default();
        if known.size != size {
            return Err(invalid(node_id, "file_length"));
        }
        let (visibility, delete_key, of_file) = match profile {
            LakeProfileKind::ParquetFiles => (LakeVisibilityKind::NotDeclared, None, Vec::new()),
            LakeProfileKind::Iceberg => match deletes.of_file.get(&index) {
                Some((key, of_file)) => (
                    LakeVisibilityKind::Listed,
                    (*key != file.location).then(|| key.clone()),
                    of_file.clone(),
                ),
                None => (LakeVisibilityKind::ProvedEmpty, None, Vec::new()),
            },
        };
        declared.push(LakeFileDecl {
            location: file.location.clone(),
            size,
            strong_etag: known.strong_etag.clone(),
            ranges: match file.ranges.as_slice() {
                [(0, length)] if *length == size => LakeRanges::Whole,
                ranges => LakeRanges::Ranged(ranges.to_vec()),
            },
            row_count: None,
            delete_key,
            visibility,
            deletes: of_file,
        });
    }
    Ok(LakeScanDecl {
        scan_id: u64::try_from(node_id).map_err(|_| invalid(node_id, "node_id"))?,
        profile,
        columns,
        delete_files: deletes.files,
        files: declared,
    })
}

fn holds_deletes(deletes: &Option<Vec<&TIcebergDeleteFile>>) -> bool {
    deletes.as_ref().is_some_and(|list| !list.is_empty())
}

/// The table of a descriptor: a file external table or an Iceberg table, with what a scan
/// needs of it.
fn table_of(node_id: i32, descriptor: &TTableDescriptor) -> Result<Table<'_>> {
    if descriptor.table_type == TTableType::FILE_TABLE {
        return match &descriptor.file_table {
            Some(_) => Ok(Table::Plain),
            None => Err(invalid(node_id, "file_table")),
        };
    }
    if descriptor.table_type != TTableType::ICEBERG_TABLE {
        return Err(unsupported(node_id, "table_type"));
    }
    let table = descriptor
        .iceberg_table
        .as_ref()
        .ok_or_else(|| invalid(node_id, "iceberg_table"))?;
    let location = table
        .location
        .as_deref()
        .filter(|location| !location.is_empty())
        .ok_or_else(|| invalid(node_id, "iceberg_table.location"))?;
    let mut schema = Vec::new();
    for field in table
        .iceberg_schema
        .as_ref()
        .and_then(|schema| schema.fields.as_deref())
        .unwrap_or_default()
    {
        match (field.field_id, field.name.as_deref()) {
            (Some(id), Some(name)) if id > 0 && !name.is_empty() => schema.push((id, name)),
            _ => return Err(invalid(node_id, "iceberg_schema")),
        }
    }
    // A field id names one field.
    let mut ids = BTreeSet::new();
    if !schema.iter().all(|(id, _)| ids.insert(*id)) {
        return Err(invalid(node_id, "iceberg_schema"));
    }
    Ok(Table::Iceberg { location, schema })
}

/// The ranges of a node from both assignment maps, as files. Every range is recorded as it was
/// sent. The ranges have to be exactly the assignment the receipt holds for the instance: no
/// order is claimed between the lists of the two maps.
fn wire_files<'a>(
    node_id: i32,
    exec: &'a TPlanFragmentExecParams,
    table: &Table<'_>,
    table_id: i64,
    raw_ranges: &mut Vec<RawRange>,
    evidence: &ScanEvidence,
) -> Result<Vec<WireFile<'a>>> {
    let mut lists: Vec<(RangeMap, Option<i32>, &'a [TScanRangeParams])> = Vec::new();
    if let Some(list) = exec.per_node_scan_ranges.get(&node_id) {
        lists.push((RangeMap::PerNode, None, list));
    }
    if let Some(per_driver) = exec
        .node_to_per_driver_seq_scan_ranges
        .as_ref()
        .and_then(|map| map.get(&node_id))
    {
        for (driver, list) in per_driver {
            lists.push((RangeMap::PerDriverSequence, Some(*driver), list));
        }
    }

    let mut files: Vec<WireFile<'a>> = Vec::new();
    let mut sent: Vec<(&str, i64, i64)> = Vec::new();
    let first_of_node = raw_ranges.len();
    for (map, driver, list) in lists {
        for (index, params) in list.iter().enumerate() {
            if params.has_more == Some(true) {
                return Err(unsupported(node_id, "has_more"));
            }
            if params.empty == Some(true) {
                return Err(unsupported(node_id, "empty"));
            }
            let range = params
                .scan_range
                .hdfs_scan_range
                .as_ref()
                .ok_or_else(|| invalid(node_id, "hdfs_scan_range"))?;
            let location = location(node_id, table, range)?;
            if !location.starts_with("s3://") {
                return Err(store(node_id, "location"));
            }
            check_range(node_id, range)?;
            if range.table_id.is_some_and(|id| id != table_id) {
                return Err(invalid(node_id, "table_id"));
            }
            let (Some(offset), Some(length), Some(file_length)) =
                (range.offset, range.length, range.file_length)
            else {
                return Err(invalid(node_id, "offset"));
            };
            let end = offset.checked_add(length);
            if offset < 0
                || length < 0
                || file_length <= 0
                || end.is_none_or(|end| end > file_length)
            {
                return Err(invalid(node_id, "length"));
            }
            let deletes = range
                .delete_files
                .as_ref()
                .map(|list| list.iter().collect::<Vec<_>>());
            match files.iter_mut().find(|file| file.location == location) {
                Some(file) => {
                    if file.file_length != file_length {
                        return Err(invalid(node_id, "file_length"));
                    }
                    if !same_deletes(&file.deletes, &deletes) {
                        return Err(invalid(node_id, "delete_files"));
                    }
                    // The count of a file's rows is not used, but two ranges of one file
                    // cannot state two.
                    match (file.record_count, range.record_count) {
                        (Some(first), Some(count)) if first != count => {
                            return Err(invalid(node_id, "record_count"));
                        }
                        (None, count) => file.record_count = count,
                        _ => {}
                    }
                    file.ranges.push((offset as u64, length as u64));
                }
                None => files.push(WireFile {
                    location: location.clone(),
                    file_length,
                    ranges: vec![(offset as u64, length as u64)],
                    deletes,
                    record_count: range.record_count,
                }),
            }
            raw_ranges.push(RawRange {
                map,
                node_id,
                driver,
                index,
                location,
                offset,
                length,
                file_length,
            });
        }
    }
    // A file's bytes are assigned once: no two of its ranges share one, whatever the receipt
    // repeats and whatever empty range lies between them.
    for file in &files {
        let mut ranges: Vec<(u64, u64)> = file
            .ranges
            .iter()
            .copied()
            .filter(|(_, length)| *length > 0)
            .collect();
        ranges.sort_unstable();
        if ranges
            .windows(2)
            .any(|pair| pair[0].0 + pair[0].1 > pair[1].0)
        {
            return Err(invalid(node_id, "offset"));
        }
    }
    for range in &raw_ranges[first_of_node..] {
        sent.push((range.location.as_str(), range.offset, range.length));
    }
    let mut assigned: Vec<(&str, i64, i64)> = evidence
        .ranges
        .iter()
        .map(|range| (range.location.as_str(), range.offset, range.length))
        .collect();
    sent.sort_unstable();
    assigned.sort_unstable();
    if sent != assigned {
        return Err(invalid(node_id, "receipt.scans.ranges"));
    }
    Ok(files)
}

/// The location of a range in the producer's exact spelling: the full path, or the table's
/// location followed by the relative path. Nothing is joined or normalized.
fn location(node_id: i32, table: &Table<'_>, range: &THdfsScanRange) -> Result<String> {
    let full = range.full_path.as_deref().filter(|path| !path.is_empty());
    let relative = range
        .relative_path
        .as_deref()
        .filter(|path| !path.is_empty());
    match (table, full, relative) {
        (Table::Plain, Some(full), None) => Ok(full.to_owned()),
        (Table::Iceberg { .. }, Some(full), None) => Ok(full.to_owned()),
        (Table::Iceberg { location, .. }, full, Some(relative)) => {
            let resolved = format!("{location}{relative}");
            match full {
                Some(full) if full != resolved => Err(invalid(node_id, "full_path")),
                _ => Ok(resolved),
            }
        }
        _ => Err(invalid(node_id, "full_path")),
    }
}

/// Whether two ranges of one data file list the same delete files, each with the same
/// format, content and length: what a later range states of a delete file is what the first
/// states, and that is checked.
fn same_deletes(
    first: &Option<Vec<&TIcebergDeleteFile>>,
    other: &Option<Vec<&TIcebergDeleteFile>>,
) -> bool {
    fn sorted<'a>(
        list: &Option<Vec<&'a TIcebergDeleteFile>>,
    ) -> Option<Vec<&'a TIcebergDeleteFile>> {
        list.as_ref().map(|list| {
            let mut list = list.clone();
            list.sort();
            list
        })
    }
    sorted(first) == sorted(other)
}

/// The columns of a declaration: the materialized slots of the scan's tuple, in the order of
/// the read's schema, each with its exact name, its type and its nullability as the producer
/// states them. `bind` gives a column its field id and what a file without it means.
fn columns(
    node_id: i32,
    tuple_id: i32,
    desc_tbl: &TDescriptorTable,
    desc: &DescriptorTable,
    bind: impl Fn(&str, LakeTypeKind) -> Result<(Option<i32>, LakeMissingKind)>,
) -> Result<Vec<LakeColumnDecl>> {
    let slots = desc_tbl.slot_descriptors.as_deref().unwrap_or_default();
    let mut columns = Vec::new();
    for slot_id in desc.materialized_slot_ids(tuple_id)? {
        let slot = slots
            .iter()
            .find(|slot| slot.parent == Some(tuple_id) && slot.id == Some(slot_id))
            .ok_or_else(|| invalid(node_id, "slot_descriptors"))?;
        let name = slot
            .col_name
            .as_deref()
            .filter(|name| !name.is_empty())
            .ok_or_else(|| missing(Some(node_id), "col_name"))?;
        let nullable = slot
            .is_nullable
            .ok_or_else(|| missing(Some(node_id), "is_nullable"))?;
        let ty = column_type(slot.slot_type.as_ref())
            .ok_or_else(|| unsupported(node_id, "slot_type"))?;
        let (field_id, missing_policy) = bind(name, ty)?;
        if missing_policy == LakeMissingKind::NullIfAbsent && !nullable {
            return Err(invalid(node_id, "is_nullable"));
        }
        columns.push(LakeColumnDecl {
            name: name.to_owned(),
            ty,
            nullable,
            field_id,
            missing: missing_policy,
        });
    }
    Ok(columns)
}

/// The declared type of a column whose slot has the StarRocks type `ty`. It is taken from the
/// type the frontend states, not from what the plan lowers that type to: a wide decimal is
/// lowered to a double, and a column of it is not a double in its file. A type that a declared
/// scan does not read has none.
fn column_type(ty: Option<&TTypeDesc>) -> Option<LakeTypeKind> {
    let [node] = ty?.types.as_deref()? else {
        return None;
    };
    if node.type_ != TTypeNodeType::SCALAR {
        return None;
    }
    Some(match node.scalar_type.as_ref()?.type_ {
        TPrimitiveType::BOOLEAN => LakeTypeKind::Boolean,
        TPrimitiveType::TINYINT => LakeTypeKind::TinyInt,
        TPrimitiveType::SMALLINT => LakeTypeKind::SmallInt,
        TPrimitiveType::INT => LakeTypeKind::Integer,
        TPrimitiveType::BIGINT => LakeTypeKind::BigInt,
        TPrimitiveType::FLOAT => LakeTypeKind::Float,
        TPrimitiveType::DOUBLE => LakeTypeKind::Double,
        TPrimitiveType::VARCHAR => LakeTypeKind::Varchar,
        _ => return None,
    })
}

/// The field id of an Iceberg column and what a file without the field means: the one current
/// field of the table's schema with the column's name, as the receipt holds it.
fn iceberg_field(
    node_id: i32,
    name: &str,
    ty: LakeTypeKind,
    schema: &[(i32, &str)],
    fields: &[FieldEvidence],
) -> Result<(Option<i32>, LakeMissingKind)> {
    let mut named = schema.iter().filter(|(_, field)| *field == name);
    let field_id = match (named.next(), named.next()) {
        (Some((id, _)), None) => *id,
        (None, _) => return Err(unsupported(node_id, "iceberg_schema")),
        (Some(_), Some(_)) => return Err(invalid(node_id, "iceberg_schema")),
    };
    let mut known = fields.iter().filter(|field| field.field_id == field_id);
    let (Some(field), None) = (known.next(), known.next()) else {
        return Err(missing(Some(node_id), "receipt.scans.source.fields"));
    };
    if field.ty != ty {
        return Err(invalid(node_id, "receipt.scans.source.fields.ty"));
    }
    match field.source {
        FieldSource::Physical => Ok((Some(field_id), LakeMissingKind::Required)),
        FieldSource::NullWhenAbsent => Ok((Some(field_id), LakeMissingKind::NullIfAbsent)),
        FieldSource::External | FieldSource::Unknown => {
            Err(missing(Some(node_id), "receipt.scans.source.fields.source"))
        }
    }
}

/// The delete files of a scan and, per data file that has any, the key the delete files name
/// it by and their indices.
#[derive(Default)]
struct Deletes {
    files: Vec<LakeDeleteDecl>,
    of_file: BTreeMap<usize, (String, Vec<u32>)>,
}

/// The position deletes of an Iceberg scan. A range lists the delete files of its data file;
/// an absent list means the file has none, and an empty list proves nothing. The lists have to
/// be exactly the edges the receipt holds.
fn deletes(
    node_id: i32,
    files: &[WireFile<'_>],
    sidecars: &[FileEvidence],
    delete_kinds: &[DeleteKindEvidence],
    edges: &[EdgeEvidence],
) -> Result<Deletes> {
    if delete_kinds
        .iter()
        .any(|kind| *kind != DeleteKindEvidence::Position)
    {
        return Err(unsupported(node_id, "receipt.scans.source.delete_kinds"));
    }
    // A delete file is in the receipt once, and only when a range lists it.
    let mut known = BTreeSet::new();
    if !sidecars
        .iter()
        .all(|sidecar| known.insert(sidecar.location.as_str()))
    {
        return Err(invalid(node_id, "receipt.scans.source.sidecars"));
    }
    let mut referenced = BTreeSet::new();
    let mut deletes = Deletes::default();
    let mut listed = 0usize;
    for (index, file) in files.iter().enumerate() {
        let Some(list) = &file.deletes else {
            continue;
        };
        if list.is_empty() {
            return Err(missing(Some(node_id), "delete_files"));
        }
        let mut seen = BTreeSet::new();
        let mut of_file = Vec::with_capacity(list.len());
        let mut key: Option<&str> = None;
        for delete in list {
            let path = delete
                .full_path
                .as_deref()
                .filter(|path| !path.is_empty())
                .ok_or_else(|| invalid(node_id, "delete_files.full_path"))?;
            if !seen.insert(path) {
                return Err(invalid(node_id, "delete_files"));
            }
            if delete.file_content != Some(TIcebergFileContent::POSITION_DELETES) {
                return Err(unsupported(node_id, "delete_files.file_content"));
            }
            if delete
                .file_format
                .is_some_and(|format| format != THdfsFileFormat::PARQUET)
            {
                return Err(unsupported(node_id, "delete_files.file_format"));
            }
            if !path.starts_with("s3://") {
                return Err(store(node_id, "delete_files.full_path"));
            }
            let mut edge = edges
                .iter()
                .filter(|edge| edge.data_file == file.location && edge.sidecar == path);
            let (Some(edge), None) = (edge.next(), edge.next()) else {
                return Err(invalid(node_id, "receipt.scans.source.edges"));
            };
            // The key the delete file names its data file by is attested, never assumed.
            if edge.target_key.is_empty() {
                return Err(missing(
                    Some(node_id),
                    "receipt.scans.source.edges.target_key",
                ));
            }
            referenced.insert(path);
            let sidecar = sidecars
                .iter()
                .find(|sidecar| sidecar.location == path)
                .ok_or_else(|| invalid(node_id, "receipt.scans.source.sidecars"))?;
            let size = delete.length.map(u64::try_from);
            if sidecar.size != edge.sidecar_size
                || size.is_some_and(|size| size != Ok(sidecar.size))
            {
                return Err(invalid(node_id, "delete_files.length"));
            }
            if *key.get_or_insert(edge.target_key.as_str()) != edge.target_key {
                return Err(invalid(node_id, "receipt.scans.source.edges.target_key"));
            }
            let position = match deletes
                .files
                .iter()
                .position(|known| known.location == path)
            {
                Some(position) => position,
                None => {
                    deletes.files.push(LakeDeleteDecl {
                        kind: LakeDeleteKindKind::Position,
                        location: path.to_owned(),
                        size: sidecar.size,
                        strong_etag: sidecar.strong_etag.clone(),
                    });
                    deletes.files.len() - 1
                }
            };
            of_file.push(u32::try_from(position).map_err(|_| invalid(node_id, "delete_files"))?);
            listed += 1;
        }
        deletes
            .of_file
            .insert(index, (key.unwrap_or_default().to_owned(), of_file));
    }
    if listed != edges.len() {
        return Err(invalid(node_id, "receipt.scans.source.edges"));
    }
    if referenced.len() != sidecars.len() {
        return Err(invalid(node_id, "receipt.scans.source.sidecars"));
    }
    if listed > 0 && !delete_kinds.contains(&DeleteKindEvidence::Position) {
        return Err(missing(Some(node_id), "receipt.scans.source.delete_kinds"));
    }
    Ok(deletes)
}

/// The settings of the store a scan reads from, as the frontend's cloud properties give them.
#[derive(PartialEq, Eq)]
struct StoreSettings {
    endpoint: String,
    region: String,
    access_key: String,
    secret_key: String,
    session_token: String,
}

/// Maps the cloud configuration of a scan node, property by property. A property without a
/// value is not set. A setting that asks for a role, for the SDK's or the instance's own
/// credentials, for another cloud, or that is not known, is refused: it is not replaced by a
/// default. The composite configuration string repeats the other properties and is not read.
fn store_settings(node_id: i32, cloud: Option<&TCloudConfiguration>) -> Result<StoreSettings> {
    let cloud = cloud.ok_or_else(|| store(node_id, "cloud_configuration"))?;
    if cloud.cloud_type != Some(TCloudType::AWS) {
        return Err(store(node_id, "cloud_type"));
    }
    if cloud.azure_use_native_sdk == Some(true) {
        return Err(store(node_id, "azure_use_native_sdk"));
    }
    let mut properties: BTreeMap<&str, &str> = cloud
        .cloud_properties
        .iter()
        .flatten()
        .map(|(key, value)| (key.as_str(), value.as_str()))
        .collect();
    for property in cloud.deprecated_cloud_properties.iter().flatten() {
        let value = properties
            .entry(property.key.as_str())
            .or_insert(property.value.as_str());
        if *value != property.value {
            return Err(invalid(node_id, "deprecated_cloud_properties"));
        }
    }
    let mut value = |key: &'static str| properties.remove(key).filter(|value| !value.is_empty());
    let flag = |value: Option<&str>, what: &'static str| match value {
        None => Ok(None),
        Some(value) if value.eq_ignore_ascii_case("true") => Ok(Some(true)),
        Some(value) if value.eq_ignore_ascii_case("false") => Ok(Some(false)),
        Some(_) => Err(store(node_id, what)),
    };
    let required = |value: Option<&str>, what: &'static str| {
        value.map(str::to_owned).ok_or_else(|| store(node_id, what))
    };

    let endpoint = required(value("aws.s3.endpoint"), "aws.s3.endpoint")?;
    let region = required(value("aws.s3.region"), "aws.s3.region")?;
    let access_key = required(value("aws.s3.access_key"), "aws.s3.access_key")?;
    let secret_key = required(value("aws.s3.secret_key"), "aws.s3.secret_key")?;
    let session_token = value("aws.s3.session_token").unwrap_or_default().to_owned();
    let tls = flag(value("aws.s3.enable_ssl"), "aws.s3.enable_ssl")?;
    let path_style = flag(
        value("aws.s3.enable_path_style_access"),
        "aws.s3.enable_path_style_access",
    )?;
    if path_style != Some(true) {
        return Err(store(node_id, "aws.s3.enable_path_style_access"));
    }
    for what in [
        "aws.s3.use_aws_sdk_default_behavior",
        "aws.s3.use_instance_profile",
        "aws.s3.use_web_identity_token_file",
    ] {
        if flag(value(what), what)? == Some(true) {
            return Err(store(node_id, what));
        }
    }
    for what in [
        "aws.s3.iam_role_arn",
        "aws.s3.external_id",
        "aws.s3.sts.endpoint",
        "aws.s3.sts.region",
        "hadoop.config.resources",
        "hadoop.runtime.jars",
        "hadoop.username",
    ] {
        if value(what).is_some() {
            return Err(store(node_id, what));
        }
    }
    properties.remove("hadoop.cloud.configuration.string");
    if properties.values().any(|value| !value.is_empty()) {
        return Err(store(node_id, "cloud_properties"));
    }
    // The scheme of an endpoint decides its transport; the TLS flag completes an endpoint
    // that has none.
    let endpoint = match endpoint.split_once("://") {
        Some(("http" | "https", _)) => endpoint,
        Some(_) => return Err(store(node_id, "aws.s3.endpoint")),
        None if tls == Some(false) => format!("http://{endpoint}"),
        None => format!("https://{endpoint}"),
    };
    Ok(StoreSettings {
        endpoint,
        region,
        access_key,
        secret_key,
        session_token,
    })
}
