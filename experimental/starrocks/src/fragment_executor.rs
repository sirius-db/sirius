//! Execution of a translated fragment.
//!
//! A result fragment returns Arrow batches for `fetch_data`. In exchange mode a fragment's other
//! edges are on the engine's exchange: its exchange inputs arrive there, and a sender fragment's
//! rows leave there. A [`StubExecutor`] stands in for the GPU engine so the StarRocks dispatch
//! and result-return plumbing can be exercised end to end without a build tree or a GPU.

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use starrocks_plan_translator::TranslatedPlan;

use crate::result_store::FragmentInstanceId;

/// Output of executing one plan fragment: Arrow batches matching the fragment output schema.
#[derive(Clone, Debug)]
pub struct FragmentResult {
    /// Result batches in fragment output order. Empty for a fragment with no output columns.
    pub(crate) batches: Vec<RecordBatch>,
}

impl FragmentResult {
    /// Builds a result from its output batches (in fragment output order).
    pub fn new(batches: Vec<RecordBatch>) -> Self {
        Self { batches }
    }

    /// The result batches in fragment output order.
    pub fn batches(&self) -> &[RecordBatch] {
        &self.batches
    }
}

/// How an [`ExchangeOutput`] routes the fragment's rows to its target workers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExchangeRouting {
    /// Every row to the one target.
    Gather,
    /// Every row to every target.
    Broadcast,
    /// Part `i` of a hash split on these output columns to target `i`.
    Hash(Vec<usize>),
}

/// Where a sender fragment's rows go on the engine's exchange.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExchangeOutput {
    /// The receiving `EXCHANGE_NODE` id, which names the exchange within its query.
    pub node_id: i32,
    pub routing: ExchangeRouting,
    /// The engine worker of each destination, in the FE's destination order.
    pub target_workers: Vec<u32>,
}

/// The edges of a fragment on the engine's exchange (exchange mode). Both ends of an edge name it
/// by the query's number and the receiving `EXCHANGE_NODE` id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExchangeEdges {
    /// The engine's number for the query: see `exchange_query_number`.
    pub query: u64,
    /// Each `EXCHANGE_NODE` the plan reads, with the number of workers that send to it.
    pub inputs: Vec<(i32, u32)>,
    pub output: Option<ExchangeOutput>,
}

/// The engine's query group a fragment's run joins: the fragments of one FE query on this CN,
/// which the engine admits once and stops together.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryGroup {
    /// How many fragments of the query the FE sends this CN.
    pub expected_members: u32,
    /// The group stops this long after its first fragment started. 0: never.
    pub timeout_ms: u64,
}

/// One fragment to run: the plan, and its edges on the engine's exchange.
#[derive(Debug)]
pub struct FragmentRun<'a> {
    /// Translated plan, including the schema of every exchange lowered to a stream read.
    pub plan: &'a TranslatedPlan,
    /// The query the fragment belongs to, so a run of it still queued when the query fails
    /// never starts.
    pub query: Option<FragmentInstanceId>,
    /// Exchange mode: the fragment's edges on the engine's exchange. With an output there, the
    /// rows are sent by the time the run returns.
    pub exchange: Option<ExchangeEdges>,
    /// Exchange mode: the group of the fragment's query, whose number is `exchange.query`.
    pub group: Option<QueryGroup>,
}

impl FragmentRun<'_> {
    /// Whether the fragment returns its rows rather than sending them.
    pub fn is_result(&self) -> bool {
        let sends = |edges: &ExchangeEdges| edges.output.is_some();
        !self.exchange.as_ref().is_some_and(sends)
    }
}

/// Runs a translated fragment, either sending its rows on the engine's exchange or returning
/// them.
///
/// This is intentionally a synchronous, fully-materializing seam: a result fragment runs to
/// completion before its rows are buffered, and `fetch_data` then drains them.
///
/// TODO(starrocks-execute): a real GPU executor should not block dispatch on full materialization.
/// Evolve this into a streaming contract — dispatch registers a running fragment and returns after
/// startup, the executor pushes Arrow batches (e.g. via an Arrow C stream) into a bounded channel
/// the `ResultStore` drains, and execution is cancellable from `cancel_plan_fragment`. Large/slow
/// result queries then stream through `fetch_data` instead of risking dispatch-time timeout/OOM.
pub trait FragmentExecutor: std::fmt::Debug + Send + Sync {
    /// Executes `translated` as a result fragment with no edge on the exchange.
    fn execute(&self, translated: &TranslatedPlan) -> Result<FragmentResult, String>;

    /// Runs one fragment. Returns rows only for a result fragment
    /// ([`FragmentRun::is_result`]). The default ignores the exchange and sends nothing, which
    /// is enough for the stub.
    fn run_fragment(&self, run: FragmentRun<'_>) -> Result<Option<FragmentResult>, String> {
        if !run.is_result() {
            return Ok(None);
        }
        self.execute(run.plan).map(Some)
    }

    /// Keeps any run of `query` still queued from starting. Returns at once. The default queues
    /// nothing.
    fn refuse_query(&self, _query: FragmentInstanceId) {}

    /// Stops the engine's query group `query` with `reason`. With `normal_end` the FE has what
    /// it needed, and a fragment this stops is cancelled, not failed.
    fn cancel_query(&self, _query: u64, _reason: &str, _normal_end: bool) {}

    /// Exchange mode: fails exchange query `query` on every worker with `reason`, so its fragments
    /// elsewhere fail instead of waiting for rows. Returns at once. The default has no exchange.
    fn abort_exchange_query(&self, _query: u64, _reason: &str) {}

    /// Exchange mode: this CN is done with exchange query `query`, failed or not, and the engine
    /// may drop what its exchange keeps for it, its abort included: no fragment of it runs here
    /// any more. Returns at once. The default has no exchange.
    fn end_exchange_query(&self, _query: u64) {}
}

/// Placeholder executor that fabricates one row so the result path works without a GPU.
#[derive(Clone, Copy, Debug, Default)]
pub struct StubExecutor;

impl FragmentExecutor for StubExecutor {
    fn execute(&self, translated: &TranslatedPlan) -> Result<FragmentResult, String> {
        // TODO(starrocks-execute): replace with a SiriusExecutor that hands
        // `translated.to_substrait_bytes()` to the embedded Sirius engine, executes it on the
        // GPU, and imports the result via the Arrow C Data Interface. That executor will hold an
        // `Arc<sirius_ffi::SiriusContext>` threaded in from `main` (see `BrpcServer::new`). For now
        // we emit one placeholder string row per output column so the FE→client path is exercised.
        let names = &translated.output_names;
        if names.is_empty() {
            return Ok(FragmentResult {
                batches: Vec::new(),
            });
        }
        let fields: Vec<Field> = names
            .iter()
            .map(|name| Field::new(name, DataType::Utf8, true))
            .collect();
        let columns: Vec<ArrayRef> = names
            .iter()
            .map(|_| Arc::new(StringArray::from(vec![Some("stub")])) as ArrayRef)
            .collect();
        let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), columns)
            .map_err(|err| format!("failed to build stub result batch: {err}"))?;
        Ok(FragmentResult {
            batches: vec![batch],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plan_with_outputs(names: &[&str]) -> TranslatedPlan {
        TranslatedPlan {
            plan: Default::default(),
            output_names: names.iter().map(|name| name.to_string()).collect(),
            output_partition_columns: None,
            stream_inputs: Vec::new(),
        }
    }

    #[test]
    fn stub_executor_emits_one_row_matching_output_names() {
        let result = StubExecutor
            .execute(&plan_with_outputs(&["id", "name"]))
            .unwrap();
        assert_eq!(result.batches.len(), 1);
        let batch = &result.batches[0];
        assert_eq!(batch.num_columns(), 2);
        assert_eq!(batch.num_rows(), 1);
        assert_eq!(batch.schema().field(0).name(), "id");
        assert_eq!(batch.schema().field(1).name(), "name");
    }

    #[test]
    fn stub_executor_handles_empty_output() {
        let result = StubExecutor.execute(&plan_with_outputs(&[])).unwrap();
        assert!(result.batches.is_empty());
    }
}
