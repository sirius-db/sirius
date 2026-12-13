//! Execution of a translated fragment into Arrow result batches.
//!
//! The engine→CN result interchange is the Arrow C Data Interface (see the `SiriusExecutor`
//! TODO). Today a [`StubExecutor`] stands in for the GPU engine so the StarRocks dispatch and
//! result-return plumbing can be exercised end to end without a build tree or a GPU.

use std::sync::Arc;

use arrow_array::{ArrayRef, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use starrocks_plan_translator::TranslatedPlan;

use crate::lake_submit::{self, Completion, QueueUsage, Submission, SubmissionObserver};

/// Output of executing one plan fragment: Arrow batches matching the fragment output schema.
#[derive(Clone, Debug)]
pub struct FragmentResult {
    /// Result batches in fragment output order. Empty for a fragment with no output columns.
    pub(crate) batches: Vec<RecordBatch>,
    /// The result's share of the bound on results that wait to be delivered. It is given back
    /// when the last copy of the result is dropped.
    #[cfg_attr(not(feature = "sirius-engine"), allow(dead_code))]
    pub(crate) parked: Option<Arc<lake_submit::Reservation>>,
}

impl FragmentResult {
    /// Builds a result from its output batches (in fragment output order).
    pub fn new(batches: Vec<RecordBatch>) -> Self {
        Self {
            batches,
            parked: None,
        }
    }

    /// The result batches in fragment output order.
    pub fn batches(&self) -> &[RecordBatch] {
        &self.batches
    }

    /// A share of the bound of waiting results for `bytes` that are kept after this result is
    /// dropped: what the result was encoded into. `Ok(None)` for a result of an executor that
    /// has no such bound; `Err` when the bytes do not fit.
    pub(crate) fn retain(&self, bytes: usize) -> Result<Option<lake_submit::Reservation>, ()> {
        match &self.parked {
            None => Ok(None),
            Some(share) => share.ledger().reserve_parked(bytes).map(Some).ok_or(()),
        }
    }
}

/// Runs a translated fragment and returns its result batches.
///
/// This is intentionally a synchronous, fully-materializing seam for the single-fragment
/// milestone: `exec_plan_fragment` runs it to completion before returning, and `fetch_data` then
/// drains the buffered rows.
///
/// TODO(starrocks-execute): a real GPU executor should not block dispatch on full materialization.
/// Evolve this into a streaming contract — dispatch registers a running fragment and returns after
/// startup, the executor pushes Arrow batches (e.g. via an Arrow C stream) into a bounded channel
/// the `ResultStore` drains, and execution is cancellable from `cancel_plan_fragment`. Large/slow
/// result queries then stream through `fetch_data` instead of risking dispatch-time timeout/OOM.
pub trait FragmentExecutor: std::fmt::Debug + Send + Sync {
    /// Executes `translated`, a plan without declared scans, and returns its Arrow result
    /// batches.
    fn execute(&self, translated: &TranslatedPlan) -> Result<FragmentResult, String>;
    /// Runs a plan with declared scans and blocks until it ended.
    fn submit(&self, submission: Submission) -> Completion;

    /// As [`FragmentExecutor::submit`], and tells `observer` when the submission is admitted
    /// to the queue and when it is accepted. An executor that does not tell says nothing
    /// before its completion.
    fn submit_observed(
        &self,
        submission: Submission,
        _observer: Arc<dyn SubmissionObserver>,
    ) -> Completion {
        self.submit(submission)
    }
    /// What the executor holds on behalf of submissions now.
    fn usage(&self) -> QueueUsage;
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
            return Ok(FragmentResult::new(Vec::new()));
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
        Ok(FragmentResult::new(vec![batch]))
    }

    /// The stub has no engine: it accepts no declared scan and holds nothing.
    fn submit(&self, _submission: Submission) -> Completion {
        Completion::Refused(lake_submit::lake_disabled())
    }

    fn usage(&self) -> QueueUsage {
        QueueUsage::default()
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
            lake_scans: Vec::new(),
            store_properties: Vec::new(),
            raw_ranges: Vec::new(),
            output_stream: None,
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
