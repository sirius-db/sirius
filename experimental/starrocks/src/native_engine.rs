//! Execute CN-built plans through the public libSirius Rust API.
use std::{path::Path, sync::Mutex};

use anyhow::{Context as _, Result};
use sirius::{Bindings, Context, ContextConfigBuilder, Plan};

use crate::FragmentResult;

/// The public context is movable and requires exclusive access. Dispatch already runs
/// on blocking workers, so serialize the single CN engine there.
#[derive(Debug)]
pub(crate) struct NativeEngine {
    context: Mutex<Context>,
}

impl NativeEngine {
    pub(crate) fn new(config: Option<&Path>) -> Result<Self> {
        let builder = match config {
            Some(path) => ContextConfigBuilder::from_yaml(path)?,
            None => ContextConfigBuilder::new()?,
        };
        Ok(Self {
            context: Mutex::new(Context::create(&builder.build()?)?),
        })
    }

    pub(crate) fn execute(&self, plan: &Plan) -> Result<FragmentResult> {
        let mut context = self
            .context
            .lock()
            .map_err(|_| anyhow::anyhow!("native engine lock poisoned"))?;
        let prepared = context
            .prepare(plan, Bindings::local())
            .context("prepare native fragment")?;
        let mut started = prepared.start().context("start native fragment")?;
        let report = started
            .execution
            .wait()
            .context("execute native fragment")?;
        let mut batches = Vec::new();
        while let Some(batch) = started
            .reader
            .next_batch()
            .context("read native Arrow result")?
        {
            batches.push(batch);
        }
        tracing::info!(
            rows = report.rows,
            batches = batches.len(),
            "executed native StarRocks fragment"
        );
        Ok(FragmentResult::new(batches))
    }
}
