// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap as StdHashMap;

use quent_analyzer::{EntityHandle, entity::Id, fsm::FsmHandle};
use quent_query_engine_analyzer::{AnalyzerError, QueryEngineModel, Result};
use quent_query_engine_ui::{DataFlowTimelineBinned, QueryFilter};
use quent_resource::analysis::categorical::{CategoricalKey, CategoricalTimelineBuilder};
use quent_time::SpanNanoSec;
use quent_ui::{
    quantity::CapacityKind,
    timeline::categorical::{
        CategoricalDecl, CategoricalSeries, CategoricalTimelineRequest, DimensionKeyDecl,
        MeasureDecl,
    },
};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use uuid::Uuid;

use crate::{
    activity::{Activity, Task},
    model::SiriusModel,
    quantity::QUANTITY_BYTES,
    schema::{self, data_batch::DataBatchTransitionHandle},
};

/// Synthetic series: the memory reservation tasks hold while
/// preparing/computing (may overlap the input batches' resident bytes).
const TASK_WORKING_SPACE_STATE: &str = "task_working_space";
/// Counts physical batches, task reservations, or associated inputs by state.
const MEASURE_COUNT: &str = "count";
/// Bytes in overlapping physical, associated-input, and reservation layers.
const MEASURE_BYTES: &str = "bytes";
const MEASURE_RATE: &str = "input_bytes_per_sec";
const UNKNOWN_DIMENSION: &str = "UNKNOWN";
const IN_TRANSIT_DIMENSION: &str = "IN_TRANSIT";

/// Display order for memory-space dimension keys: GPU, HOST, DISK, other tiers, then the
/// synthetic IN_TRANSIT and UNKNOWN keys; ties break by device id, then label. Labels follow
/// cucascade's `memory_space::to_string()`: `memory_space(tier=GPU, device_id=0, limit=…)`.
pub(crate) fn memory_space_rank(label: &str) -> (u8, u64, &str) {
    let field = |key: &str| {
        label
            .split_once(key)
            .and_then(|(_, rest)| rest.split([',', ')']).next())
            .map(str::trim)
    };
    let tier = match label {
        IN_TRANSIT_DIMENSION => 4,
        UNKNOWN_DIMENSION => 5,
        _ => match field("tier=") {
            Some("GPU") => 0,
            Some("HOST") => 1,
            Some("DISK") => 2,
            _ => 3,
        },
    };
    let device_id = field("device_id=")
        .and_then(|id| id.parse().ok())
        .unwrap_or(u64::MAX);
    (tier, device_id, label)
}

#[derive(Clone, Copy)]
enum BatchMeasures {
    Neither,
    Count,
    Bytes,
    Both,
}

impl BatchMeasures {
    fn count(self) -> bool {
        matches!(self, Self::Count | Self::Both)
    }
    fn bytes(self) -> bool {
        matches!(self, Self::Bytes | Self::Both)
    }
}

/// Attribute one task phase to its distinct physical input batches.
/// A producer may be outside the selected query; batch numbers resolve on the task's
/// worker (see `SiriusModel::data_batch_on_worker`), and ambiguous numbers stay unresolved.
struct BatchAttribution<'a, 'b> {
    model: &'a SiriusModel,
    space_names: &'b HashMap<Uuid, &'a str>,
    pipeline_id: Uuid,
    /// Worker of `pipeline_id`, resolved once per task rather than once per batch id.
    worker_id: Option<Id<schema::Worker>>,
    state: &'a str,
    measures: BatchMeasures,
}

impl<'a> BatchAttribution<'a, '_> {
    fn push_count(
        &self,
        builder: &mut CategoricalTimelineBuilder<Uuid, &'a str, &'a str, &'a str>,
        span: SpanNanoSec,
        dimension: &'a str,
    ) {
        if self.measures.count() && span.duration() > 0 {
            builder.push(
                CategoricalKey {
                    series: self.pipeline_id,
                    measure: MEASURE_COUNT,
                    state: self.state,
                    dimension,
                },
                span,
                1.0,
            );
        }
    }

    fn push(
        &self,
        builder: &mut CategoricalTimelineBuilder<Uuid, &'a str, &'a str, &'a str>,
        span: SpanNanoSec,
        ids: &[u64],
    ) -> Result<()> {
        let mut seen = HashSet::default();
        for &number in ids {
            if !seen.insert(number) {
                continue;
            }
            let batch = self.model.data_batch_on_worker(self.worker_id, number);
            let Some(batch) = batch else {
                self.push_count(builder, span, UNKNOWN_DIMENSION);
                continue;
            };

            let mut covered_until = span.start();
            for state in batch.states() {
                let batch_span = state.span();
                let Some(overlap) = span.intersection(&batch_span) else {
                    continue;
                };
                if overlap.start() > covered_until {
                    self.push_count(
                        builder,
                        SpanNanoSec::try_new(covered_until, overlap.start())?,
                        UNKNOWN_DIMENSION,
                    );
                }
                covered_until = covered_until.max(overlap.end());

                let (dimension, bytes) = match state.opening_transition() {
                    DataBatchTransitionHandle::Stationary(event) => {
                        let memory = event.memory();
                        (
                            self.space_names
                                .get(&memory.target)
                                .copied()
                                .unwrap_or(UNKNOWN_DIMENSION),
                            Some(memory.data.bytes),
                        )
                    }
                    DataBatchTransitionHandle::InTransit(_) => (IN_TRANSIT_DIMENSION, None),
                    _ => (UNKNOWN_DIMENSION, None),
                };
                self.push_count(builder, overlap, dimension);
                if self.measures.bytes()
                    && let Some(bytes) = bytes
                    && bytes > 0
                {
                    builder.push(
                        CategoricalKey {
                            series: self.pipeline_id,
                            measure: MEASURE_BYTES,
                            state: self.state,
                            dimension,
                        },
                        overlap,
                        bytes as f64,
                    );
                }
            }
            if covered_until < span.end() {
                self.push_count(
                    builder,
                    SpanNanoSec::try_new(covered_until, span.end())?,
                    UNKNOWN_DIMENSION,
                );
            }
        }
        Ok(())
    }
}

pub(super) fn build(
    model: &SiriusModel,
    request: CategoricalTimelineRequest<QueryFilter>,
) -> Result<DataFlowTimelineBinned> {
    let query_id = request.app_params.query_id.into();
    let epoch = model.query_epoch(query_id)?;
    let config = request.config.try_into_binned_span(epoch)?;

    // Empty means all measures; unknown names are errors.
    if let Some(unknown) = request
        .measures
        .iter()
        .find(|m| *m != MEASURE_COUNT && *m != MEASURE_BYTES && *m != MEASURE_RATE)
    {
        return Err(AnalyzerError::Validation(format!(
            "unknown measure '{unknown}'; declared measures are '{MEASURE_COUNT}', '{MEASURE_BYTES}', and '{MEASURE_RATE}'"
        )));
    }
    let want =
        |name: &str| request.measures.is_empty() || request.measures.iter().any(|m| m == name);
    let want_count = want(MEASURE_COUNT);
    let want_bytes = want(MEASURE_BYTES);
    let batch_measures = match (want_count, want_bytes) {
        (true, true) => BatchMeasures::Both,
        (true, false) => BatchMeasures::Count,
        (false, true) => BatchMeasures::Bytes,
        (false, false) => BatchMeasures::Neither,
    };

    let view = model.query_view(query_id)?;

    // The schema supplies display labels, not stable tier codes.
    let space_names: HashMap<Uuid, &str> = model
        .resources()
        .filter(|r| matches!(r, schema::SiriusEntityId::MemorySpace(_)))
        .filter_map(|r| model.resource_instance_name(r).map(|name| (r.uuid(), name)))
        .collect();
    let mut builder = CategoricalTimelineBuilder::new(config);
    let mut push_space = |operator_id: Uuid,
                          state: &'static str,
                          span: SpanNanoSec,
                          claim: crate::activity::Claim| {
        let Some(&dimension) = space_names.get(&claim.resource.uuid()) else {
            return;
        };
        let key = |measure| CategoricalKey {
            series: operator_id,
            measure,
            state,
            dimension,
        };
        if want_count {
            builder.push(key(MEASURE_COUNT), span, 1.0);
        }
        if want_bytes {
            let bytes: u64 = claim
                .capacities
                .iter()
                .filter(|c| c.capacity == QUANTITY_BYTES)
                .map(|c| c.value)
                .sum();
            if bytes > 0 {
                builder.push(key(MEASURE_BYTES), span, bytes as f64);
            }
        }
    };
    for task in view.tasks() {
        let id = task.parent_id().expect("validated task").uuid();
        for (_, span, claim) in task.usages() {
            push_space(id, TASK_WORKING_SPACE_STATE, span, claim);
        }
    }
    for batch in view.produced_batches() {
        let id = batch.parent_id().expect("validated batch").uuid();
        for (state, span, claim) in batch.usages() {
            if state == "stationary" {
                push_space(id, state, span, claim);
            }
        }
    }
    for task in view.tasks() {
        let operator = task.parent_id().expect("validated task");
        let pipeline_id = operator.uuid();
        let worker_id = model.pipeline_worker_id(operator);
        let mut first = true;
        for state in task.states() {
            let schema::task::TaskTransitionHandle::Computing(compute) = state.opening_transition()
            else {
                continue;
            };
            let span = state.span();
            if want_count || want_bytes {
                let attribution = BatchAttribution {
                    model,
                    space_names: &space_names,
                    pipeline_id,
                    worker_id,
                    state: "computing",
                    measures: batch_measures,
                };
                if first {
                    let precompute = BatchAttribution {
                        state: "precompute",
                        ..attribution
                    };
                    precompute.push(
                        &mut builder,
                        SpanNanoSec::try_new(task.earliest_timestamp(), span.start())?,
                        compute.input_batch_ids(),
                    )?;
                    first = false;
                }
                attribution.push(&mut builder, span, compute.input_batch_ids())?;
            }
            if want(MEASURE_RATE) && span.duration() > 0 {
                let dimension = space_names
                    .get(&compute.reservation().target)
                    .copied()
                    .unwrap_or(UNKNOWN_DIMENSION);
                builder.push(
                    CategoricalKey {
                        series: pipeline_id,
                        measure: MEASURE_RATE,
                        state: "computing",
                        dimension,
                    },
                    span,
                    *compute.input_bytes() as f64 / quent_time::to_secs(span.duration()),
                );
            }
        }
    }
    // Pivot into per-operator series; all-zero series are omitted.
    let mut operators: StdHashMap<Uuid, CategoricalSeries> = StdHashMap::new();
    for (key, bins) in builder.build().data {
        if bins.iter().all(|v| *v == 0.0) {
            continue;
        }
        operators
            .entry(key.series)
            .or_default()
            .values
            .entry(key.measure.to_owned())
            .or_default()
            .entry(key.state.to_owned())
            .or_default()
            .insert(key.dimension.to_owned(), bins);
    }

    let present_spaces: HashSet<&str> = space_names
        .values()
        .copied()
        .chain([UNKNOWN_DIMENSION, IN_TRANSIT_DIMENSION])
        .collect();
    let mut ordered_spaces: Vec<&str> = present_spaces.into_iter().collect();
    ordered_spaces.sort_unstable_by_key(|&label| memory_space_rank(label));
    let dimension_keys: Vec<DimensionKeyDecl> = ordered_spaces
        .into_iter()
        .map(|tier| DimensionKeyDecl {
            key: tier.to_owned(),
            display_name: tier.to_owned(),
        })
        .collect();

    let mut measures = Vec::new();
    if want_count {
        measures.push(MeasureDecl {
            name: MEASURE_COUNT.to_owned(),
            display_name: "Batches / task reservations".to_owned(),
            quantity: "unit".to_owned(),
            kind: CapacityKind::Occupancy,
        });
    }
    if want_bytes {
        measures.push(MeasureDecl {
            name: MEASURE_BYTES.to_owned(),
            display_name: "Attributed bytes (overlapping layers)".to_owned(),
            quantity: QUANTITY_BYTES.to_owned(),
            kind: CapacityKind::Occupancy,
        });
    }
    if want(MEASURE_RATE) {
        measures.push(MeasureDecl {
            name: MEASURE_RATE.to_owned(),
            display_name: "Input processing rate".to_owned(),
            quantity: QUANTITY_BYTES.to_owned(),
            kind: CapacityKind::Rate,
        });
    }

    Ok(DataFlowTimelineBinned {
        config: config.try_to_secs_relative(epoch)?,
        decl: CategoricalDecl {
            entity_type_name: Task::type_name().to_owned(),
            dimension_name: "Memory space".to_owned(),
            dimension_keys,
            measures,
            default_measure: Some(
                if want(MEASURE_RATE) {
                    MEASURE_RATE
                } else if want_bytes {
                    MEASURE_BYTES
                } else {
                    MEASURE_COUNT
                }
                .to_owned(),
            ),
        },
        operators,
    })
}
