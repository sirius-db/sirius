// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap as StdHashMap;

use quent_analyzer::{EntityHandle, entity::Id};
use quent_query_engine_analyzer::{AnalyzerError, QueryEngineModel, Result as QueryEngineResult};
use quent_query_engine_ui::{OperatorFilter, QueryFilter};
use quent_resource::analysis::{
    CapacityDecl, ResourceTimeline, ResourceTimelineBuilder, ResourceTimelineByKey,
    ResourceTimelineByKeyBuilder, UnknownCapacity,
};
use quent_time::{SpanNanoSec, TimeNanoSec, TimeUnixNanoSec, bin::BinnedSpan, to_nanosecs};
use quent_ui::{
    fsm::FiniteStateMachine,
    timeline::{
        request::{
            BulkChunkedTimelineRequest, BulkTimelineRequest, EntityFilter, SingleTimelineRequest,
            TimelineRequest,
        },
        response::{
            BulkChunkedTimelinesResponse, BulkTimelinesResponse, BulkTimelinesResponseEntry,
            ResourceTimeline as UiResourceTimeline, ResourceTimelineBinned,
            ResourceTimelineBinnedByState, SingleTimelineResponse,
        },
    },
};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use smallvec::SmallVec;
use uuid::Uuid;

use crate::{
    DataBatch, Task, activity::Activity, model::SiriusModel, operator_ids, schema, ui,
    view::SiriusModelQueryView,
};

type MatchesEntry<'a> = dyn Fn(Option<&str>, &HashSet<Id<schema::Operator>>) -> bool + 'a;

struct BulkEntry<B> {
    entry_id: String,
    builders: B,
    // Chunked requests use the same set of windows for every entry.
    window: Option<SpanNanoSec>,
    entity_type: Option<String>,
    resource_id_filter: HashSet<Uuid>,
    operator_ids: HashSet<Id<schema::Operator>>,
}

fn entity_filter_error(entry: &TimelineRequest<OperatorFilter>) -> Option<AnalyzerError> {
    let filter = match entry {
        TimelineRequest::Resource(r) => &r.entity_filter,
        TimelineRequest::ResourceGroup(rg) => &rg.entity_filter,
    };
    let name = filter.entity_type_name.as_deref()?;
    (name != Task::type_name() && name != DataBatch::type_name())
        .then(|| AnalyzerError::UnknownEntityType(name.to_owned()))
}

pub(super) fn single(
    model: &SiriusModel,
    request: SingleTimelineRequest<QueryFilter, OperatorFilter>,
) -> QueryEngineResult<SingleTimelineResponse> {
    if let Some(error) = entity_filter_error(&request.entry) {
        return Err(error);
    }
    let response = bulk(
        model,
        BulkTimelineRequest {
            app_params: request.app_params,
            entries: [(String::new(), request.entry)].into(),
        },
    )?;
    match response.entries.into_values().next() {
        Some(BulkTimelinesResponseEntry::Ok { config, data, .. }) => {
            Ok(SingleTimelineResponse { config, data })
        }
        Some(BulkTimelinesResponseEntry::Error { message }) => {
            Err(AnalyzerError::Validation(message))
        }
        None => Err(AnalyzerError::Validation(
            "missing timeline response".into(),
        )),
    }
}

pub(super) fn bulk(
    model: &SiriusModel,
    request: BulkTimelineRequest<QueryFilter, OperatorFilter>,
) -> QueryEngineResult<BulkTimelinesResponse> {
    let query_id = request.app_params.query_id.into();
    let epoch = model.query_epoch(query_id)?;
    let view = model.query_view(query_id)?;
    let visible = view.visible_resource_tree_ids();

    let mut entries = StdHashMap::with_capacity(request.entries.len());
    let mut plain_entries = Vec::new();
    let mut per_state_entries = Vec::new();
    let mut window: Option<SpanNanoSec> = None;

    for (entry_id, entry) in request.entries {
        if let Some(error) = entity_filter_error(&entry) {
            entries.insert(
                entry_id,
                BulkTimelinesResponseEntry::Error {
                    message: error.to_string(),
                },
            );
            continue;
        }
        let entry_config = entry.config().try_into_binned_span(epoch)?;
        window = Some(window.map_or(entry_config.span, |span| span.extend(&entry_config.span)));
        let prep = try_prepare_bulk_entry(model, entry, &visible)?;
        if prep.entity_filter.entity_type_name.is_some() {
            let builder = prep.per_state_builder(entry_config)?;
            per_state_entries.push(prep.with_builders(
                entry_id,
                [builder],
                Some(entry_config.span),
            ));
        } else {
            let builder = prep.plain_builder(entry_config)?;
            plain_entries.push(prep.with_builders(entry_id, [builder], Some(entry_config.span)));
        }
    }

    populate_bulk_entries(
        model,
        &view,
        &mut plain_entries,
        &mut per_state_entries,
        window.as_slice(),
    )?;

    for entry in plain_entries {
        let [builder] = entry.builders;
        entries.insert(
            entry.entry_id,
            timeline_to_ui(model, builder.build(), epoch)?,
        );
    }
    for entry in per_state_entries {
        let [builder] = entry.builders;
        entries.insert(
            entry.entry_id,
            timeline_to_ui_keyed(model, builder.build(), epoch)?,
        );
    }

    Ok(BulkTimelinesResponse { entries })
}

pub(super) fn bulk_chunked(
    model: &SiriusModel,
    request: BulkChunkedTimelineRequest<QueryFilter, OperatorFilter>,
) -> QueryEngineResult<BulkChunkedTimelinesResponse> {
    let query_id = request.app_params.query_id.into();
    let epoch = model.query_epoch(query_id)?;
    if request.entries.is_empty() {
        return Ok(BulkChunkedTimelinesResponse {
            entries: StdHashMap::new(),
        });
    }
    let view = model.query_view(query_id)?;
    let visible = view.visible_resource_tree_ids();
    let configs = request
        .configs
        .into_iter()
        .map(|config| config.try_into_binned_span(epoch))
        .collect::<Result<Vec<_>, _>>()?;

    let mut entries = StdHashMap::with_capacity(request.entries.len());
    let mut plain_entries = Vec::new();
    let mut per_state_entries = Vec::new();

    for (entry_id, entry) in request.entries {
        if let Some(error) = entity_filter_error(&entry) {
            let errors = configs
                .iter()
                .map(|_| BulkTimelinesResponseEntry::Error {
                    message: error.to_string(),
                })
                .collect();
            entries.insert(entry_id, errors);
            continue;
        }
        let prep = try_prepare_bulk_entry(model, entry, &visible)?;
        if prep.entity_filter.entity_type_name.is_some() {
            let mut builders = Vec::with_capacity(configs.len());
            for &config in &configs {
                builders.push(prep.per_state_builder(config)?);
            }
            per_state_entries.push(prep.with_builders(entry_id, builders, None));
        } else {
            let mut builders = Vec::with_capacity(configs.len());
            for &config in &configs {
                builders.push(prep.plain_builder(config)?);
            }
            plain_entries.push(prep.with_builders(entry_id, builders, None));
        }
    }

    let windows: Vec<_> = configs.into_iter().map(|config| config.span).collect();
    populate_bulk_entries(
        model,
        &view,
        &mut plain_entries,
        &mut per_state_entries,
        &windows,
    )?;

    for entry in plain_entries {
        let mut timelines = Vec::with_capacity(entry.builders.len());
        for builder in entry.builders {
            timelines.push(timeline_to_ui(model, builder.build(), epoch)?);
        }
        entries.insert(entry.entry_id, timelines);
    }
    for entry in per_state_entries {
        let mut timelines = Vec::with_capacity(entry.builders.len());
        for builder in entry.builders {
            timelines.push(timeline_to_ui_keyed(model, builder.build(), epoch)?);
        }
        entries.insert(entry.entry_id, timelines);
    }

    Ok(BulkChunkedTimelinesResponse { entries })
}

struct BulkEntryPrep {
    capacities: &'static [CapacityDecl],
    resource_id_filter: HashSet<Uuid>,
    entity_filter: EntityFilter,
    operator_ids: HashSet<Id<schema::Operator>>,
    long_entities_threshold: Option<TimeNanoSec>,
}

impl BulkEntryPrep {
    fn plain_builder(
        &self,
        config: BinnedSpan,
    ) -> quent_time::Result<ResourceTimelineBuilder<'static>> {
        ResourceTimelineBuilder::try_new(self.capacities, config, self.long_entities_threshold)
    }

    fn per_state_builder(
        &self,
        config: BinnedSpan,
    ) -> quent_time::Result<ResourceTimelineByKeyBuilder<'static, &'static str>> {
        ResourceTimelineByKeyBuilder::try_new(self.capacities, config, self.long_entities_threshold)
    }

    fn with_builders<B>(
        self,
        entry_id: String,
        builders: B,
        window: Option<SpanNanoSec>,
    ) -> BulkEntry<B> {
        BulkEntry {
            entry_id,
            builders,
            window,
            entity_type: self.entity_filter.entity_type_name,
            resource_id_filter: self.resource_id_filter,
            operator_ids: self.operator_ids,
        }
    }
}

/// Resolves the selected resources for a timeline entry.
fn try_prepare_bulk_entry(
    model: &SiriusModel,
    request: TimelineRequest<OperatorFilter>,
    visible: &HashSet<Uuid>,
) -> QueryEngineResult<BulkEntryPrep> {
    Ok(match request {
        TimelineRequest::Resource(r) if !visible.contains(&r.resource_id) => {
            return Err(AnalyzerError::InvalidId(r.resource_id));
        }
        TimelineRequest::Resource(r) => BulkEntryPrep {
            capacities: model.resource_capacities_of(r.resource_id)?,
            resource_id_filter: [r.resource_id].into_iter().collect(),
            entity_filter: r.entity_filter,
            operator_ids: operator_ids(r.application),
            long_entities_threshold: r.long_entities_threshold_s.map(to_nanosecs),
        },
        TimelineRequest::ResourceGroup(rg) => {
            let capacities = model.resource_capacities(&rg.resource_type_name)?;
            let resource_ids = model.resource_ids_of_type(
                rg.resource_group_id,
                &rg.resource_type_name,
                Some(visible),
            )?;
            BulkEntryPrep {
                capacities,
                resource_id_filter: resource_ids,
                entity_filter: rg.entity_filter,
                operator_ids: operator_ids(rg.app_params),
                long_entities_threshold: rg.long_entities_threshold_s.map(to_nanosecs),
            }
        }
    })
}

fn populate_bulk_entries<'a, Plain, PerState>(
    model: &SiriusModel,
    view: &SiriusModelQueryView,
    plain_entries: &mut [BulkEntry<Plain>],
    per_state_entries: &mut [BulkEntry<PerState>],
    windows: &[SpanNanoSec],
) -> QueryEngineResult<()>
where
    Plain: AsMut<[ResourceTimelineBuilder<'a>]>,
    PerState: AsMut<[ResourceTimelineByKeyBuilder<'a, &'a str>]>,
{
    let Some(window) = windows.iter().copied().reduce(|a, b| a.extend(&b)) else {
        return Ok(());
    };
    let plain_index = index_entries_by_resource(plain_entries);
    let per_state_index = index_entries_by_resource(per_state_entries);

    let mut chunks = SmallVec::<[_; 1]>::new();
    let mut populate =
        |id: Uuid,
         entity_span: SpanNanoSec,
         matches: &MatchesEntry<'_>,
         usages: &mut dyn Iterator<Item = (&'static str, SpanNanoSec, crate::activity::Claim)>|
         -> QueryEngineResult<()> {
            if !entity_span.intersects(&window) {
                return Ok(());
            }

            chunks.clear();
            for (i, chunk) in windows.iter().enumerate() {
                if entity_span.intersects(chunk) {
                    chunks.push((i, chunk));
                }
            }
            if chunks.is_empty() {
                return Ok(());
            }

            for (state_name, span, claim) in usages {
                let capacities = || claim.capacities.iter().copied();
                try_for_each_matching_builder(
                    plain_entries,
                    &plain_index,
                    claim.resource.uuid(),
                    matches,
                    span,
                    &chunks,
                    |builder| builder.try_push(id, span, capacities()),
                )?;
                try_for_each_matching_builder(
                    per_state_entries,
                    &per_state_index,
                    claim.resource.uuid(),
                    matches,
                    span,
                    &chunks,
                    |builder| builder.try_push(state_name, id, span, capacities()),
                )?;
            }
            Ok(())
        };
    for task in view.tasks() {
        populate(
            task.id().uuid(),
            task.time_span(),
            &|kind, ops| {
                kind.is_none_or(|k| k == Task::type_name())
                    && (ops.is_empty() || task.parent_id().is_some_and(|id| ops.contains(&id)))
            },
            &mut task.usages(),
        )?;
    }
    for batch in view.data_batches() {
        populate(
            batch.id().uuid(),
            batch.time_span(),
            &|kind, ops| {
                kind.is_none_or(|k| k == DataBatch::type_name()) && model.batch_matches(batch, ops)
            },
            &mut batch.usages(),
        )?;
    }
    Ok(())
}

fn entities_to_ui_fsm(
    model: &SiriusModel,
    ids: &[Uuid],
    epoch: TimeUnixNanoSec,
) -> QueryEngineResult<Vec<FiniteStateMachine>> {
    ids.iter()
        .map(|&id| {
            if let Some(task) = model.store.entity::<schema::Task>(id)? {
                ui::task_to_ui(model, task, epoch)
            } else {
                Ok(ui::batch_to_ui(
                    model.lookup::<schema::DataBatch>(id.into())?,
                    epoch,
                ))
            }
        })
        .collect()
}

/// Returns total resource usage with times relative to the query start.
fn timeline_to_ui(
    model: &SiriusModel,
    result: ResourceTimeline,
    epoch: TimeUnixNanoSec,
) -> QueryEngineResult<BulkTimelinesResponseEntry> {
    let config = result.config.try_to_secs_relative(epoch)?;
    let capacities_values = result
        .data
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();
    let long_fsms = entities_to_ui_fsm(model, &result.long_entities, epoch)?;
    let data = UiResourceTimeline::Binned(ResourceTimelineBinned {
        config,
        capacities_values,
        long_fsms,
    });
    Ok(BulkTimelinesResponseEntry::Ok {
        message: String::new(),
        config,
        data,
    })
}

/// Returns resource usage by state with times relative to the query start.
fn timeline_to_ui_keyed(
    model: &SiriusModel,
    result: ResourceTimelineByKey<&str>,
    epoch: TimeUnixNanoSec,
) -> QueryEngineResult<BulkTimelinesResponseEntry> {
    let config = result.config.try_to_secs_relative(epoch)?;
    let mut capacities_states_values = StdHashMap::new();
    for ((state_name, capacity_name), values) in result.data {
        capacities_states_values
            .entry(capacity_name.to_owned())
            .or_insert_with(StdHashMap::new)
            .insert(state_name.to_owned(), values);
    }
    let long_fsms = entities_to_ui_fsm(model, &result.long_entities, epoch)?;
    let data = UiResourceTimeline::BinnedByState(ResourceTimelineBinnedByState {
        config,
        capacities_states_values,
        long_fsms,
    });
    Ok(BulkTimelinesResponseEntry::Ok {
        message: String::new(),
        config,
        data,
    })
}

/// Returns the indices of the requests that include each resource.
fn index_entries_by_resource<B>(entries: &[BulkEntry<B>]) -> HashMap<Uuid, Vec<usize>> {
    let mut index = HashMap::<Uuid, Vec<usize>>::default();
    for (entry_idx, entry) in entries.iter().enumerate() {
        for &resource_id in &entry.resource_id_filter {
            index.entry(resource_id).or_default().push(entry_idx);
        }
    }
    index
}

fn try_for_each_matching_builder<B>(
    entries: &mut [BulkEntry<impl AsMut<[B]>>],
    index: &HashMap<Uuid, Vec<usize>>,
    resource_id: Uuid,
    matches: &MatchesEntry<'_>,
    claim_span: SpanNanoSec,
    chunks: &[(usize, &SpanNanoSec)],
    mut push: impl FnMut(&mut B) -> Result<(), UnknownCapacity>,
) -> QueryEngineResult<()> {
    for &idx in index.get(&resource_id).into_iter().flatten() {
        let entry = &mut entries[idx];
        if !matches(entry.entity_type.as_deref(), &entry.operator_ids) {
            continue;
        }
        let builders = entry.builders.as_mut();
        for &(chunk, chunk_window) in chunks {
            // A claim outside the window would allocate an all-zero series.
            let window = entry.window.as_ref().unwrap_or(chunk_window);
            if claim_span.intersection(window).is_some() {
                push(&mut builders[chunk]).map_err(AnalyzerError::from_source)?;
            }
        }
    }
    Ok(())
}
