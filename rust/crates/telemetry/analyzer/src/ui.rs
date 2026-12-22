// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provides Sirius analysis and entity conversions for the Quent UI.

use quent_analyzer::EntityHandle;
use quent_dynamic_attributes::DynamicAttribute;
use quent_events::Event;
use quent_query_engine_analyzer::{
    PlanParent, QueryEngineModel, Result, entities,
    ui::{UiAnalyzer, UiTimelineAnalyzer},
};
use quent_query_engine_ui::{
    self as query_engine_ui, DataFlowTimelineBinned, OperatorFilter, QueryBundle, QueryFilter,
};
use quent_time::{TimeUnixNanoSec, span::SpanUnixNanoSec, try_to_secs_relative};
use quent_ui::{
    fsm::FiniteStateMachine,
    timeline::{
        categorical::CategoricalTimelineRequest,
        request::{BulkChunkedTimelineRequest, BulkTimelineRequest, SingleTimelineRequest},
        response::{BulkChunkedTimelinesResponse, BulkTimelinesResponse, SingleTimelineResponse},
    },
};
use uuid::Uuid;

use crate::{
    DataBatch, Task,
    activity::Activity,
    data_flow, domain,
    model::SiriusModel,
    operator_ids, quantity, query_bundle, resource_timeline,
    schema::{
        self, SiriusEvent, SiriusStore, data_batch::DataBatchEvents, engine::EngineEvents,
        operator::OperatorEvents, plan::PlanEvents, port::PortEvents, query::QueryEvents,
        query_group::QueryGroupEvents, worker::WorkerEvents,
    },
};

pub struct SiriusUiAnalyzer {
    pub model: SiriusModel,
}

impl UiAnalyzer for SiriusUiAnalyzer {
    type Event = SiriusEvent;
    type Model = SiriusModel;

    fn extract_engine(
        engine_id: Uuid,
        events: impl Iterator<Item = Event<SiriusEvent>>,
    ) -> Result<quent_query_engine_ui::Engine> {
        for event in events {
            if let SiriusEvent::Engine(schema::EngineEvent::Init { label }) = event.data {
                return Ok(quent_query_engine_ui::Engine {
                    id: engine_id,
                    start_time_unix_ns: Some(event.timestamp),
                    duration_s: None,
                    instance_name: label,
                    implementation: None,
                    custom_attributes: Vec::new(),
                });
            }
        }
        Ok(quent_query_engine_ui::Engine::new(engine_id))
    }

    fn query_initial_group_by_attribute(&self) -> Option<String> {
        Some(QUERY_GROUP_ATTRIBUTE.into())
    }

    fn try_new(engine_id: Uuid, events: impl Iterator<Item = Event<SiriusEvent>>) -> Result<Self> {
        let store = SiriusStore::try_from_events(events)?;
        let model = SiriusModel::try_new(engine_id.into(), store)?;

        Ok(Self { model })
    }

    fn engine(&self) -> Result<query_engine_ui::Engine> {
        Ok(engine_to_ui(self.model.engine_events()?))
    }

    fn queries(&self) -> Result<Vec<query_engine_ui::Query>> {
        self.model
            .store
            .entities::<schema::Query>()?
            .map(|query| query_to_ui(&self.model, query))
            .collect()
    }

    fn query_bundle(&self, query_id: Uuid) -> Result<QueryBundle> {
        query_bundle::build(&self.model, query_id)
    }

    fn query_engine_model(&self) -> &Self::Model {
        &self.model
    }

    fn list_entities(
        &self,
        request: quent_ui::entities::request::EntityListRequest<QueryFilter, OperatorFilter>,
    ) -> Result<query_engine_ui::EntityListResponse> {
        let query_id = request.app_params.query_id.into();
        let epoch = self.model.query_epoch(query_id)?;
        let entry = request.entry;
        let window = entry.window.try_into_span(epoch)?;
        let scope = entry
            .filter
            .scope
            .as_ref()
            .map(|scope| self.model.resolve_scope(scope))
            .transpose()?;
        let operator_ids = operator_ids(entry.application);

        let view = self.model.query_view(query_id)?;

        let query = entities::ListQuery {
            scope: scope.as_ref(),
            window,
            filter: &entry.filter,
            sort: entry.sort,
            page: entry.page,
            epoch,
        };
        if entry.filter.entity_type_name.as_deref() == Some(DataBatch::type_name()) {
            entities::list_entities(
                view.data_batches()
                    .filter(|batch| self.model.batch_matches(batch, &operator_ids)),
                |batch| {
                    batch
                        .usages()
                        .map(|(_, span, claim)| (claim.resource.uuid(), span))
                },
                |batch| {
                    self.model
                        .batch_operator(batch, &view.operators)
                        .map(|id| id.uuid())
                },
                |batch, epoch| Ok(batch_to_ui(batch, epoch)),
                query,
            )
        } else {
            entities::list_entities(
                view.tasks().filter(|task| {
                    operator_ids.is_empty()
                        || task
                            .parent_id()
                            .is_some_and(|id| operator_ids.contains(&id))
                }),
                |task| {
                    task.usages()
                        .map(|(_, span, claim)| (claim.resource.uuid(), span))
                },
                |task| task.parent_id().map(|id| id.uuid()),
                |task, epoch| task_to_ui(&self.model, task, epoch),
                query,
            )
        }
    }

    fn data_flow_timeline(
        &self,
        request: CategoricalTimelineRequest<QueryFilter>,
    ) -> Result<DataFlowTimelineBinned> {
        data_flow::build(&self.model, request)
    }
}

impl UiTimelineAnalyzer for SiriusUiAnalyzer {
    fn single_resource_timeline(
        &self,
        request: SingleTimelineRequest<QueryFilter, OperatorFilter>,
    ) -> Result<SingleTimelineResponse> {
        resource_timeline::single(&self.model, request)
    }

    fn bulk_resource_timeline(
        &self,
        request: BulkTimelineRequest<QueryFilter, OperatorFilter>,
    ) -> Result<BulkTimelinesResponse> {
        resource_timeline::bulk(&self.model, request)
    }

    fn bulk_chunked_resource_timeline(
        &self,
        request: BulkChunkedTimelineRequest<QueryFilter, OperatorFilter>,
    ) -> Result<BulkChunkedTimelinesResponse> {
        resource_timeline::bulk_chunked(&self.model, request)
    }
}

pub(crate) const QUERY_GROUP_ATTRIBUTE: &str = "query_group";

pub(crate) fn task_to_ui(
    model: &SiriusModel,
    task: &Task,
    epoch: TimeUnixNanoSec,
) -> Result<FiniteStateMachine> {
    let pipeline = model.lookup(task.parent_id().expect("validated task"))?;
    Ok(task.ui_fsm(
        epoch,
        format!("task-{}", task.id().uuid()),
        pipeline.declaration().map(|e| e.label().as_str()),
    ))
}
pub(crate) fn batch_to_ui(batch: &DataBatch, epoch: TimeUnixNanoSec) -> FiniteStateMachine {
    let number = batch
        .constructed()
        .expect("validated batch")
        .data_batch_id();
    batch.ui_fsm(epoch, format!("batch-{number}"), None)
}
pub(crate) fn engine_to_ui(engine: impl EngineEvents) -> query_engine_ui::Engine {
    query_engine_ui::Engine {
        id: engine.id().uuid(),
        start_time_unix_ns: Some(engine.earliest_timestamp()),
        duration_s: None,
        instance_name: engine.init().label().clone(),
        implementation: None,
        custom_attributes: Vec::new(),
    }
}
pub(crate) fn worker_to_ui(worker: impl WorkerEvents) -> query_engine_ui::Worker {
    let init = worker.init();
    query_engine_ui::Worker {
        id: worker.id().uuid(),
        parent_engine_id: Some(init.parent_engine_id().target),
        instance_name: Some(format!("{}-{}", init.tag(), init.process_id())),
        start_unix_ns: Some(worker.earliest_timestamp()),
        end_unix_ns: None,
    }
}
pub(crate) fn query_to_ui(
    model: &SiriusModel,
    query: impl QueryEvents,
) -> Result<query_engine_ui::Query> {
    let init = query.init().expect("validated query");
    let group = model.lookup::<schema::QueryGroup>(init.query_group_id().into())?;
    let epoch = query.earliest_timestamp();
    let relative = |timestamp| try_to_secs_relative(timestamp, epoch);
    Ok(query_engine_ui::Query {
        id: query.id().uuid(),
        instance_name: Some(init.instance_name().clone()),
        custom_attributes: vec![DynamicAttribute::string(
            QUERY_GROUP_ATTRIBUTE,
            group.declaration().label().clone(),
        )],
        start_unix_ns: Some(epoch),
        planning_s: query
            .planning()
            .map(|event| relative(event.timestamp()))
            .transpose()?,
        executing_s: query
            .executing()
            .map(|event| relative(event.timestamp()))
            .transpose()?,
        completed_s: query
            .finished()
            .map(|event| relative(event.timestamp()))
            .transpose()?,
    })
}

/// Returns the plan for the UI with its parent plan ID, or its query ID
/// for a root plan.
pub(crate) fn plan_to_ui(events: &impl PlanEvents) -> query_engine_ui::Plan {
    let plan = domain::plan(events);
    query_engine_ui::Plan {
        id: plan.id.uuid(),
        instance_name: Some(events.declaration().label().clone()),
        parent: Some(match plan.parent {
            PlanParent::Query(id) => id.uuid(),
            PlanParent::Plan(id) => id.uuid(),
        }),
        worker_id: plan.worker_id.map(|id| id.uuid()),
        edges: domain::plan_edges(events)
            .map(|edge| query_engine_ui::Edge {
                source: edge.source.uuid(),
                target: edge.target.uuid(),
            })
            .collect(),
    }
}

/// Returns the operator details with activity times relative to `epoch`.
/// Statistics retain their recorded order, including repeated names.
pub(crate) fn operator_to_ui(
    events: &impl OperatorEvents,
    active_span: Option<SpanUnixNanoSec>,
    epoch: TimeUnixNanoSec,
) -> query_engine_ui::Operator {
    let operator = domain::operator(events);
    let declaration = events.declaration();
    query_engine_ui::Operator {
        id: operator.id.uuid(),
        plan_id: operator.plan_id.map(|id| id.uuid()),
        parent_operator_ids: operator
            .parent_operator_ids
            .into_iter()
            .map(|id| id.uuid())
            .collect(),
        instance_name: declaration.map(|event| event.label().clone()),
        operator_type_name: operator.operator_type_name.map(str::to_owned),
        custom_attributes: declaration
            .map(|event| event.custom_attributes().0.clone())
            .unwrap_or_default(),
        statistics: events
            .statistics()
            .map(|event| query_engine_ui::OperatorStatistics {
                custom_statistics: event
                    .custom_attributes()
                    .iter()
                    .map(quantity::operator_statistic)
                    .collect(),
            }),
        active_span: active_span.and_then(|span| span.try_to_secs_relative(epoch).ok()),
    }
}

/// Returns the port details for the UI, including any recorded statistics.
pub(crate) fn port_to_ui(events: &impl PortEvents) -> query_engine_ui::Port {
    let port = domain::port(events);
    query_engine_ui::Port {
        id: port.id.uuid(),
        operator_id: port.operator_id.map(|id| id.uuid()),
        instance_name: events.declaration().map(|event| event.label().clone()),
        statistics: events
            .statistics()
            .map(|event| query_engine_ui::PortStatistics {
                custom_statistics: event.custom_attributes().0.clone(),
            }),
    }
}
