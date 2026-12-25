// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use quent_analyzer::{EntityHandle, entity::Id};
use quent_events::EventModel;
use quent_query_engine_analyzer::{AnalyzerError, QueryEngineModel, Result, ui::plan_tree_to_ui};
use quent_query_engine_ui::{QueryBundle, QueryEntities};
use quent_time::to_secs;
use quent_ui::resource::{Resource, ResourceGroup, ResourceTypePresentation};
use rustc_hash::FxHashSet as HashSet;
use tracing::debug;
use uuid::Uuid;

use crate::{
    DataBatch, Task,
    model::SiriusModel,
    quantity,
    schema::{self, Sirius},
    ui::{engine_to_ui, operator_to_ui, plan_to_ui, port_to_ui, query_to_ui, worker_to_ui},
};

pub(super) fn build(model: &SiriusModel, query_id: Uuid) -> Result<QueryBundle> {
    debug!("building a view of the selected query");
    let query = model.lookup::<schema::Query>(query_id.into())?;
    let view = model.query_view(query.id())?;
    let span = query.time_span();
    let epoch = span.start();
    let duration_s = to_secs(span.duration());

    debug!("converting query engine entities to their corresponding UI types");
    let engine = engine_to_ui(model.engine_events()?);
    let query = query_to_ui(model, query)?;
    let workers = view
        .workers()
        .map(|worker| (worker.id().uuid(), worker_to_ui(worker)))
        .collect();
    let plans = view
        .plan_events()
        .map(|plan| (plan.id().uuid(), plan_to_ui(&plan)))
        .collect();
    let operators = view
        .operator_events()
        .map(|operator| {
            let id = operator.id();
            let span = model.operator_active_span(id);
            (id.uuid(), operator_to_ui(&operator, span, epoch))
        })
        .collect::<HashMap<_, _>>();
    let ports = view
        .port_events()
        .map(|port| (port.id().uuid(), port_to_ui(&port)))
        .collect();
    let unique_operator_names = operators
        .values()
        .filter_map(|operator| operator.operator_type_name.as_deref())
        .collect::<HashSet<_>>()
        .into_iter()
        .map(str::to_owned)
        .collect();

    debug!("converting Sirius entities to type-erased resources and resource groups for the UI");
    let visible = view.visible_resource_tree_ids();
    let resources = model
        .resources()
        .filter(|r| visible.contains(&r.uuid()))
        .map(|resource| {
            let id = resource.uuid();
            let parent_group_id = model.parent_id(resource).ok_or_else(|| {
                AnalyzerError::Validation(format!("resource {id} is the Reference Tree root"))
            })?;
            Ok((
                id,
                Resource {
                    id,
                    type_name: resource.type_name().to_owned(),
                    instance_name: model
                        .resource_instance_name(resource)
                        .unwrap_or_default()
                        .to_owned(),
                    parent_group_id,
                },
            ))
        })
        .collect::<Result<_>>()?;
    let resource_types = model
        .resource_types
        .iter()
        .map(|(&name, capacities)| {
            let presentation = ResourceTypePresentation {
                schema_path: name.to_owned(),
                // Capacity names match the quantity keys.
                capacity_quantities: capacities
                    .iter()
                    .map(|capacity| (capacity.name.to_owned(), capacity.name.to_owned()))
                    .collect(),
                display_order: model.fsm_display_order([name]),
            };
            (name.to_owned(), presentation)
        })
        .collect();
    let resource_groups = model
        .resource_groups()
        .filter(|r| visible.contains(&r.uuid()))
        .map(|group| {
            let id = group.uuid();
            (
                id,
                ResourceGroup {
                    id,
                    type_name: group.type_name().to_owned(),
                    instance_name: model
                        .resource_instance_name(group)
                        .unwrap_or_default()
                        .to_owned(),
                    parent_group_id: model.parent_id(group),
                },
            )
        })
        .collect();
    let resource_group_types = model
        .resource_group_types
        .iter()
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();

    let mut recorded_fsm_paths = Vec::new();
    if view.tasks().next().is_some() {
        recorded_fsm_paths.push(Task::type_name().to_owned());
    }
    if view.data_batches().next().is_some() {
        recorded_fsm_paths.push(DataBatch::type_name().to_owned());
    }

    let entities = QueryEntities {
        engine,
        query,
        workers,
        plans,
        operators,
        ports,
        resource_types,
        resources,
        resource_groups,
        resource_group_types,
        recorded_fsm_paths,
    };

    debug!("building the UI resource tree for the selected query");
    let resource_tree = model.resource_tree_ui(&visible)?;

    Ok(QueryBundle {
        query_id,
        entities,
        plan_tree: plan_tree_to_ui(&view.plan_tree, Id::uuid, Id::uuid),
        resource_tree,
        unique_operator_names,
        quantity_specs: quantity::specs(),
        start_time_unix_ns: epoch,
        duration_s,
        schema: Sirius::schema(),
    })
}
