// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Maps Sirius events to the shared query engine model.

use quent_analyzer::entity::Id;
use quent_query_engine_analyzer::{Edge, Operator, Plan, PlanParent, Port};

use crate::schema::{self, operator::OperatorEvents, plan::PlanEvents, port::PortEvents};

pub(crate) fn plan(
    events: &impl PlanEvents,
) -> Plan<Id<schema::Plan>, Id<schema::Query>, Id<schema::Worker>> {
    let declaration = events.declaration();
    Plan {
        id: events.id(),
        parent: PlanParent::Query(declaration.query_id().into()),
        worker_id: declaration.worker_id().as_ref().map(Id::from),
    }
}

pub(crate) fn plan_edges(events: &impl PlanEvents) -> impl Iterator<Item = Edge<Id<schema::Port>>> {
    events.declaration().edges().iter().map(|edge| Edge {
        source: Id::from(&edge.source),
        target: Id::from(&edge.target),
    })
}

pub(crate) fn operator(
    events: &impl OperatorEvents,
) -> Operator<'_, Id<schema::Operator>, Id<schema::Plan>> {
    let declaration = events.declaration();
    Operator {
        id: events.id(),
        plan_id: declaration.map(|event| event.plan_id().into()),
        parent_operator_ids: Vec::new(),
        operator_type_name: declaration.map(|event| event.type_name().as_str()),
    }
}

pub(crate) fn port(events: &impl PortEvents) -> Port<Id<schema::Port>, Id<schema::Operator>> {
    Port {
        id: events.id(),
        operator_id: events.declaration().map(|event| event.operator_id().into()),
    }
}
