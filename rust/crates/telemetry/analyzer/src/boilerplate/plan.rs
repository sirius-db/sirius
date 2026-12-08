// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[derive(Default)]
pub(crate) struct PlanAccumulator {
    pub(crate) instance_name: Option<String>,
    pub(crate) parent_query_id: Option<Uuid>,
    pub(crate) worker_id: Option<Uuid>,
    pub(crate) edges: Vec<(Uuid, Uuid)>,
}

impl EntityEventAccumulator for PlanAccumulator {
    type Payload = schema::PlanEvent;

    fn push(&mut self, event: Self::Payload) {
        let schema::PlanEvent::Declaration {
            query_id,
            label,
            edges,
            worker_id,
        } = event;
        self.instance_name = Some(label);
        self.parent_query_id = Some(query_id.target);
        self.worker_id = worker_id.map(|worker| worker.target);
        self.edges = edges
            .into_iter()
            .map(|edge| (edge.source.target, edge.target.target))
            .collect();
    }
}

#[derive(Debug)]
enum PlanParent {
    Query(Uuid),
    Plan(Uuid),
}

#[derive(Debug)]
pub struct Plan {
    entity: AnalyzedEntity<PlanAccumulator>,
    parent: Option<PlanParent>,
}

impl Plan {
    pub(crate) fn try_from_event(event: Event<schema::PlanEvent>) -> AnalyzerResult<Self> {
        Ok(Self {
            entity: AnalyzedEntity::try_from_event(event)?,
            parent: None,
        })
    }

    pub(crate) fn push(&mut self, event: Event<schema::PlanEvent>) -> AnalyzerResult<()> {
        self.entity.push(event)
    }

    pub(crate) fn data(&self) -> &PlanAccumulator {
        self.entity.accumulator()
    }

    pub(crate) fn set_query_id(&mut self, query_id: Uuid) {
        self.parent = Some(PlanParent::Query(query_id));
    }

    pub(crate) fn set_parent_plan(&mut self, plan_id: Uuid) {
        self.parent = Some(PlanParent::Plan(plan_id));
    }
}

impl Entity for Plan {
    fn id(&self) -> Uuid {
        self.entity.id()
    }

    fn type_name(&self) -> &str {
        self.entity.type_name()
    }

    fn earliest_timestamp(&self) -> TimeUnixNanoSec {
        self.entity.earliest_timestamp()
    }

    fn latest_timestamp(&self) -> TimeUnixNanoSec {
        self.entity.latest_timestamp()
    }
}

impl RefTreeEntity for Plan {
    fn parent_id(&self) -> Option<Uuid> {
        self.parent_plan_id().or(self.parent_query_id())
    }
}

impl PlanEntity for Plan {
    fn parent_query_id(&self) -> Option<Uuid> {
        match self.parent {
            Some(PlanParent::Query(id)) => Some(id),
            Some(PlanParent::Plan(_)) => None,
            None => self.data().parent_query_id,
        }
    }

    fn parent_plan_id(&self) -> Option<Uuid> {
        match self.parent {
            Some(PlanParent::Plan(id)) => Some(id),
            _ => None,
        }
    }

    fn worker_id(&self) -> Option<Uuid> {
        self.data().worker_id
    }

    fn edges(&self) -> impl Iterator<Item = (Uuid, Uuid)> + '_ {
        self.data().edges.iter().copied()
    }

    fn to_ui(&self) -> query_engine_ui::Plan {
        let data = self.data();
        query_engine_ui::Plan {
            id: self.id(),
            instance_name: data.instance_name.clone(),
            parent: self.parent_id(),
            worker_id: data.worker_id,
            edges: data
                .edges
                .iter()
                .map(|&(source, target)| query_engine_ui::Edge { source, target })
                .collect(),
        }
    }
}
