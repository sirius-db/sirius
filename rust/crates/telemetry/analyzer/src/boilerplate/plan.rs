// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[derive(Default)]
pub(crate) struct PlanAccumulator {
    pub(crate) instance_name: Option<String>,
    worker_query_id: Option<Uuid>,
    pub(crate) edges: Vec<(Uuid, Uuid)>,
}

impl EntityEventAccumulator for PlanAccumulator {
    type Payload = schema::PlanEvent;

    fn push(&mut self, event: Self::Payload) {
        let schema::PlanEvent::Declaration {
            worker_query_id,
            label,
            edges,
        } = event;
        self.instance_name = Some(label);
        self.worker_query_id = Some(worker_query_id.target);
        self.edges = edges
            .into_iter()
            .map(|edge| (edge.source.target, edge.target.target))
            .collect();
    }
}

#[derive(Debug)]
pub struct Plan {
    entity: AnalyzedEntity<PlanAccumulator>,
    query_id: Option<Uuid>,
    worker_id: Option<Uuid>,
}

impl Plan {
    pub(crate) fn try_from_event(event: Event<schema::PlanEvent>) -> AnalyzerResult<Self> {
        Ok(Self {
            entity: AnalyzedEntity::try_from_event(event)?,
            query_id: None,
            worker_id: None,
        })
    }

    pub(crate) fn push(&mut self, event: Event<schema::PlanEvent>) -> AnalyzerResult<()> {
        self.entity.push(event)
    }

    pub(crate) fn data(&self) -> &PlanAccumulator {
        self.entity.accumulator()
    }

    pub(crate) fn bind_worker_query(&mut self, parent: &WorkerQuery) {
        debug_assert_eq!(self.parent_id(), Some(parent.id()));
        self.query_id = parent.query_id();
        self.worker_id = parent.worker_id();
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
        self.data().worker_query_id
    }
}

impl PlanEntity for Plan {
    fn parent_query_id(&self) -> Option<Uuid> {
        self.query_id
    }

    fn parent_plan_id(&self) -> Option<Uuid> {
        None
    }

    fn worker_id(&self) -> Option<Uuid> {
        self.worker_id
    }

    fn edges(&self) -> impl Iterator<Item = (Uuid, Uuid)> + '_ {
        self.data().edges.iter().copied()
    }

    fn to_ui(&self) -> query_engine_ui::Plan {
        let data = self.data();
        query_engine_ui::Plan {
            id: self.id(),
            instance_name: data.instance_name.clone(),
            parent: self.parent_query_id(),
            worker_id: self.worker_id(),
            edges: data
                .edges
                .iter()
                .map(|&(source, target)| query_engine_ui::Edge { source, target })
                .collect(),
        }
    }
}
