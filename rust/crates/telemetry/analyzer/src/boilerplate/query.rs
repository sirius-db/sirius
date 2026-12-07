// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

use quent_dynamic_attributes::DynamicAttribute;

pub(crate) const QUERY_GROUP_ATTRIBUTE: &str = "query_group";

pub(crate) type QueryBuilder = AnalyzedFsmBuilder<schema::QueryEvent>;

#[derive(Debug)]
pub struct Query {
    fsm: AnalyzedFsm<schema::QueryEvent>,
    group_label: Option<String>,
    worker_span: Option<(TimeUnixNanoSec, TimeUnixNanoSec)>,
}

impl Query {
    pub(crate) fn try_from_builder(builder: QueryBuilder) -> AnalyzerResult<Self> {
        Ok(Self {
            fsm: builder.try_build()?,
            group_label: None,
            worker_span: None,
        })
    }

    pub(crate) fn set_group_label(&mut self, label: Option<String>) {
        self.group_label = label;
    }

    pub(crate) fn transitions(&self) -> &[AnalyzedTransition<schema::QueryEvent>] {
        self.fsm.transitions()
    }

    pub(crate) fn query_group_id(&self) -> Option<Uuid> {
        match self.fsm.transition(0).map(|transition| &transition.data)? {
            schema::QueryEvent::Init { query_group_id, .. } => Some(query_group_id.target),
            _ => None,
        }
    }

    pub(crate) fn distributed_id(&self) -> Option<u64> {
        match &self.fsm.transition(0)?.data {
            schema::QueryEvent::Init {
                distributed_query_id,
                ..
            } => *distributed_query_id,
            _ => None,
        }
    }

    pub(crate) fn set_worker_span(&mut self, start: TimeUnixNanoSec, end: TimeUnixNanoSec) {
        self.worker_span = Some((start, end));
    }
}

impl Entity for Query {
    fn id(&self) -> Uuid {
        self.fsm.id()
    }

    fn type_name(&self) -> &str {
        self.fsm.type_name()
    }

    fn earliest_timestamp(&self) -> TimeUnixNanoSec {
        self.worker_span
            .map_or_else(|| self.fsm.earliest_timestamp(), |(start, _)| start)
    }

    fn latest_timestamp(&self) -> TimeUnixNanoSec {
        self.worker_span
            .map_or_else(|| self.fsm.latest_timestamp(), |(_, end)| end)
    }
}

impl Fsm for Query {
    type TransitionType = AnalyzedTransition<schema::QueryEvent>;

    fn len(&self) -> usize {
        self.fsm.len()
    }

    fn transition(&self, index: usize) -> Option<&Self::TransitionType> {
        self.fsm.transition(index)
    }
}

impl<'a> FsmUsages<'a> for Query {
    fn usages_with_state_names(&'a self) -> impl Iterator<Item = (&'a str, impl Usage<'a>)> {
        self.fsm.usages_with_state_names()
    }
}

impl Using for Query {
    fn usages(&self) -> impl Iterator<Item = impl Usage<'_>> {
        self.fsm.usages()
    }
}

impl RefTreeEntity for Query {
    fn parent_id(&self) -> Option<Uuid> {
        self.query_group_id()
    }
}

impl QueryEntity for Query {
    fn to_ui(&self) -> AnalyzerResult<query_engine_ui::Query> {
        let transitions = self.transitions();
        let epoch = transitions.first().map(|_| self.earliest_timestamp());
        let mut planning_s = None;
        let mut executing_s = None;
        let mut completed_s = None;

        if let Some(epoch) = epoch {
            for (index, transition) in transitions.iter().enumerate() {
                match transition.data {
                    schema::QueryEvent::Planning { .. } => {
                        planning_s = Some(try_to_secs_relative(transition.timestamp(), epoch)?);
                    }
                    schema::QueryEvent::Executing { .. } => {
                        executing_s = Some(try_to_secs_relative(transition.timestamp(), epoch)?);
                        if let Some(next) = transitions.get(index + 1) {
                            let end = self
                                .worker_span
                                .map_or_else(|| next.timestamp(), |(_, end)| end);
                            completed_s = Some(try_to_secs_relative(end, epoch)?);
                        }
                    }
                    _ => {}
                }
            }
        }

        Ok(query_engine_ui::Query {
            id: self.id(),
            // Preserve session grouping through Quent's generic query attributes.
            custom_attributes: self.group_label.as_ref().map_or_else(Vec::new, |label| {
                vec![DynamicAttribute::string(
                    QUERY_GROUP_ATTRIBUTE,
                    label.clone(),
                )]
            }),
            instance_name: transitions
                .first()
                .and_then(|transition| match &transition.data {
                    schema::QueryEvent::Init { instance_name, .. } => Some(instance_name.clone()),
                    _ => None,
                }),
            start_unix_ns: epoch,
            planning_s,
            executing_s,
            completed_s,
        })
    }
}
