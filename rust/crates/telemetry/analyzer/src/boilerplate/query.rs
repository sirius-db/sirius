// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

use quent_dynamic_attributes::DynamicAttribute;
use std::collections::BTreeMap;

pub(crate) const QUERY_GROUP_ATTRIBUTE: &str = "query_group";

pub(crate) type QueryBuilder = AnalyzedFsmBuilder<schema::QueryEvent>;

#[derive(Debug)]
struct AttemptSummary {
    execution_number: Option<u64>,
    success: bool,
    workers: BTreeMap<(String, Uuid), bool>,
}

#[derive(Debug)]
pub struct Query {
    fsm: AnalyzedFsm<schema::QueryEvent>,
    group_label: Option<String>,
    // Sort by ordinal and worker name, using IDs to disambiguate repeated labels.
    attempts: BTreeMap<(u32, Uuid), AttemptSummary>,

    // Earliest worker phases across all attempts, including failed ones.
    first_planning: Option<TimeUnixNanoSec>,
    first_executing: Option<TimeUnixNanoSec>,
}

impl Query {
    pub(crate) fn try_from_builder(builder: QueryBuilder) -> AnalyzerResult<Self> {
        Ok(Self {
            fsm: builder.try_build()?,
            group_label: None,
            attempts: BTreeMap::new(),
            first_planning: None,
            first_executing: None,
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
            schema::QueryEvent::Received { query_group_id, .. } => Some(query_group_id.target),
            _ => None,
        }
    }

    #[cfg(test)]
    fn running_timestamp(&self) -> Option<TimeUnixNanoSec> {
        self.transitions().iter().find_map(|transition| {
            matches!(transition.data, schema::QueryEvent::Running { .. })
                .then(|| transition.timestamp())
        })
    }

    fn success(&self) -> Option<bool> {
        match self.transitions().last()?.data {
            schema::QueryEvent::Finished { success, .. } => Some(success),
            _ => None,
        }
    }

    pub(crate) fn include_attempt(&mut self, attempt: &QueryAttempt) {
        // A gateway attempt can finish before any worker starts.
        let (Some(number), Some(success)) = (attempt.attempt_number(), attempt.success()) else {
            return;
        };
        self.attempts.insert(
            (number, attempt.id()),
            AttemptSummary {
                execution_number: attempt.execution_number(),
                success,
                workers: BTreeMap::new(),
            },
        );
    }

    pub(crate) fn include_worker_query(
        &mut self,
        attempt: &QueryAttempt,
        worker: &WorkerQuery,
        name: Option<&str>,
    ) {
        assert_eq!(worker.query_id(), Some(self.id()));
        self.include_worker_timing(worker);

        let Some(summary) = attempt
            .attempt_number()
            .and_then(|number| self.attempts.get_mut(&(number, attempt.id())))
        else {
            return;
        };
        if let Some((label, success)) = worker.outcome(name) {
            summary.workers.insert((label, worker.id()), success);
        }
    }

    fn include_worker_timing(&mut self, worker: &WorkerQuery) {
        // Different workers can reach planning and execution first.
        for state in worker.states() {
            let transition = state.next_transition();
            let first = match transition.data {
                schema::WorkerQueryEvent::Planning { .. } => &mut self.first_planning,
                schema::WorkerQueryEvent::Executing { .. } => &mut self.first_executing,
                _ => continue,
            };
            let time = transition.timestamp();
            *first = Some(first.map_or(time, |previous| previous.min(time)));
        }
    }

    fn attributes(&self) -> Vec<DynamicAttribute> {
        let mut attributes = Vec::new();
        if let Some(label) = &self.group_label {
            attributes.push(DynamicAttribute::string(QUERY_GROUP_ATTRIBUTE, label));
        }
        if let Some(success) = self.success() {
            attributes.push(DynamicAttribute::string("success", success.to_string()));
        }
        attributes.push(DynamicAttribute::u64(
            "attempt_count",
            self.attempts.len() as u64,
        ));

        // Keep the catalog width independent of the worker and retry counts.
        let outcome = |success| {
            if success {
                "successful"
            } else {
                "unsuccessful"
            }
        };
        let mut attempts = Vec::new();
        let mut workers = Vec::new();
        for ((number, _), summary) in &self.attempts {
            let execution = summary
                .execution_number
                .map(|k| format!(" (K={k})"))
                .unwrap_or_default();
            attempts.push(format!("{number}{execution} {}", outcome(summary.success)));
            if summary.workers.is_empty() {
                continue;
            }
            let labels = summary
                .workers
                .iter()
                .map(|((name, _), success)| format!("{name} {}", outcome(*success)))
                .collect::<Vec<_>>();
            workers.push(format!("{number} [{}]", labels.join(", ")));
        }
        if !attempts.is_empty() {
            attributes.push(DynamicAttribute::string("attempts", attempts.join(", ")));
        }
        if !workers.is_empty() {
            attributes.push(DynamicAttribute::string(
                "worker_queries",
                workers.join(", "),
            ));
        }
        attributes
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
        self.fsm.earliest_timestamp()
    }

    fn latest_timestamp(&self) -> TimeUnixNanoSec {
        self.fsm.latest_timestamp()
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

        let epoch = self.earliest_timestamp();
        // Clock skew can put a worker before the query. Omit that offset.
        let relative = |time| try_to_secs_relative(time, epoch).ok();

        Ok(query_engine_ui::Query {
            id: self.id(),
            custom_attributes: self.attributes(),
            instance_name: transitions
                .first()
                .and_then(|transition| match &transition.data {
                    schema::QueryEvent::Received { instance_name, .. } => {
                        Some(instance_name.clone())
                    }
                    _ => None,
                }),
            start_unix_ns: Some(epoch),
            planning_s: self.first_planning.and_then(relative),
            executing_s: self.first_executing.and_then(relative),
            completed_s: Some(try_to_secs_relative(self.latest_timestamp(), epoch)?),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quent_events::EntityRef;

    const SECOND: u64 = 1_000_000_000;
    const QUERY: Uuid = Uuid::from_u128(1);

    fn query_builder() -> QueryBuilder {
        let mut builder = QueryBuilder::try_new(QUERY).unwrap();
        builder.push_transition(Event::new(
            QUERY,
            SECOND,
            schema::QueryEvent::Received {
                seq: 0,
                instance_name: "SELECT 1".into(),
                query_group_id: EntityRef::new(Uuid::from_u128(2), ()),
            },
        ));
        builder
    }

    #[test]
    fn failure_before_running() {
        let mut builder = query_builder();
        builder.push_transition(Event::new(
            QUERY,
            2 * SECOND,
            schema::QueryEvent::Finished {
                seq: 1,
                success: false,
            },
        ));
        let query = Query::try_from_builder(builder).unwrap();
        assert_eq!(query.running_timestamp(), None);
        assert_eq!(query.success(), Some(false));
        let ui = query.to_ui().unwrap();
        assert_eq!(ui.planning_s, None);
        assert_eq!(ui.executing_s, None);
        assert_eq!(ui.completed_s, Some(1.0));
        assert_eq!(
            ui.custom_attributes,
            [
                DynamicAttribute::string("success", "false"),
                DynamicAttribute::u64("attempt_count", 0),
            ]
        );
    }

    #[test]
    fn earliest_worker_phases() {
        use schema::WorkerQueryEvent::*;
        let mut builder = query_builder();
        builder.push_transition(Event::new(
            QUERY,
            2 * SECOND,
            schema::QueryEvent::Running { seq: 1 },
        ));
        builder.push_transition(Event::new(
            QUERY,
            8 * SECOND,
            schema::QueryEvent::Finished {
                seq: 2,
                success: true,
            },
        ));
        let mut query = Query::try_from_builder(builder).unwrap();

        let id = Uuid::from_u128(5);
        let mut attempt = QueryAttemptAccumulator::try_new(id).unwrap();
        attempt.push_transition(Event::new(
            id,
            2 * SECOND,
            schema::QueryAttemptEvent::Created {
                seq: 0,
                query_id: EntityRef::new(QUERY, ()),
                execution_number: None,
                attempt_number: 1,
            },
        ));
        attempt.push_transition(Event::new(
            id,
            7 * SECOND,
            schema::QueryAttemptEvent::Finished {
                seq: 1,
                success: true,
            },
        ));
        let attempt = QueryAttempt::try_from_builder(attempt).unwrap();
        assert_eq!(attempt.execution_number(), None);
        query.include_attempt(&attempt);

        for (worker, plan, execute) in [(3, 4, 5), (4, 3, 6)] {
            let id = Uuid::from_u128(worker + 10);
            let mut builder = WorkerQueryAccumulator::try_new(id).unwrap();
            builder.push_transition(Event::new(
                id,
                2 * SECOND,
                Init {
                    seq: 0,
                    query_attempt_id: EntityRef::new(attempt.id(), ()),
                    worker_id: EntityRef::new(Uuid::from_u128(worker), ()),
                },
            ));
            builder.push_transition(Event::new(id, plan * SECOND, Planning { seq: 1 }));
            builder.push_transition(Event::new(id, execute * SECOND, Executing { seq: 2 }));
            builder.push_transition(Event::new(
                id,
                7 * SECOND,
                Finished {
                    seq: 3,
                    success: true,
                },
            ));
            let mut worker = WorkerQuery::try_from_builder(builder).unwrap();
            worker.bind_query_attempt(&attempt);
            query.include_worker_query(&attempt, &worker, None);
        }

        assert_eq!(query.running_timestamp(), Some(2 * SECOND));
        assert_eq!(query.success(), Some(true));
        let ui = query.to_ui().unwrap();
        assert_eq!(ui.planning_s, Some(2.0));
        assert_eq!(ui.executing_s, Some(4.0));
        assert_eq!(ui.completed_s, Some(7.0));
    }
}
