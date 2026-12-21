// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

// Keep the references and outcome in the timestamped transitions.
pub(crate) type WorkerQueryAccumulator = AnalyzedFsmBuilder<schema::WorkerQueryEvent>;

#[derive(Debug)]
pub(crate) struct WorkerQuery {
    query_id: Option<Uuid>,
    fsm: AnalyzedFsm<schema::WorkerQueryEvent>,
}

impl WorkerQuery {
    pub(crate) fn try_from_builder(builder: WorkerQueryAccumulator) -> AnalyzerResult<Self> {
        Ok(Self {
            query_id: None,
            fsm: builder.try_build()?,
        })
    }

    // Cache the logical query for plan binding and query-scoped views.
    pub(crate) fn bind_query_attempt(&mut self, attempt: &QueryAttempt) {
        debug_assert_eq!(self.parent_id(), Some(attempt.id()));
        self.query_id = attempt.query_id();
    }

    pub(crate) fn query_id(&self) -> Option<Uuid> {
        self.query_id
    }

    fn query_attempt_id(&self) -> Option<Uuid> {
        match &self.transition(0)?.data {
            schema::WorkerQueryEvent::Init {
                query_attempt_id, ..
            } => Some(query_attempt_id.target),
            _ => None,
        }
    }

    pub(crate) fn worker_id(&self) -> Option<Uuid> {
        match &self.transition(0)?.data {
            schema::WorkerQueryEvent::Init { worker_id, .. } => Some(worker_id.target),
            _ => None,
        }
    }

    pub(super) fn outcome(&self, name: Option<&str>) -> Option<(String, bool)> {
        // A partial capture may contain the worker reference but no worker declaration.
        let label = match name {
            Some(name) => name.to_owned(),
            None => self.worker_id()?.to_string(),
        };
        Some((label, self.success()?))
    }

    fn success(&self) -> Option<bool> {
        match &self.fsm.transitions().last()?.data {
            schema::WorkerQueryEvent::Finished { success, .. } => Some(*success),
            _ => None,
        }
    }
}

impl Entity for WorkerQuery {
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

impl Fsm for WorkerQuery {
    type TransitionType = AnalyzedTransition<schema::WorkerQueryEvent>;

    fn len(&self) -> usize {
        self.fsm.len()
    }

    fn transition(&self, index: usize) -> Option<&Self::TransitionType> {
        self.fsm.transition(index)
    }
}

impl<'a> FsmUsages<'a> for WorkerQuery {
    fn usages_with_state_names(&'a self) -> impl Iterator<Item = (&'a str, impl Usage<'a>)> {
        self.fsm.usages_with_state_names()
    }
}

impl Using for WorkerQuery {
    fn usages(&self) -> impl Iterator<Item = impl Usage<'_>> {
        self.fsm.usages()
    }
}

impl RefTreeEntity for WorkerQuery {
    fn parent_id(&self) -> Option<Uuid> {
        self.query_attempt_id()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quent_events::EntityRef;
    use schema::WorkerQueryEvent::*;

    #[test]
    fn worker_query_lifecycle() {
        let id = Uuid::from_u128(1);
        let query_attempt_id = Uuid::from_u128(2);
        let worker_id = Uuid::from_u128(3);
        let mut builder = WorkerQueryAccumulator::try_new(id).unwrap();
        let init = Init {
            seq: 0,
            query_attempt_id: EntityRef::new(query_attempt_id, ()),
            worker_id: EntityRef::new(worker_id, ()),
        };
        builder.push_transition(Event::new(id, 10, init));
        builder.push_transition(Event::new(id, 20, Planning { seq: 1 }));
        builder.push_transition(Event::new(id, 30, Executing { seq: 2 }));
        builder.push_transition(Event::new(
            id,
            40,
            Finished {
                seq: 3,
                success: false,
            },
        ));

        let query = WorkerQuery::try_from_builder(builder).unwrap();
        assert_eq!(query.id(), id);
        assert_eq!(query.parent_id(), Some(query_attempt_id));
        assert_eq!(query.worker_id(), Some(worker_id));
        assert_eq!(query.outcome(None), Some((worker_id.to_string(), false)));
        assert_eq!(query.earliest_timestamp(), TimeUnixNanoSec::from(10_u64));
        assert_eq!(
            query.transition(1).unwrap().timestamp(),
            TimeUnixNanoSec::from(20_u64)
        );
        assert_eq!(
            query.transition(2).unwrap().timestamp(),
            TimeUnixNanoSec::from(30_u64)
        );
        assert_eq!(query.latest_timestamp(), TimeUnixNanoSec::from(40_u64));
    }
}
