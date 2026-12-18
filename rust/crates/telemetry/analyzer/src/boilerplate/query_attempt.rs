// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

// Keep the references and outcome in the timestamped transitions.
pub(crate) type QueryAttemptAccumulator = AnalyzedFsmBuilder<schema::QueryAttemptEvent>;

#[derive(Debug)]
pub(crate) struct QueryAttempt {
    fsm: AnalyzedFsm<schema::QueryAttemptEvent>,
}

impl QueryAttempt {
    pub(crate) fn try_from_builder(builder: QueryAttemptAccumulator) -> AnalyzerResult<Self> {
        Ok(Self {
            fsm: builder.try_build()?,
        })
    }

    pub(crate) fn query_id(&self) -> Option<Uuid> {
        match &self.transition(0)?.data {
            schema::QueryAttemptEvent::Created { query_id, .. } => Some(query_id.target),
            _ => None,
        }
    }

    pub(crate) fn execution_number(&self) -> Option<u64> {
        match self.transition(0)?.data {
            schema::QueryAttemptEvent::Created {
                execution_number, ..
            } => execution_number,
            _ => None,
        }
    }

    pub(crate) fn attempt_number(&self) -> Option<u32> {
        match self.transition(0)?.data {
            schema::QueryAttemptEvent::Created { attempt_number, .. } => Some(attempt_number),
            _ => None,
        }
    }

    pub(crate) fn success(&self) -> Option<bool> {
        match &self.fsm.transitions().last()?.data {
            schema::QueryAttemptEvent::Finished { success, .. } => Some(*success),
            _ => None,
        }
    }
}

impl Entity for QueryAttempt {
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

impl Fsm for QueryAttempt {
    type TransitionType = AnalyzedTransition<schema::QueryAttemptEvent>;

    fn len(&self) -> usize {
        self.fsm.len()
    }

    fn transition(&self, index: usize) -> Option<&Self::TransitionType> {
        self.fsm.transition(index)
    }
}

impl<'a> FsmUsages<'a> for QueryAttempt {
    fn usages_with_state_names(&'a self) -> impl Iterator<Item = (&'a str, impl Usage<'a>)> {
        self.fsm.usages_with_state_names()
    }
}

impl Using for QueryAttempt {
    fn usages(&self) -> impl Iterator<Item = impl Usage<'_>> {
        self.fsm.usages()
    }
}

impl RefTreeEntity for QueryAttempt {
    fn parent_id(&self) -> Option<Uuid> {
        self.query_id()
    }
}
