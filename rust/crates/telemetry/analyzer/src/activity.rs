// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Task and batch activity recorded by Sirius.

use quent_analyzer::{
    entity::{Id, native::NativeEntity},
    events::EntityMarker,
    fsm::{FsmHandle, TransitionHandle},
    resource::{CapacityValue, ResourceClaim, ResourceClaims},
};
use quent_dynamic_attributes::DynamicAttribute;
use quent_time::{TimeUnixNanoSec, Timestamp, span::SpanUnixNanoSec, to_secs_relative};
use quent_ui::fsm::{FiniteStateMachine, FsmResourceUsage, FsmTransition};
use smallvec::SmallVec;

use crate::schema::{
    self, SiriusEntityId, data_batch::DataBatchTransitionHandle, task::TaskTransitionHandle,
};

pub(crate) type Task = NativeEntity<schema::Task>;
pub(crate) type DataBatch = NativeEntity<schema::DataBatch>;

pub(crate) trait Activity: FsmHandle {
    fn claims(event: &Self::Transition<'_>) -> SmallVec<[Claim; 3]>;
    fn active_span(&self) -> Option<SpanUnixNanoSec> {
        SpanUnixNanoSec::try_new(self.transition(1)?.timestamp(), self.latest_timestamp()).ok()
    }

    fn usages(&self) -> impl Iterator<Item = (&'static str, SpanUnixNanoSec, Claim)> {
        self.states().flat_map(|state| {
            let name = state.name();
            let span = state.span();
            Self::claims(state.opening_transition())
                .into_iter()
                .map(move |claim| (name, span, claim))
        })
    }

    fn ui_fsm(
        &self,
        epoch: TimeUnixNanoSec,
        instance_name: String,
        pipeline: Option<&str>,
    ) -> FiniteStateMachine {
        let transitions = self
            .transitions()
            .enumerate()
            .map(|(i, event)| {
                let mut derived_attributes = Vec::new();
                if let Some(name) = pipeline {
                    derived_attributes.push(DynamicAttribute::string("pipeline", name));
                }
                let (attributes, input_bytes) = Self::attributes(&event);
                if let Some(bytes) = input_bytes
                    && let Some(next) = self.transition(i + 1)
                {
                    let seconds = (next.timestamp() - event.timestamp()) as f64 / 1e9;
                    if seconds > 0.0 {
                        derived_attributes.push(DynamicAttribute::f64(
                            "bytes_per_sec",
                            bytes as f64 / seconds,
                        ));
                    }
                }
                FsmTransition {
                    name: event.name().to_owned(),
                    timestamp: to_secs_relative(event.timestamp(), epoch),
                    attributes,
                    derived_attributes,
                    usages: Self::claims(&event)
                        .into_iter()
                        .map(|claim| FsmResourceUsage {
                            resource: claim.resource.uuid(),
                            capacities: claim
                                .capacities
                                .into_iter()
                                .map(|c| (c.capacity.to_owned(), Some(c.value)))
                                .collect(),
                        })
                        .collect(),
                }
            })
            .collect();
        FiniteStateMachine {
            id: self.id().uuid(),
            type_name: Self::type_name().to_owned(),
            instance_name,
            transitions,
        }
    }

    fn attributes(event: &Self::Transition<'_>) -> (Vec<DynamicAttribute>, Option<u64>);
}

pub(crate) struct Claim {
    pub(crate) resource: SiriusEntityId,
    pub(crate) capacities: SmallVec<[CapacityValue; 1]>,
}

fn claims<'a, R>(
    transition: &'a impl ResourceClaims<R>,
    resource: fn(Id<R>) -> SiriusEntityId,
) -> impl Iterator<Item = Claim> + 'a
where
    R: EntityMarker + 'a,
{
    transition.claims().map(move |claim| Claim {
        resource: resource(claim.resource_id()),
        capacities: claim.values().collect(),
    })
}

impl Activity for Task {
    fn claims(transition: &TaskTransitionHandle<'_>) -> SmallVec<[Claim; 3]> {
        let mut usages = SmallVec::new();
        usages.extend(claims(transition, SiriusEntityId::TaskQueue));
        usages.extend(claims(transition, SiriusEntityId::TaskManagerLoopThread));
        usages.extend(claims(transition, SiriusEntityId::ExecutorThread));
        usages.extend(claims(transition, SiriusEntityId::MemorySpace));
        usages
    }

    fn attributes(event: &Self::Transition<'_>) -> (Vec<DynamicAttribute>, Option<u64>) {
        use TaskTransitionHandle::*;
        let bytes = match event {
            Preparing(e) => Some(*e.input_bytes()),
            Computing(e) => Some(*e.input_bytes()),
            _ => None,
        };
        let attributes = match event {
            Created(e) => vec![DynamicAttribute::string(
                "pipeline_uuid",
                e.pipeline_uuid().target.to_string(),
            )],
            Queued(_) => Vec::new(),
            Routing(e) => vec![DynamicAttribute::i64(
                "preferred_device_id",
                *e.preferred_device_id(),
            )],
            Reserving(e) => vec![
                DynamicAttribute::u64("requested_bytes", *e.requested_bytes()),
                DynamicAttribute::u64("input_basis", *e.input_basis()),
                DynamicAttribute::u64("peak_estimate", *e.peak_estimate()),
                DynamicAttribute::u64("bytes_to_materialize", *e.bytes_to_materialize()),
            ],
            Downgrading(e) => vec![
                DynamicAttribute::u64("shortfall_bytes", *e.shortfall_bytes()),
                DynamicAttribute::u64("partial_bytes", *e.partial_bytes()),
            ],
            Preparing(e) => vec![
                DynamicAttribute::string("origin_tier", e.origin_tier().clone()),
                DynamicAttribute::string("target_tier", e.target_tier().clone()),
                DynamicAttribute::u64("input_bytes", *e.input_bytes()),
            ],
            Computing(e) => vec![
                DynamicAttribute::u32("current_operator_id", *e.current_operator_id()),
                DynamicAttribute::u64("input_bytes", *e.input_bytes()),
                DynamicAttribute::string("input_batch_ids", format!("{:?}", e.input_batch_ids())),
                DynamicAttribute::u64("peak_allocated_bytes", *e.peak_allocated_bytes()),
            ],
            Finalizing(e) => vec![DynamicAttribute::u8("success", u8::from(*e.success()))],
        };
        (attributes, bytes)
    }
}

impl Activity for DataBatch {
    fn claims(transition: &DataBatchTransitionHandle<'_>) -> SmallVec<[Claim; 3]> {
        let mut usages = SmallVec::new();
        usages.extend(claims(transition, SiriusEntityId::MemorySpace));
        usages.extend(claims(transition, SiriusEntityId::Channel));
        usages
    }

    fn attributes(event: &Self::Transition<'_>) -> (Vec<DynamicAttribute>, Option<u64>) {
        let attributes = match event {
            DataBatchTransitionHandle::Constructed(e) => vec![
                DynamicAttribute::u64("data_batch_id", *e.data_batch_id()),
                DynamicAttribute::string(
                    "producer_pipeline_id",
                    e.producer_pipeline_id().target.to_string(),
                ),
            ],
            _ => Vec::new(),
        };
        (attributes, None)
    }
}
