// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use quent_analyzer::{EntityHandle, entity::Id, ref_tree::RefTreeNode};
use quent_query_engine_analyzer::{QueryEngineModel, Result, plan_tree::PlanTree};
use rustc_hash::FxHashSet as HashSet;
use uuid::Uuid;

use crate::{
    DataBatch, Task,
    model::SiriusModel,
    schema::{
        self, operator::OperatorEvents, plan::PlanEvents, port::PortEvents, worker::WorkerEvents,
    },
};

/// A view of the Sirius model filtered to a specific query.
pub(crate) struct SiriusModelQueryView<'a> {
    model: &'a SiriusModel,
    pub(crate) operators: HashSet<Id<schema::Operator>>,
    pub(crate) plan_tree: PlanTree<Id<schema::Plan>, Id<schema::Worker>>,
}

impl<'a> SiriusModelQueryView<'a> {
    pub(crate) fn try_new(model: &'a SiriusModel, query_id: Id<schema::Query>) -> Result<Self> {
        let mut view = Self {
            operators: HashSet::default(),
            model,
            plan_tree: model.plan_tree(query_id)?,
        };
        view.operators = view.operator_nodes().map(|node| node.entity_id()).collect();
        Ok(view)
    }

    pub(crate) fn workers(&self) -> impl Iterator<Item = impl WorkerEvents> {
        let mut seen = HashSet::default();
        self.plan_tree
            .iter()
            .filter_map(|plan| plan.worker)
            .filter(move |id| seen.insert(*id))
            .map(|id| self.model.lookup(id).expect("validated plan worker"))
    }

    pub(crate) fn plan_events(&self) -> impl Iterator<Item = impl PlanEvents> {
        self.plan_tree.iter().map(|plan| {
            self.model
                .lookup(plan.id)
                .expect("the plan tree was built from this immutable store")
        })
    }

    fn operator_nodes(&self) -> impl Iterator<Item = RefTreeNode<'a, schema::Operator>> {
        self.plan_tree.iter().flat_map(|plan| {
            self.model
                .ref_tree
                .ref_tree(plan.id)
                .expect("the plan tree was built from this reference tree")
                .children::<schema::Operator>()
        })
    }

    pub(crate) fn operator_events(&self) -> impl Iterator<Item = impl OperatorEvents> {
        self.operator_nodes().map(|operator| {
            self.model
                .lookup(operator.entity_id())
                .expect("the reference tree was built from this immutable store")
        })
    }

    pub(crate) fn port_events(&self) -> impl Iterator<Item = impl PortEvents> {
        self.operator_nodes()
            .flat_map(|operator| operator.children::<schema::Port>())
            .map(|port| {
                self.model
                    .lookup(port.entity_id())
                    .expect("the reference tree was built from this immutable store")
            })
    }

    pub(crate) fn tasks(&self) -> impl Iterator<Item = &'a Task> {
        self.operator_nodes()
            .flat_map(|op| op.children::<schema::Task>())
            .map(|task| self.model.lookup(task.entity_id()).expect("indexed task"))
    }

    pub(crate) fn produced_batches(&self) -> impl Iterator<Item = &'a DataBatch> {
        self.operator_nodes()
            .flat_map(|op| op.children::<schema::DataBatch>())
            .map(|batch| self.model.lookup(batch.entity_id()).expect("indexed batch"))
    }

    pub(crate) fn data_batches(&self) -> impl Iterator<Item = &'a DataBatch> {
        // A consumer can reference a batch produced by another query.
        let mut seen = HashSet::default();
        self.produced_batches()
            .chain(
                self.operators
                    .iter()
                    .flat_map(|id| self.model.inputs.get(id).into_iter().flatten())
                    .map(|id| self.model.lookup(*id).expect("indexed input")),
            )
            .filter(move |batch| seen.insert(batch.id()))
    }

    pub(crate) fn visible_resource_tree_ids(&self) -> HashSet<Uuid> {
        let mut visible: HashSet<_> = self.workers().map(|w| w.id().uuid()).collect();
        // Expanding from the engine would include workers unrelated to this query.
        self.model.extend_visible(&mut visible);
        visible.insert(self.model.engine().uuid());
        visible
    }
}
