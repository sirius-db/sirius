// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use indexmap::IndexMap;
use petgraph::{algo::toposort, graphmap::DiGraphMap};
use quent_analyzer::{
    entity::{EntityHandle, EntityStore, Id},
    fsm::FsmHandle,
    ref_tree::{RefTreeChildOf, RefTreeEntityMarker, RefTreeError, RefTreeIndex},
};
use quent_events::{EntityMarker, EventPayload};
use quent_query_engine_analyzer::{
    AnalyzerError, Edge, Operator, Plan, Port, QueryEngineModel, Result, plan_tree::PlanTree,
};
use quent_query_engine_ui::EntityRef;
use quent_resource::analysis::{CapacityDecl, ResourceMarker};
use quent_time::{TimeUnixNanoSec, span::SpanUnixNanoSec};
use quent_ui::{
    entities::request::EntityScope,
    fsm::FsmTypeSelection,
    resource::{ResourceGroupNode, ResourceGroupTypeDecl, ResourceTree},
};
use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use uuid::Uuid;

use crate::{
    activity::{Activity, DataBatch, Task},
    domain,
    schema::{
        self, SiriusEntityId, SiriusStore, channel::ChannelEvents, data_batch::DataBatchEvents,
        engine::EngineEvents, executor_thread::ExecutorThreadEvents, gpu_device::GpuDeviceEvents,
        memory_space::MemorySpaceEvents, task::TaskEvents,
        task_manager_loop_thread::TaskManagerLoopThreadEvents, task_queue::TaskQueueEvents,
        thread_group::ThreadGroupEvents,
    },
    view::SiriusModelQueryView,
};

fn validate_fsm<F: FsmHandle>(fsm: &F) -> Result<()> {
    if !fsm.is_valid() {
        let id = fsm.id().uuid();
        return Err(AnalyzerError::Validation(format!(
            "{} {id} has an invalid or incomplete transition sequence",
            F::type_name(),
        )));
    }
    Ok(())
}

fn resource<E: ResourceMarker>() -> (&'static str, &'static [CapacityDecl]) {
    (E::Payload::NAME, E::CAPACITIES)
}

fn is_resource_group(entity: SiriusEntityId) -> bool {
    matches!(
        entity,
        SiriusEntityId::GpuDevice(_) | SiriusEntityId::ThreadGroup(_)
    )
}

fn derive_resource_scope_types(model: &SiriusModel) -> HashMap<String, ResourceGroupTypeDecl> {
    let mut declarations = HashMap::<_, HashSet<&str>>::default();
    for resource in model.resources() {
        let mut parent = model.parent_id(resource);
        while let Some(id) = parent {
            let node = &model.resource_tree_entities[&id];
            parent = node.parent;
            if !model.resource_types.contains_key(node.entity.type_name()) {
                declarations
                    .entry(node.entity.type_name())
                    .or_default()
                    .insert(resource.type_name());
            }
        }
    }

    declarations
        .into_iter()
        .map(|(name, resource_names)| {
            let declaration = ResourceGroupTypeDecl {
                name: name.to_owned(),
                display_order: model.fsm_display_order(resource_names.iter().copied()),
                contains_resource_types: model
                    .resource_types
                    .keys()
                    .copied()
                    .filter(|&key| resource_names.contains(key))
                    .map(str::to_owned)
                    .collect(),
            };
            (name.to_owned(), declaration)
        })
        .collect()
}

fn ui_entity_ref(entity: SiriusEntityId) -> EntityRef {
    let id = entity.uuid();
    match entity {
        SiriusEntityId::Engine(_) => EntityRef::Engine(id),
        SiriusEntityId::Worker(_) => EntityRef::Worker(id),
        group if is_resource_group(group) => EntityRef::ResourceGroup(id),
        _ => EntityRef::Resource(id),
    }
}

type BatchKey = (Id<schema::Worker>, u64);

struct ResourceNode {
    entity: SiriusEntityId,
    parent: Option<Uuid>,
    worker: Option<Id<schema::Worker>>,
}

/// Recorded Sirius events and derived indices for a single engine.
pub struct SiriusModel {
    engine_id: Id<schema::Engine>,
    pub(crate) store: SiriusStore,
    pub(crate) ref_tree: RefTreeIndex,
    resource_tree_entities: IndexMap<Uuid, ResourceNode>,
    operator_spans: HashMap<Id<schema::Operator>, SpanUnixNanoSec>,
    pub(crate) resource_types: IndexMap<&'static str, &'static [CapacityDecl]>,
    children: HashMap<Uuid, Vec<Uuid>>,
    batches: HashMap<BatchKey, Option<Id<schema::DataBatch>>>,
    consumers: HashMap<Id<schema::DataBatch>, HashSet<Id<schema::Operator>>>,
    pub(crate) inputs: HashMap<Id<schema::Operator>, HashSet<Id<schema::DataBatch>>>,
    pub(crate) resource_group_types: HashMap<String, ResourceGroupTypeDecl>,
}

impl QueryEngineModel for SiriusModel {
    type EngineId = Id<schema::Engine>;
    type QueryId = Id<schema::Query>;
    type WorkerId = Id<schema::Worker>;
    type PlanId = Id<schema::Plan>;
    type OperatorId = Id<schema::Operator>;
    type PortId = Id<schema::Port>;

    fn engine(&self) -> Self::EngineId {
        self.engine_id
    }

    fn time_span(&self) -> SpanUnixNanoSec {
        self.store
            .time_span()
            .expect("the model contains at least one engine event")
    }

    fn queries(&self) -> Result<impl Iterator<Item = Self::QueryId>> {
        Ok(self.store.entity_ids::<schema::Query>()?)
    }

    fn query_epoch(&self, query_id: Self::QueryId) -> Result<TimeUnixNanoSec> {
        Ok(self.lookup(query_id)?.earliest_timestamp())
    }

    fn query_plans(
        &self,
        query_id: Self::QueryId,
    ) -> Result<impl Iterator<Item = Plan<Self::PlanId, Self::QueryId, Self::WorkerId>>> {
        Ok(self
            .child_events::<_, schema::Plan>(query_id)?
            .map(domain::plan))
    }

    fn plan(
        &self,
        plan_id: Self::PlanId,
    ) -> Result<Plan<Self::PlanId, Self::QueryId, Self::WorkerId>> {
        Ok(domain::plan(self.lookup(plan_id)?))
    }

    fn plan_operators(
        &self,
        plan_id: Self::PlanId,
    ) -> Result<impl Iterator<Item = Operator<'_, Self::OperatorId, Self::PlanId>>> {
        Ok(self
            .child_events::<_, schema::Operator>(plan_id)?
            .map(domain::operator))
    }

    fn plan_edges(&self, id: Self::PlanId) -> Result<impl Iterator<Item = Edge<Self::PortId>>> {
        Ok(domain::plan_edges(self.lookup(id)?))
    }

    fn operator(
        &self,
        operator_id: Self::OperatorId,
    ) -> Result<Operator<'_, Self::OperatorId, Self::PlanId>> {
        Ok(domain::operator(self.lookup(operator_id)?))
    }

    fn operator_ports(
        &self,
        operator_id: Self::OperatorId,
    ) -> Result<impl Iterator<Item = Port<Self::PortId, Self::OperatorId>>> {
        Ok(self
            .child_events::<_, schema::Port>(operator_id)?
            .map(domain::port))
    }

    fn operator_active_span(&self, id: Self::OperatorId) -> Option<SpanUnixNanoSec> {
        self.operator_spans.get(&id).copied()
    }

    fn port(&self, port_id: Self::PortId) -> Result<Port<Self::PortId, Self::OperatorId>> {
        Ok(domain::port(self.lookup(port_id)?))
    }
}

impl SiriusModel {
    /// Returns a stored handle or [`AnalyzerError::InvalidId`] if `id` does
    /// not identify an entity of type `E`.
    pub(crate) fn lookup<E>(&self, id: Id<E>) -> Result<<SiriusStore as EntityStore<E>>::Handle<'_>>
    where
        E: EntityMarker,
        SiriusStore: EntityStore<E, Error = quent_analyzer::Error>,
    {
        let uuid = id.uuid();
        self.store.entity(id)?.ok_or(AnalyzerError::InvalidId(uuid))
    }

    fn child_events<Parent, Child>(
        &self,
        parent_id: Id<Parent>,
    ) -> Result<impl Iterator<Item = <SiriusStore as EntityStore<Child>>::Handle<'_>>>
    where
        Parent: RefTreeEntityMarker,
        Child: RefTreeChildOf<Parent>,
        SiriusStore: EntityStore<Child, Error = quent_analyzer::Error>,
    {
        let parent = self
            .ref_tree
            .ref_tree(parent_id)
            .map_err(|error| match error {
                RefTreeError::MissingEntity(id) => AnalyzerError::InvalidId(id),
                other => quent_analyzer::Error::from(other).into(),
            })?;
        Ok(parent.children::<Child>().map(|child| {
            self.lookup(child.entity_id())
                .expect("the reference tree was built from this immutable store")
        }))
    }

    pub(crate) fn engine_events(&self) -> Result<impl EngineEvents> {
        self.lookup(self.engine_id)
    }

    pub(crate) fn query_view(
        &self,
        query_id: Id<schema::Query>,
    ) -> Result<SiriusModelQueryView<'_>> {
        SiriusModelQueryView::try_new(self, query_id)
    }

    pub(crate) fn resource_instance_name(&self, entity: SiriusEntityId) -> Option<&str> {
        Some(match entity {
            SiriusEntityId::GpuDevice(id) => self.lookup(id).ok()?.declaration().label(),
            SiriusEntityId::ThreadGroup(id) => self.lookup(id).ok()?.declaration().label(),
            SiriusEntityId::MemorySpace(id) => self.lookup(id).ok()?.declaration().label(),
            SiriusEntityId::Channel(id) => self.lookup(id).ok()?.declaration().label(),
            SiriusEntityId::TaskQueue(id) => self.lookup(id).ok()?.created().label(),
            SiriusEntityId::ExecutorThread(id) => self.lookup(id).ok()?.spawned().label(),
            SiriusEntityId::TaskManagerLoopThread(id) => self.lookup(id).ok()?.spawned().label(),
            _ => return None,
        })
    }

    pub(crate) fn fsm_display_order<'a>(
        &self,
        resources: impl IntoIterator<Item = &'a str>,
    ) -> Vec<FsmTypeSelection> {
        let mut order = vec![FsmTypeSelection::All];
        let mut task = false;
        let mut batch = false;
        for name in resources {
            task |= name != schema::ChannelEvent::NAME;
            batch |= matches!(
                name,
                schema::ChannelEvent::NAME | schema::MemorySpaceEvent::NAME
            );
        }
        if task {
            order.push(FsmTypeSelection::Type(Task::type_name().to_owned()));
        }
        if batch {
            order.push(FsmTypeSelection::Type(DataBatch::type_name().to_owned()));
        }
        order
    }

    pub(crate) fn resource_capacities_of(&self, id: Uuid) -> Result<&'static [CapacityDecl]> {
        self.resource_tree_entities
            .get(&id)
            .and_then(|node| self.resource_types.get(node.entity.type_name()))
            .copied()
            .ok_or(AnalyzerError::InvalidId(id))
    }

    pub(crate) fn resource_capacities(&self, name: &str) -> Result<&'static [CapacityDecl]> {
        self.resource_types
            .get(name)
            .copied()
            .ok_or_else(|| AnalyzerError::Validation(format!("unknown resource type {name}")))
    }

    pub(crate) fn parent_id(&self, entity: SiriusEntityId) -> Option<Uuid> {
        self.resource_tree_entities
            .get(&entity.uuid())
            .and_then(|node| node.parent)
    }

    pub(crate) fn resources(&self) -> impl Iterator<Item = SiriusEntityId> + '_ {
        self.resource_tree_entities
            .values()
            .map(|node| node.entity)
            .filter(|entity| self.resource_types.contains_key(entity.type_name()))
    }

    pub(crate) fn resource_groups(&self) -> impl Iterator<Item = SiriusEntityId> + '_ {
        self.resource_tree_entities
            .values()
            .map(|node| node.entity)
            .filter(|&entity| is_resource_group(entity))
    }

    pub(crate) fn resource_ids_of_type(
        &self,
        root: Uuid,
        name: &str,
        visible: Option<&HashSet<Uuid>>,
    ) -> Result<HashSet<Uuid>> {
        if visible.is_some_and(|ids| !ids.contains(&root)) {
            return Err(AnalyzerError::InvalidId(root));
        }
        let mut resources = HashSet::default();
        if !self.resource_tree_entities.contains_key(&root) {
            // A valid entity outside the resource tree has no resources below it.
            return self
                .ref_tree
                .children(root)
                .map(|_| resources)
                .map_err(|_| AnalyzerError::InvalidId(root));
        }
        if !self.resource_types.contains_key(name) {
            return Ok(resources);
        }

        let mut pending = vec![root];
        while let Some(id) = pending.pop() {
            if visible.is_some_and(|ids| !ids.contains(&id)) {
                continue;
            }
            if self.resource_tree_entities[&id].entity.type_name() == name {
                resources.insert(id);
            }
            pending.extend(self.children.get(&id).into_iter().flatten().copied());
        }
        Ok(resources)
    }

    pub(crate) fn extend_visible(&self, visible: &mut HashSet<Uuid>) {
        // Groups and resources are indexed in parent-before-child order.
        for (&id, node) in &self.resource_tree_entities {
            if node.parent.is_some_and(|id| visible.contains(&id)) {
                visible.insert(id);
            }
        }
    }

    /// Returns the resource hierarchy across all workers.
    pub fn resource_tree(&self) -> Result<ResourceTree<EntityRef>> {
        self.resource_tree_ui(&self.resource_tree_entities.keys().copied().collect())
    }

    pub(crate) fn resolve_scope(&self, scope: &EntityScope) -> Result<HashSet<Uuid>> {
        match scope {
            EntityScope::Resource { resource_id } => {
                self.resource_capacities_of(*resource_id)?;
                Ok([*resource_id].into_iter().collect())
            }
            EntityScope::ResourceGroup {
                resource_group_id,
                resource_type_name,
            } => self.resource_ids_of_type(*resource_group_id, resource_type_name, None),
        }
    }

    pub(crate) fn resource_tree_ui(
        &self,
        visible: &HashSet<Uuid>,
    ) -> Result<ResourceTree<EntityRef>> {
        Ok(self
            .resource_tree_node(self.engine_id.uuid(), visible)?
            .unwrap_or_else(|| {
                ResourceTree::ResourceGroup(ResourceGroupNode {
                    id: EntityRef::Engine(self.engine_id.uuid()),
                    children: Vec::new(),
                })
            }))
    }

    fn resource_tree_node(
        &self,
        id: Uuid,
        visible: &HashSet<Uuid>,
    ) -> Result<Option<ResourceTree<EntityRef>>> {
        let Some(node) = self.resource_tree_entities.get(&id) else {
            return Ok(None);
        };
        let entity = node.entity;

        let mut children = self
            .children
            .get(&id)
            .into_iter()
            .flatten()
            .copied()
            .filter(|child| visible.contains(child));
        if self.resource_types.contains_key(entity.type_name()) {
            if children.next().is_some() {
                return Err(AnalyzerError::Validation(
                    "UI resource tree cannot represent a resource with children".to_owned(),
                ));
            }
            return Ok(Some(ResourceTree::Resource(ui_entity_ref(entity))));
        }

        let mut nodes = Vec::new();
        for child in children {
            nodes.extend(self.resource_tree_node(child, visible)?);
        }
        Ok((!nodes.is_empty()).then(|| {
            ResourceTree::ResourceGroup(ResourceGroupNode {
                id: ui_entity_ref(entity),
                children: nodes,
            })
        }))
    }
}

impl SiriusModel {
    pub(crate) fn try_new(engine_id: Id<schema::Engine>, store: SiriusStore) -> Result<Self> {
        if engine_id.uuid().is_nil() {
            return Err(AnalyzerError::Validation(
                "engine id cannot be nil".to_owned(),
            ));
        }
        let mut engine_ids = store.entity_ids::<schema::Engine>()?;
        let Some(first_engine_id) = engine_ids.next() else {
            return Err(AnalyzerError::Validation(format!(
                "engine {} has no events",
                engine_id.uuid()
            )));
        };
        if first_engine_id != engine_id || engine_ids.next().is_some() {
            return Err(AnalyzerError::Validation(
                "multiple engine instances in one model".to_owned(),
            ));
        }
        drop(engine_ids);

        for query in store.entities::<schema::Query>()? {
            validate_fsm(query)?;
        }
        for task in store.entities::<schema::Task>()? {
            validate_fsm(task)?;
        }
        for batch in store.entities::<schema::DataBatch>()? {
            validate_fsm(batch)?;
        }
        let ref_tree = store.build_ref_tree_index()?;
        if !ref_tree.roots().eq([engine_id.uuid()]) {
            return Err(AnalyzerError::Validation(
                "the engine must be the only reference tree root".into(),
            ));
        }
        let resource_types = IndexMap::from([
            resource::<schema::TaskQueue>(),
            resource::<schema::TaskManagerLoopThread>(),
            resource::<schema::ExecutorThread>(),
            resource::<schema::MemorySpace>(),
            resource::<schema::Channel>(),
        ]);
        let mut resource_tree_entities = IndexMap::new();
        let mut children = HashMap::<Uuid, Vec<Uuid>>::default();
        resource_tree_entities.insert(
            engine_id.uuid(),
            ResourceNode {
                entity: SiriusEntityId::Engine(engine_id),
                parent: None,
                worker: None,
            },
        );
        let mut add = |entity: SiriusEntityId, parent: Uuid| {
            // Inherit ownership once per node so each claim needs only one lookup.
            let worker = match entity {
                SiriusEntityId::Worker(worker) => Some(worker),
                _ => resource_tree_entities[&parent].worker,
            };
            resource_tree_entities.insert(
                entity.uuid(),
                ResourceNode {
                    entity,
                    parent: Some(parent),
                    worker,
                },
            );
            children.entry(parent).or_default().push(entity.uuid());
        };
        for worker in store.entity_ids::<schema::Worker>()? {
            add(SiriusEntityId::Worker(worker), engine_id.uuid());
        }
        for gpu in store.entities::<schema::GpuDevice>()? {
            add(
                SiriusEntityId::GpuDevice(gpu.id()),
                gpu.declaration().worker_id().target,
            );
        }
        // Worker is the schema parent. Group GPU-local resources under the device in the UI.
        let group = |worker: Uuid,
                     gpu: Option<&quent_events::EntityRef<schema::GpuDevice>>|
         -> Result<Uuid> {
            let Some(gpu) = gpu else { return Ok(worker) };
            if store
                .entity::<schema::GpuDevice>(gpu.target)?
                .is_none_or(|g| g.declaration().worker_id().target != worker)
            {
                return Err(AnalyzerError::Validation(format!(
                    "GPU {} does not belong to worker {worker}",
                    gpu.target
                )));
            }
            Ok(gpu.target)
        };
        for e in store.entities::<schema::ThreadGroup>()? {
            let d = e.declaration();
            add(
                SiriusEntityId::ThreadGroup(e.id()),
                group(d.worker_id().target, d.gpu_device_id().as_ref())?,
            );
        }
        for e in store.entities::<schema::MemorySpace>()? {
            let d = e.declaration();
            add(
                SiriusEntityId::MemorySpace(e.id()),
                group(d.worker_id().target, d.gpu_id().as_ref())?,
            );
        }
        for e in store.entities::<schema::Channel>()? {
            let d = e.declaration();
            add(
                SiriusEntityId::Channel(e.id()),
                group(d.worker_id().target, d.gpu_id().as_ref())?,
            );
        }
        for e in store.entities::<schema::TaskQueue>()? {
            let d = e.created();
            add(
                SiriusEntityId::TaskQueue(e.id()),
                group(d.worker_id().target, d.gpu_device_id().as_ref())?,
            );
        }
        for e in store.entities::<schema::ExecutorThread>()? {
            add(
                SiriusEntityId::ExecutorThread(e.id()),
                e.spawned().group_id().target,
            );
        }
        for e in store.entities::<schema::TaskManagerLoopThread>()? {
            add(
                SiriusEntityId::TaskManagerLoopThread(e.id()),
                e.spawned().group_id().target,
            );
        }
        let mut model = Self {
            engine_id,
            store,
            ref_tree,
            resource_tree_entities,
            resource_types,
            children,
            operator_spans: HashMap::default(),
            resource_group_types: HashMap::default(),
            batches: HashMap::default(),
            consumers: HashMap::default(),
            inputs: HashMap::default(),
        };
        model.validate_plans()?;
        for channel in model.store.entities::<schema::Channel>()? {
            let declaration = channel.declaration();
            for tier in [declaration.source_tier(), declaration.destination_tier()] {
                model.validate_resource(
                    SiriusEntityId::MemorySpace(tier.into()),
                    declaration.worker_id().into(),
                    SiriusEntityId::Channel(channel.id()),
                )?;
            }
        }
        model.resource_group_types = derive_resource_scope_types(&model);
        model.index_activity()?;
        Ok(model)
    }

    fn validate_plans(&self) -> Result<()> {
        for query in self.queries()? {
            let mut plans = self.query_plans(query)?.peekable();
            // A query can finish before Sirius declares its plan.
            if plans.peek().is_none() {
                continue;
            }
            for plan in PlanTree::try_new(plans, query)?.iter() {
                if let Some(worker) = plan.worker
                    && self.store.entity(worker)?.is_none()
                {
                    return Err(AnalyzerError::Validation(format!(
                        "Plan {} references missing Worker {}",
                        plan.id.uuid(),
                        worker.uuid(),
                    )));
                }
                let mut operators = DiGraphMap::<Uuid, ()>::new();
                for edge in self.plan_edges(plan.id)? {
                    let source = self.plan_port_owner(plan.id, edge.source)?;
                    let target = self.plan_port_owner(plan.id, edge.target)?;
                    operators.add_edge(source.uuid(), target.uuid(), ());
                }
                if let Err(cycle) = toposort(&operators, None) {
                    return Err(AnalyzerError::Validation(format!(
                        "Plan {} contains a cycle involving Operator {}",
                        plan.id.uuid(),
                        cycle.node_id(),
                    )));
                }
            }
        }
        Ok(())
    }

    fn plan_port_owner(
        &self,
        plan: Id<schema::Plan>,
        port: Id<schema::Port>,
    ) -> Result<Id<schema::Operator>> {
        if let Some(operator) = self.store.entity(port)?.and_then(|p| p.parent_id())
            && self.lookup(operator)?.parent_id() == Some(plan)
        {
            return Ok(operator);
        }
        Err(AnalyzerError::Validation(format!(
            "Plan {} references port {} outside the plan",
            plan.uuid(),
            port.uuid(),
        )))
    }

    pub(crate) fn pipeline_worker_id(
        &self,
        id: Id<schema::Operator>,
    ) -> Result<Id<schema::Worker>> {
        let plan = self.lookup(id)?.parent_id().ok_or_else(|| {
            AnalyzerError::Validation(format!("Operator {} has no plan", id.uuid()))
        })?;
        self.plan(plan)?.worker_id.ok_or_else(|| {
            AnalyzerError::Validation(format!("Operator {} has no worker", id.uuid()))
        })
    }

    pub(crate) fn data_batch_on_worker(
        &self,
        worker: Id<schema::Worker>,
        number: u64,
    ) -> Option<&DataBatch> {
        self.store
            .entity(self.batches.get(&(worker, number)).copied().flatten()?)
            .ok()?
    }

    pub(crate) fn batch_matches(
        &self,
        batch: &DataBatch,
        operators: &HashSet<Id<schema::Operator>>,
    ) -> bool {
        operators.is_empty() || self.batch_operator(batch, operators).is_some()
    }

    pub(crate) fn batch_operator(
        &self,
        batch: &DataBatch,
        operators: &HashSet<Id<schema::Operator>>,
    ) -> Option<Id<schema::Operator>> {
        batch
            .parent_id()
            .filter(|id| operators.contains(id))
            .or_else(|| {
                self.consumers
                    .get(&batch.id())?
                    .intersection(operators)
                    .copied()
                    .min_by_key(|id| id.uuid())
            })
    }

    fn validate_resource(
        &self,
        resource: SiriusEntityId,
        worker: Id<schema::Worker>,
        claimant: SiriusEntityId,
    ) -> Result<()> {
        let id = resource.uuid();
        let Some(owner) = self
            .resource_tree_entities
            .get(&id)
            .filter(|node| node.entity == resource)
            .and_then(|node| node.worker)
        else {
            return Err(AnalyzerError::Validation(format!(
                "resource {id} does not identify a {}",
                resource.type_name()
            )));
        };
        if owner != worker {
            return Err(AnalyzerError::Validation(format!(
                "{} {} on worker {} references {} {id} on worker {}",
                claimant.type_name(),
                claimant.uuid(),
                worker.uuid(),
                resource.type_name(),
                owner.uuid(),
            )));
        }
        Ok(())
    }

    fn index_activity(&mut self) -> Result<()> {
        let mut spans = HashMap::<Id<schema::Operator>, SpanUnixNanoSec>::default();
        let mut record = |id: Id<schema::Operator>, span: Option<SpanUnixNanoSec>| {
            if let Some(span) = span {
                spans
                    .entry(id)
                    .and_modify(|s| *s = s.extend(&span))
                    .or_insert(span);
            }
        };
        for batch in self.store.entities::<schema::DataBatch>()? {
            let producer = batch.parent_id().expect("validated batch");
            let worker = self.pipeline_worker_id(producer)?;
            record(producer, batch.active_span());
            for (_, _, claim) in batch.usages() {
                self.validate_resource(
                    claim.resource,
                    worker,
                    SiriusEntityId::DataBatch(batch.id()),
                )?;
            }
            for transfer in batch.in_transit() {
                let channel = self.lookup::<schema::Channel>(transfer.channel().into())?;
                let declaration = channel.declaration();
                let source = transfer.source_memory().target;
                let destination = transfer.dest_memory().target;
                if source != declaration.source_tier().target
                    || destination != declaration.destination_tier().target
                {
                    return Err(AnalyzerError::Validation(format!(
                        "DataBatch {} transfers from {source} to {destination}, but Channel {} goes from {} to {}",
                        batch.id().uuid(),
                        channel.id().uuid(),
                        declaration.source_tier().target,
                        declaration.destination_tier().target,
                    )));
                }
            }
            let number = *batch
                .constructed()
                .expect("validated batch")
                .data_batch_id();
            // Reused numbers on the same worker cannot be resolved unambiguously.
            self.batches
                .entry((worker, number))
                .and_modify(|entry| *entry = None)
                .or_insert(Some(batch.id()));
        }
        for task in self.store.entities::<schema::Task>()? {
            let op = task.parent_id().expect("validated task");
            let worker = self.pipeline_worker_id(op)?;
            record(op, task.active_span());
            for (_, _, claim) in task.usages() {
                self.validate_resource(claim.resource, worker, SiriusEntityId::Task(task.id()))?;
            }
            for compute in task.computing() {
                for &number in compute.input_batch_ids() {
                    if let Some(&Some(id)) = self.batches.get(&(worker, number)) {
                        self.consumers.entry(id).or_default().insert(op);
                        self.inputs.entry(op).or_default().insert(id);
                    }
                }
            }
        }
        self.operator_spans = spans;
        Ok(())
    }
}
