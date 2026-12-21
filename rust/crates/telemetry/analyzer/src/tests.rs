//! Generated-schema ingestion and UI response tests.

use quent_analyzer::{Entity, Model};
use quent_dynamic_attributes::DynamicAttribute;
use quent_events::{EntityRef, Event};
use quent_query_engine_analyzer::ui::UiAnalyzer;
use quent_query_engine_ui::{OperatorFilter, QueryFilter};
use quent_ui::timeline::{categorical::CategoricalTimelineRequest, request::TimelineConfig};
use sirius_telemetry_store::{self as s, SiriusEvent as E};
use uuid::Uuid;

use crate::{DataBatchExt, SiriusUiAnalyzer};

const SECOND: u64 = 1_000_000_000;
const EPOCH: u64 = 1_000_000_000_000;
const GPU_SPACE_LABEL: &str = "memory_space(tier=GPU, device_id=0, limit=1000)";
const HOST_SPACE_LABEL: &str = "memory_space(tier=HOST, device_id=0, limit=1000)";

fn id(n: u128) -> Uuid {
    Uuid::from_u128(n)
}
fn ev(n: u128, t: u64, data: E) -> Event<E> {
    Event::new(id(n), EPOCH + t * SECOND, data)
}

fn query_attempt(n: u128, query: u128) -> [Event<E>; 3] {
    use s::QueryAttemptEvent::*;
    let event = |t, data| ev(n, t, E::QueryAttempt(data));
    [
        event(
            0,
            Created {
                seq: 0,
                query_id: EntityRef::new(id(query), ()),
                execution_number: None,
                attempt_number: 1,
            },
        ),
        event(0, Executing { seq: 1 }),
        event(
            9,
            Finished {
                seq: 2,
                success: true,
            },
        ),
    ]
}

fn worker_query(n: u128, attempt: u128, worker: u128) -> [Event<E>; 4] {
    use s::WorkerQueryEvent::*;
    let event = |t, data| ev(n, t, E::WorkerQuery(data));
    [
        event(
            0,
            Init {
                seq: 0,
                query_attempt_id: EntityRef::new(id(attempt), ()),
                worker_id: EntityRef::new(id(worker), ()),
            },
        ),
        event(1, Planning { seq: 1 }),
        event(2, Executing { seq: 2 }),
        event(
            9,
            Finished {
                seq: 3,
                success: true,
            },
        ),
    ]
}

fn fixture() -> Vec<Event<E>> {
    let mut events = vec![
        ev(
            1,
            0,
            E::Engine(s::EngineEvent::Init {
                label: Some("Sirius".into()),
            }),
        ),
        ev(
            2,
            0,
            E::Worker(s::WorkerEvent::Init {
                parent_engine_id: EntityRef::new(id(1), ()),
                process_id: "42".into(),
                tag: "worker".into(),
            }),
        ),
        ev(
            3,
            0,
            E::QueryGroup(s::QueryGroupEvent::Declaration {
                label: "group".into(),
                engine_id: EntityRef::new(id(1), ()),
            }),
        ),
        ev(
            4,
            0,
            E::Query(s::QueryEvent::Received {
                seq: 0,
                instance_name: "select".into(),
                query_group_id: EntityRef::new(id(3), ()),
            }),
        ),
        ev(4, 0, E::Query(s::QueryEvent::Running { seq: 1 })),
        ev(
            4,
            10,
            E::Query(s::QueryEvent::Finished {
                seq: 2,
                success: true,
            }),
        ),
        ev(
            5,
            1,
            E::Plan(s::PlanEvent::Declaration {
                worker_query_id: EntityRef::new(id(19), ()),
                label: "plan".into(),
                edges: vec![],
            }),
        ),
        ev(
            6,
            0,
            E::Operator(s::OperatorEvent::Declaration {
                plan_id: EntityRef::new(id(5), ()),
                label: "scan".into(),
                type_name: "scan".into(),
                custom_attributes: Default::default(),
            }),
        ),
        ev(
            7,
            0,
            E::GpuDevice(s::GpuDeviceEvent::Declaration {
                label: "gpu-0".into(),
                worker_id: EntityRef::new(id(2), ()),
                ordinal: 0,
            }),
        ),
        ev(
            8,
            0,
            E::MemorySpace(s::MemorySpaceEvent::Declaration {
                label: GPU_SPACE_LABEL.into(),
                bounds: s::MemorySpaceBounds { bytes: 1000 },
                worker_id: EntityRef::new(id(2), ()),
                gpu_id: Some(EntityRef::new(id(7), ())),
            }),
        ),
        ev(
            9,
            0,
            E::TaskQueue(s::TaskQueueEvent::Created {
                worker_id: EntityRef::new(id(2), ()),
                gpu_device_id: Some(EntityRef::new(id(7), ())),
                label: "queue".into(),
            }),
        ),
        ev(
            10,
            0,
            E::TaskManagerLoopThread(s::TaskManagerLoopThreadEvent::Spawned {
                label: "manager".into(),
                group_id: EntityRef::new(id(11), ()),
            }),
        ),
        ev(
            11,
            0,
            E::ThreadGroup(s::ThreadGroupEvent::Declaration {
                label: "threads".into(),
                worker_id: EntityRef::new(id(2), ()),
                gpu_device_id: Some(EntityRef::new(id(7), ())),
            }),
        ),
        ev(
            12,
            0,
            E::ExecutorThread(s::ExecutorThreadEvent::Spawned {
                label: "executor".into(),
                group_id: EntityRef::new(id(11), ()),
            }),
        ),
        ev(
            13,
            2,
            E::DataBatch(s::DataBatchEvent::Constructed {
                seq: 0,
                data_batch_id: 77,
                producer_pipeline_id: EntityRef::new(id(6), ()),
            }),
        ),
        ev(
            13,
            3,
            E::DataBatch(s::DataBatchEvent::Stationary {
                seq: 1,
                memory: EntityRef::new(id(8), s::MemorySpaceUsage { bytes: 400 }),
            }),
        ),
        ev(
            13,
            8,
            E::DataBatch(s::DataBatchEvent::Destructed { seq: 2 }),
        ),
        ev(
            14,
            2,
            E::Task(s::TaskEvent::Created {
                seq: 0,
                pipeline_uuid: EntityRef::new(id(6), ()),
            }),
        ),
        ev(
            14,
            3,
            E::Task(s::TaskEvent::Queued {
                seq: 1,
                queue: EntityRef::new(id(9), s::TaskQueueUsage { entries: 1 }),
            }),
        ),
        ev(
            14,
            4,
            E::Task(s::TaskEvent::Reserving {
                seq: 2,
                requested_bytes: 400,
                input_basis: 400,
                peak_estimate: 400,
                bytes_to_materialize: 0,
                manager_thread: EntityRef::new(id(10), s::TaskManagerLoopThreadUsage),
            }),
        ),
        ev(
            14,
            5,
            E::Task(s::TaskEvent::Preparing {
                seq: 3,
                origin_tier: "GPU".into(),
                target_tier: "GPU".into(),
                input_bytes: 400,
                executor_thread: EntityRef::new(id(12), s::ExecutorThreadUsage),
                reservation: EntityRef::new(id(8), s::MemorySpaceUsage { bytes: 100 }),
            }),
        ),
        ev(
            14,
            6,
            E::Task(s::TaskEvent::Computing {
                seq: 4,
                current_operator_id: 0,
                input_bytes: 400,
                input_batch_ids: vec![77],
                peak_allocated_bytes: 100,
                executor_thread: EntityRef::new(id(12), s::ExecutorThreadUsage),
                reservation: EntityRef::new(id(8), s::MemorySpaceUsage { bytes: 100 }),
            }),
        ),
        ev(
            14,
            8,
            E::Task(s::TaskEvent::Finalizing {
                seq: 5,
                success: true,
            }),
        ),
    ];
    events.extend(query_attempt(18, 4));
    events.extend(worker_query(19, 18, 2));
    events.sort_by_key(|e| e.timestamp);
    events
}

#[test]
fn query_without_a_plan() {
    let events = fixture()
        .into_iter()
        .filter(|event| matches!(event.data, E::Engine(_) | E::QueryGroup(_) | E::Query(_)));
    let analyzer = SiriusUiAnalyzer::try_new(id(1), events).unwrap();
    let bundle = analyzer.query_bundle(id(4)).unwrap();
    let root = &bundle.plan_tree;
    let plan = &bundle.entities.plans[&root.id];

    assert_eq!(bundle.entities.plans.len(), 1);
    assert_eq!(plan.instance_name.as_deref(), Some("No plan recorded"));
    assert!(plan.edges.is_empty() && root.children.is_empty());
    assert!(plan.worker_id.is_none() && root.worker.is_none());
    assert!(analyzer.model.plans.is_empty());
}

#[test]
fn generated_events_feed_query_bundle() {
    let analyzer = SiriusUiAnalyzer::try_new(id(1), fixture().into_iter()).unwrap();
    assert_eq!(
        analyzer
            .query_bundle(id(4))
            .unwrap()
            .entities
            .operators
            .len(),
        1
    );
    assert_eq!(analyzer.model.data_batches[&id(13)].numeric_id(), Some(77));
    assert_eq!(
        analyzer
            .model
            .data_batch_by_number(id(6), 77)
            .map(|b| b.id()),
        Some(id(13))
    );
    assert!(analyzer.model.try_entity_ref(id(13)).is_ok());
}

#[test]
fn data_flow_has_rate_residency_and_working_space() {
    let analyzer = SiriusUiAnalyzer::try_new(id(1), fixture().into_iter()).unwrap();
    let response = analyzer
        .data_flow_timeline(CategoricalTimelineRequest {
            measures: vec![],
            config: TimelineConfig {
                num_bins: 10,
                start: 0.0,
                end: 10.0,
            },
            app_params: QueryFilter { query_id: id(4) },
        })
        .unwrap();
    let series = &response.operators[&id(6)].values;
    assert_eq!(
        series["input_bytes_per_sec"]["computing"][GPU_SPACE_LABEL][6],
        200.0
    );
    assert_eq!(
        series["input_bytes_per_sec"]["computing"][GPU_SPACE_LABEL][7],
        200.0
    );
    assert_eq!(series["bytes"]["stationary"][GPU_SPACE_LABEL][4], 400.0);
    assert_eq!(
        series["bytes"]["task_working_space"][GPU_SPACE_LABEL][6],
        100.0
    );
    assert_eq!(series["count"]["precompute"][GPU_SPACE_LABEL][4], 1.0);
    assert_eq!(series["count"]["computing"][GPU_SPACE_LABEL][6], 1.0);
    assert_eq!(series["bytes"]["computing"][GPU_SPACE_LABEL][6], 400.0);
    assert_eq!(
        response.decl.default_measure.as_deref(),
        Some("input_bytes_per_sec")
    );
}

#[test]
fn rate_respects_partial_windows_and_measure_filter() {
    let analyzer = SiriusUiAnalyzer::try_new(id(1), fixture().into_iter()).unwrap();
    let response = analyzer
        .data_flow_timeline(CategoricalTimelineRequest {
            measures: vec!["input_bytes_per_sec".into()],
            config: TimelineConfig {
                num_bins: 1,
                start: 5.5,
                end: 6.5,
            },
            app_params: QueryFilter { query_id: id(4) },
        })
        .unwrap();
    let series = &response.operators[&id(6)].values;
    assert_eq!(
        series["input_bytes_per_sec"]["computing"][GPU_SPACE_LABEL],
        vec![100.0]
    );
    assert_eq!(series.len(), 1);
    assert_eq!(response.decl.measures.len(), 1);

    assert!(
        analyzer
            .data_flow_timeline(CategoricalTimelineRequest {
                measures: vec!["bogus".into()],
                config: TimelineConfig {
                    num_bins: 1,
                    start: 0.0,
                    end: 10.0
                },
                app_params: QueryFilter { query_id: id(4) },
            })
            .is_err()
    );
}

#[test]
fn duplicate_ids_in_one_compute_stage_count_once() {
    let mut events = fixture();
    for event in &mut events {
        if let E::Task(s::TaskEvent::Computing {
            input_batch_ids, ..
        }) = &mut event.data
        {
            input_batch_ids.push(77);
        }
    }
    let analyzer = SiriusUiAnalyzer::try_new(id(1), events.into_iter()).unwrap();
    let response = analyzer
        .data_flow_timeline(CategoricalTimelineRequest {
            measures: vec!["count".into()],
            config: TimelineConfig {
                num_bins: 10,
                start: 0.0,
                end: 10.0,
            },
            app_params: QueryFilter { query_id: id(4) },
        })
        .unwrap();
    assert_eq!(
        response.operators[&id(6)].values["count"]["computing"][GPU_SPACE_LABEL][6],
        1.0
    );
    assert_eq!(response.decl.default_measure.as_deref(), Some("count"));
}

#[test]
fn transit_does_not_double_count_batch_bytes() {
    let mut events = fixture();
    events.retain(|event| {
        event.id != id(13)
            || !matches!(
                event.data,
                E::DataBatch(s::DataBatchEvent::Destructed { .. })
            )
    });
    events.extend([
        ev(
            16,
            0,
            E::MemorySpace(s::MemorySpaceEvent::Declaration {
                label: HOST_SPACE_LABEL.into(),
                bounds: s::MemorySpaceBounds { bytes: 1000 },
                worker_id: EntityRef::new(id(2), ()),
                gpu_id: None,
            }),
        ),
        ev(
            17,
            0,
            E::Channel(s::ChannelEvent::Declaration {
                source_tier: EntityRef::new(id(8), ()),
                destination_tier: EntityRef::new(id(16), ()),
                worker_id: EntityRef::new(id(2), ()),
                gpu_id: Some(EntityRef::new(id(7), ())),
                label: "copy".into(),
            }),
        ),
        ev(
            13,
            5,
            E::DataBatch(s::DataBatchEvent::InTransit {
                seq: 2,
                source_memory: EntityRef::new(id(8), s::MemorySpaceUsage { bytes: 400 }),
                dest_memory: EntityRef::new(id(16), s::MemorySpaceUsage { bytes: 400 }),
                channel: EntityRef::new(id(17), s::ChannelUsage { bytes: 400 }),
            }),
        ),
        ev(
            13,
            7,
            E::DataBatch(s::DataBatchEvent::Stationary {
                seq: 3,
                memory: EntityRef::new(id(16), s::MemorySpaceUsage { bytes: 400 }),
            }),
        ),
        ev(
            13,
            8,
            E::DataBatch(s::DataBatchEvent::Destructed { seq: 4 }),
        ),
    ]);
    let analyzer = SiriusUiAnalyzer::try_new(id(1), events.into_iter()).unwrap();
    let response = analyzer
        .data_flow_timeline(CategoricalTimelineRequest {
            measures: vec![],
            config: TimelineConfig {
                num_bins: 10,
                start: 0.0,
                end: 10.0,
            },
            app_params: QueryFilter { query_id: id(4) },
        })
        .unwrap();
    let series = &response.operators[&id(6)].values;
    assert_eq!(series["count"]["computing"]["IN_TRANSIT"][6], 1.0);
    assert_eq!(series["count"]["computing"][HOST_SPACE_LABEL][7], 1.0);
    assert_eq!(series["bytes"]["stationary"][HOST_SPACE_LABEL][7], 400.0);
    assert!(!series["bytes"]["computing"].contains_key("IN_TRANSIT"));
}

#[test]
fn empty_query_has_supported_empty_data_flow() {
    let events = fixture()
        .into_iter()
        .filter(|event| event.id != id(13) && event.id != id(14));
    let analyzer = SiriusUiAnalyzer::try_new(id(1), events).unwrap();
    let response = analyzer
        .data_flow_timeline(CategoricalTimelineRequest {
            measures: vec![],
            config: TimelineConfig {
                num_bins: 10,
                start: 0.0,
                end: 10.0,
            },
            app_params: QueryFilter { query_id: id(4) },
        })
        .unwrap();
    assert!(response.operators.is_empty());
    assert!(
        response
            .decl
            .measures
            .iter()
            .any(|measure| measure.name == "input_bytes_per_sec")
    );
}

#[test]
fn resource_timelines_and_entity_listing_use_generated_fsms() {
    use quent_ui::entities::request::{
        EntityListEntry, EntityListFilter, EntityListRequest, EntitySortKey, Sort, SortDir,
        TimeWindow,
    };
    use quent_ui::timeline::{
        request::{EntityFilter, ResourceTimelineRequest, SingleTimelineRequest, TimelineRequest},
        response::ResourceTimeline,
    };

    let analyzer = SiriusUiAnalyzer::try_new(id(1), fixture().into_iter()).unwrap();
    let config = TimelineConfig {
        num_bins: 10,
        start: 0.0,
        end: 10.0,
    };
    for (entity_type, state) in [("task", "computing"), ("data_batch", "stationary")] {
        let response = analyzer
            .single_resource_timeline(SingleTimelineRequest {
                entry: TimelineRequest::Resource(ResourceTimelineRequest {
                    resource_id: id(8),
                    long_entities_threshold_s: None,
                    entity_filter: EntityFilter {
                        entity_type_name: Some(entity_type.into()),
                    },
                    application: OperatorFilter {
                        operator_ids: vec![id(6)],
                    },
                    config,
                }),
                app_params: QueryFilter { query_id: id(4) },
            })
            .unwrap();
        let ResourceTimeline::BinnedByState(data) = response.data else {
            panic!("state timeline expected")
        };
        assert!(data.capacities_states_values["bytes"].contains_key(state));
    }

    let listed = analyzer
        .list_entities(EntityListRequest {
            entry: EntityListEntry {
                window: TimeWindow {
                    start: 0.0,
                    end: 10.0,
                },
                filter: EntityListFilter {
                    entity_type_name: Some("data_batch".into()),
                    ..Default::default()
                },
                sort: Sort {
                    key: EntitySortKey::UsageDuration,
                    dir: SortDir::Desc,
                },
                page: None,
                application: OperatorFilter {
                    operator_ids: vec![id(6)],
                },
            },
            app_params: QueryFilter { query_id: id(4) },
        })
        .unwrap();
    assert_eq!(listed.total, 1);
    assert_eq!(listed.items[0].entity.fsm.id, id(13));
}

#[test]
fn duplicate_numeric_batch_id_on_one_worker_is_left_unresolved() {
    let mut events = fixture();
    events.extend([
        ev(
            15,
            2,
            E::DataBatch(s::DataBatchEvent::Constructed {
                seq: 0,
                data_batch_id: 77,
                producer_pipeline_id: EntityRef::new(id(6), ()),
            }),
        ),
        ev(
            15,
            3,
            E::DataBatch(s::DataBatchEvent::Stationary {
                seq: 1,
                memory: EntityRef::new(id(8), s::MemorySpaceUsage { bytes: 1 }),
            }),
        ),
        ev(
            15,
            8,
            E::DataBatch(s::DataBatchEvent::Destructed { seq: 2 }),
        ),
    ]);
    let analyzer = SiriusUiAnalyzer::try_new(id(1), events.into_iter()).unwrap();
    // Both batches survive; only the ambiguous number lookup is withheld.
    assert!(analyzer.model.data_batches.contains_key(&id(13)));
    assert!(analyzer.model.data_batches.contains_key(&id(15)));
    assert!(analyzer.model.data_batch_by_number(id(6), 77).is_none());
}

fn two_worker_fixture() -> Vec<Event<E>> {
    let mut events = fixture();
    events.extend(worker_query(44, 18, 40));
    events.extend([
        ev(
            40,
            0,
            E::Worker(s::WorkerEvent::Init {
                parent_engine_id: EntityRef::new(id(1), ()),
                process_id: "43".into(),
                tag: "worker".into(),
            }),
        ),
        ev(
            41,
            1,
            E::Plan(s::PlanEvent::Declaration {
                worker_query_id: EntityRef::new(id(44), ()),
                label: "remote-plan".into(),
                edges: vec![s::Edge {
                    source: EntityRef::new(id(46), ()),
                    target: EntityRef::new(id(47), ()),
                }],
            }),
        ),
        ev(
            42,
            1,
            E::Operator(s::OperatorEvent::Declaration {
                plan_id: EntityRef::new(id(41), ()),
                label: "remote-scan".into(),
                type_name: "scan".into(),
                custom_attributes: Default::default(),
            }),
        ),
        // A real worker edge makes accidental aggregation into the root observable.
        ev(
            45,
            1,
            E::Operator(s::OperatorEvent::Declaration {
                plan_id: EntityRef::new(id(41), ()),
                label: "remote-filter".into(),
                type_name: "filter".into(),
                custom_attributes: Default::default(),
            }),
        ),
        ev(
            46,
            1,
            E::Port(s::PortEvent::Declaration {
                operator_id: EntityRef::new(id(42), ()),
                label: "output".into(),
            }),
        ),
        ev(
            47,
            1,
            E::Port(s::PortEvent::Declaration {
                operator_id: EntityRef::new(id(45), ()),
                label: "input".into(),
            }),
        ),
        // Same engine-native number (77) as batch 13, but produced on worker 40.
        ev(
            43,
            2,
            E::DataBatch(s::DataBatchEvent::Constructed {
                seq: 0,
                data_batch_id: 77,
                producer_pipeline_id: EntityRef::new(id(42), ()),
            }),
        ),
        ev(
            43,
            3,
            E::DataBatch(s::DataBatchEvent::Stationary {
                seq: 1,
                memory: EntityRef::new(id(8), s::MemorySpaceUsage { bytes: 1 }),
            }),
        ),
        ev(
            43,
            8,
            E::DataBatch(s::DataBatchEvent::Destructed { seq: 2 }),
        ),
    ]);
    events
}

#[test]
fn distributed_root_is_ui_only() {
    let analyzer = SiriusUiAnalyzer::try_new(id(1), two_worker_fixture().into_iter()).unwrap();
    let bundle = analyzer.query_bundle(id(4)).unwrap();
    let root = &bundle.plan_tree;
    assert!(
        bundle
            .entities
            .query
            .custom_attributes
            .contains(&DynamicAttribute::string(
                "worker_queries",
                "1 [worker-42 successful, worker-43 successful]",
            ))
    );

    assert_eq!(root.id, analyzer.query_bundle(id(4)).unwrap().plan_tree.id);
    assert_eq!(root.worker, None);
    assert!(bundle.entities.plans[&root.id].edges.is_empty());
    assert!(!analyzer.model.plans.contains_key(&root.id));

    let edges = &bundle.entities.plans[&id(41)].edges;
    assert_eq!(edges.len(), 1);
    assert_eq!((edges[0].source, edges[0].target), (id(46), id(47)));

    assert_eq!(root.children.len(), 2);
    for (child, (plan, worker)) in root.children.iter().zip([(5, 2), (41, 40)]) {
        assert_eq!(child.id, id(plan));
        assert_eq!(child.worker, Some(id(worker)));
        assert_eq!(bundle.entities.plans[&child.id].parent, Some(root.id));
    }
}

#[test]
fn same_numeric_batch_id_on_two_workers_resolves_per_worker() {
    let model = SiriusUiAnalyzer::try_new(id(1), two_worker_fixture().into_iter())
        .unwrap()
        .model;
    let resolve = |pipeline, number| {
        model
            .data_batch_by_number(pipeline, number)
            .map(|batch| batch.id())
    };
    assert_eq!(resolve(id(6), 77), Some(id(13)));
    assert_eq!(resolve(id(42), 77), Some(id(43)));
}

fn retry_fixture() -> Vec<Event<E>> {
    use s::{QueryAttemptEvent as A, QueryEvent as Q, WorkerQueryEvent as W};
    let mut events = two_worker_fixture();
    events.retain(|e| {
        matches!(
            e.data,
            E::Engine(_)
                | E::Worker(_)
                | E::QueryGroup(_)
                | E::Plan(_)
                | E::Query(Q::Received { .. })
        )
    });
    let query = |t, data| ev(4, t, E::Query(data));
    events.extend([
        query(0, Q::Bound { seq: 1 }),
        query(0, Q::Queued { seq: 2 }),
        query(0, Q::Bound { seq: 3 }),
        query(0, Q::Queued { seq: 4 }),
        query(0, Q::Running { seq: 5 }),
        query(4, Q::Queued { seq: 6 }),
        query(5, Q::Running { seq: 7 }),
        query(
            15,
            Q::Finished {
                seq: 8,
                success: true,
            },
        ),
    ]);

    // The first worker fails during planning. Its replacement executes the retry.
    let attempt = |n, t, data| ev(n, t, E::QueryAttempt(data));
    let created = |execution_number, attempt_number| A::Created {
        seq: 0,
        query_id: EntityRef::new(id(4), ()),
        execution_number: Some(execution_number),
        attempt_number,
    };
    events.extend([
        attempt(18, 0, created(7, 1)),
        attempt(18, 0, A::DescribingPlan { seq: 1 }),
        attempt(
            18,
            3,
            A::Finished {
                seq: 2,
                success: false,
            },
        ),
        attempt(48, 5, created(9, 2)),
        attempt(48, 5, A::SharingPlan { seq: 1 }),
        attempt(48, 5, A::Executing { seq: 2 }),
        attempt(48, 14, A::Streaming { seq: 3 }),
        attempt(
            48,
            14,
            A::Finished {
                seq: 4,
                success: true,
            },
        ),
    ]);
    events.extend(worker_query(19, 18, 2).into_iter().take(2));
    events.push(ev(
        19,
        2,
        E::WorkerQuery(W::Finished {
            seq: 2,
            success: false,
        }),
    ));
    events.extend(worker_query(44, 48, 40));
    for event in &mut events {
        if event.id == id(44) || event.id == id(41) {
            event.timestamp += 5 * SECOND;
        }
    }
    events
}

#[test]
fn retry_preserves_both_attempts() {
    use quent_analyzer::ref_tree::RefTreeCollection;
    use quent_query_engine_analyzer::QueryEntity;
    let analyzer = SiriusUiAnalyzer::try_new(id(1), retry_fixture().into_iter()).unwrap();
    let model = &analyzer.model;
    let view = model.query_view(id(4)).unwrap();
    for (attempt, worker_query, number, execution, success) in
        [(18, 19, 1, 7, false), (48, 44, 2, 9, true)]
    {
        let entity = &model.query_attempts[&id(attempt)];
        assert_eq!(entity.attempt_number(), Some(number));
        assert_eq!(entity.execution_number(), Some(execution));
        assert_eq!(entity.success(), Some(success));
        assert_eq!(
            view.ref_tree_entity(id(attempt)).unwrap().parent_id(),
            Some(id(4))
        );
        assert_eq!(
            view.ref_tree_entity(id(worker_query)).unwrap().parent_id(),
            Some(id(attempt))
        );
    }
    let query = model.queries[&id(4)].to_ui().unwrap();
    assert_eq!(query.planning_s, Some(1.0));
    assert_eq!(query.executing_s, Some(7.0));
    assert_eq!(
        query.custom_attributes,
        [
            DynamicAttribute::string("query_group", "group"),
            DynamicAttribute::string("success", "true"),
            DynamicAttribute::u64("attempt_count", 2),
            DynamicAttribute::string("attempts", "1 (K=7) unsuccessful, 2 (K=9) successful"),
            DynamicAttribute::string(
                "worker_queries",
                "1 [worker-42 unsuccessful], 2 [worker-43 successful]"
            ),
        ]
    );
    assert!((query.completed_s.unwrap() - 15.0).abs() < 1.0 / SECOND as f64);
    assert_eq!(
        analyzer
            .query_bundle(id(4))
            .unwrap()
            .plan_tree
            .children
            .len(),
        2
    );
}

#[test]
fn incomplete_attempt_spares_retry() {
    use quent_query_engine_analyzer::QueryEntity;
    let events = retry_fixture().into_iter().filter(|event| {
        event.id != id(18)
            || !matches!(
                event.data,
                E::QueryAttempt(s::QueryAttemptEvent::Finished { .. })
            )
    });
    let analyzer = SiriusUiAnalyzer::try_new(id(1), events).unwrap();
    let model = &analyzer.model;
    assert!(!model.query_attempts.contains_key(&id(18)));
    assert!(!model.worker_queries.contains_key(&id(19)));
    assert!(!model.plans.contains_key(&id(5)));
    assert_eq!(model.queries[&id(4)].to_ui().unwrap().planning_s, Some(6.0));
    let bundle = analyzer.query_bundle(id(4)).unwrap();
    assert_eq!(bundle.plan_tree.id, id(41));
    let attributes = &bundle.entities.query.custom_attributes;
    assert!(attributes.contains(&DynamicAttribute::u64("attempt_count", 1)));
    assert!(attributes.contains(&DynamicAttribute::string("attempts", "2 (K=9) successful")));
    assert!(attributes.contains(&DynamicAttribute::string(
        "worker_queries",
        "2 [worker-43 successful]"
    )));
}

#[test]
fn invalid_query_is_skipped_with_its_plan_subtree() {
    let mut events = fixture();
    events.extend(query_attempt(34, 30));
    events.extend(worker_query(33, 34, 2));
    events.extend([
        // Query 30 never reaches a final state, so its FSM is incomplete.
        ev(
            30,
            0,
            E::Query(s::QueryEvent::Received {
                seq: 0,
                instance_name: "aborted".into(),
                query_group_id: EntityRef::new(id(3), ()),
            }),
        ),
        ev(
            31,
            1,
            E::Plan(s::PlanEvent::Declaration {
                worker_query_id: EntityRef::new(id(33), ()),
                label: "aborted-plan".into(),
                edges: vec![],
            }),
        ),
        ev(
            32,
            0,
            E::Operator(s::OperatorEvent::Declaration {
                plan_id: EntityRef::new(id(31), ()),
                label: "aborted-scan".into(),
                type_name: "scan".into(),
                custom_attributes: Default::default(),
            }),
        ),
    ]);
    let model = SiriusUiAnalyzer::try_new(id(1), events.into_iter())
        .unwrap()
        .model;
    assert!(model.queries.contains_key(&id(4)));
    assert!(!model.queries.contains_key(&id(30)));
    assert!(!model.query_attempts.contains_key(&id(34)));
    assert!(!model.worker_queries.contains_key(&id(33)));
    assert!(!model.plans.contains_key(&id(31)));
    assert!(!model.operators.contains_key(&id(32)));
}

#[test]
fn invalid_data_batch_is_skipped() {
    let mut events = fixture();
    // Batch 16 is constructed but never reaches a final state.
    events.push(ev(
        16,
        2,
        E::DataBatch(s::DataBatchEvent::Constructed {
            seq: 0,
            data_batch_id: 99,
            producer_pipeline_id: EntityRef::new(id(6), ()),
        }),
    ));
    let model = SiriusUiAnalyzer::try_new(id(1), events.into_iter())
        .unwrap()
        .model;
    assert!(model.data_batches.contains_key(&id(13)));
    assert!(!model.data_batches.contains_key(&id(16)));
}

#[test]
fn duplicate_resource_group_declaration_is_rejected() {
    let mut events = fixture();
    events.push(ev(
        7,
        1,
        E::GpuDevice(s::GpuDeviceEvent::Declaration {
            label: "gpu-0-again".into(),
            worker_id: EntityRef::new(id(2), ()),
            ordinal: 0,
        }),
    ));
    assert!(SiriusUiAnalyzer::try_new(id(1), events.into_iter()).is_err());
}

#[test]
fn memory_space_dimensions_order_by_tier_then_device() {
    let mut labels = vec![
        crate::UNKNOWN_DIMENSION,
        "memory_space(tier=DISK, device_id=0, limit=1)",
        crate::IN_TRANSIT_DIMENSION,
        "memory_space(tier=HOST, device_id=0, limit=1)",
        "memory_space(tier=GPU, device_id=10, limit=1)",
        "memory_space(tier=GPU, device_id=2, limit=1)",
    ];
    labels.sort_unstable_by_key(|&label| crate::memory_space_rank(label));
    assert_eq!(
        labels,
        [
            "memory_space(tier=GPU, device_id=2, limit=1)",
            "memory_space(tier=GPU, device_id=10, limit=1)",
            "memory_space(tier=HOST, device_id=0, limit=1)",
            "memory_space(tier=DISK, device_id=0, limit=1)",
            crate::IN_TRANSIT_DIMENSION,
            crate::UNKNOWN_DIMENSION,
        ]
    );
}

#[test]
fn consumer_view_resolves_foreign_producer_batch() {
    let mut events = fixture();
    for event in &mut events {
        if let E::Task(s::TaskEvent::Computing {
            input_batch_ids, ..
        }) = &mut event.data
        {
            input_batch_ids.push(78);
        }
    }
    events.extend(query_attempt(25, 20));
    events.extend(worker_query(24, 25, 2));
    events.extend([
        ev(
            20,
            0,
            E::Query(s::QueryEvent::Received {
                seq: 0,
                instance_name: "other".into(),
                query_group_id: EntityRef::new(id(3), ()),
            }),
        ),
        ev(20, 0, E::Query(s::QueryEvent::Running { seq: 1 })),
        ev(
            20,
            10,
            E::Query(s::QueryEvent::Finished {
                seq: 2,
                success: true,
            }),
        ),
        ev(
            21,
            1,
            E::Plan(s::PlanEvent::Declaration {
                worker_query_id: EntityRef::new(id(24), ()),
                label: "other plan".into(),
                edges: vec![],
            }),
        ),
        ev(
            22,
            0,
            E::Operator(s::OperatorEvent::Declaration {
                plan_id: EntityRef::new(id(21), ()),
                label: "producer".into(),
                type_name: "scan".into(),
                custom_attributes: Default::default(),
            }),
        ),
        ev(
            23,
            2,
            E::DataBatch(s::DataBatchEvent::Constructed {
                seq: 0,
                data_batch_id: 78,
                producer_pipeline_id: EntityRef::new(id(22), ()),
            }),
        ),
        ev(
            23,
            3,
            E::DataBatch(s::DataBatchEvent::Stationary {
                seq: 1,
                memory: EntityRef::new(id(8), s::MemorySpaceUsage { bytes: 50 }),
            }),
        ),
        ev(
            23,
            8,
            E::DataBatch(s::DataBatchEvent::Destructed { seq: 2 }),
        ),
    ]);
    let analyzer = SiriusUiAnalyzer::try_new(id(1), events.into_iter()).unwrap();
    use quent_analyzer::ref_tree::RefTreeCollection;
    let view = analyzer.model.query_view(id(4)).unwrap();
    assert!(view.ref_tree_entity(id(25)).is_err());
    assert!(view.data_batches().any(|batch| batch.id() == id(23)));
    assert_eq!(
        analyzer
            .query_bundle(id(4))
            .unwrap()
            .entities
            .operators
            .len(),
        1
    );

    let response = analyzer
        .data_flow_timeline(CategoricalTimelineRequest {
            measures: vec!["count".into()],
            config: TimelineConfig {
                num_bins: 10,
                start: 0.0,
                end: 10.0,
            },
            app_params: QueryFilter { query_id: id(4) },
        })
        .unwrap();
    assert!(!response.operators.contains_key(&id(22)));
    assert_eq!(
        response.operators[&id(6)].values["count"]["computing"][GPU_SPACE_LABEL][6],
        2.0
    );
}

// TODO: Import one gateway and two worker contexts from separate NDJSON streams.
// Verify one Query, two WorkerQueries and a virtual root with both worker plans.
#[cfg(feature = "filesystem")]
#[test]
fn generated_ndjson_imports_into_analyzer() {
    use quent_io::{
        ExporterOptions,
        filesystem::{self, Format},
    };
    use quent_query_engine_analyzer::ui::{QuentViewer, ViewerEventStream};
    use quent_store::{
        context::ContextSet,
        event::{CombinedEventLoader, filesystem::Loader},
    };
    use sirius_telemetry_instrumentation as instrumentation;

    let output = tempfile::tempdir().unwrap();
    let (context_id, engine_id, query_id) = {
        let context = instrumentation::Context::<instrumentation::Sirius>::try_new(
            ExporterOptions::FileSystem(filesystem::exporter::Options::new(
                Format::Ndjson,
                output.path().to_path_buf(),
            )),
        )
        .unwrap();
        let context_id = context.id();
        let mut engine = context.observer::<instrumentation::Engine>().handle();
        engine.init(Some("Sirius".into())).unwrap();
        let engine_id = engine.id();
        let mut group = context.observer::<instrumentation::QueryGroup>().handle();
        group
            .declaration("group".into(), engine.as_entity_ref())
            .unwrap();
        let query = context
            .observer::<instrumentation::Query>()
            .handle()
            .received("select".into(), group.as_entity_ref())
            .running();
        let query_id = query.id();
        let mut worker = context.observer::<instrumentation::Worker>().handle();
        worker
            .init(engine.as_entity_ref(), "42".into(), "worker".into())
            .unwrap();
        let attempt = context
            .observer::<instrumentation::QueryAttempt>()
            .handle()
            .created(query.as_entity_ref(), None, 1)
            .executing();
        let worker_query = context
            .observer::<instrumentation::WorkerQuery>()
            .handle()
            .init(attempt.as_entity_ref(), worker.as_entity_ref())
            .planning();
        let mut plan = context.observer::<instrumentation::Plan>().handle();
        plan.declaration(worker_query.as_entity_ref(), "plan".into(), vec![])
            .unwrap();
        worker_query.executing().finished(true);
        attempt.finished(true);
        query.finished(true);

        (context_id, engine_id, query_id)
    };

    let stored = Loader::<s::Sirius>::new(output.path(), ContextSet::one(context_id))
        .combined_events()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    // Engine, group, worker, plan, three Query, three QueryAttempt and four WorkerQuery events.
    const EVENT_COUNT: usize = 14;
    assert_eq!(stored.len(), EVENT_COUNT);

    let context_dir = output.path().join(context_id.to_string());
    let inventory = crate::Viewer::context_inventory(&context_dir).unwrap();
    assert!(inventory.analysis_target_ids.contains(&engine_id));
    let imported: ViewerEventStream<SiriusUiAnalyzer> =
        crate::Viewer::import_events(&context_dir).unwrap();
    let analyzer = SiriusUiAnalyzer::try_new(engine_id, imported).unwrap();
    assert_eq!(analyzer.query_bundle(query_id).unwrap().query_id, query_id);

    let worker_context_id = {
        let context = instrumentation::Context::<instrumentation::Sirius>::try_new(
            ExporterOptions::FileSystem(filesystem::exporter::Options::new(
                Format::Ndjson,
                output.path().to_path_buf(),
            )),
        )
        .unwrap();
        let mut worker = context.observer::<instrumentation::Worker>().handle();
        worker
            .init(
                instrumentation::EntityRef::new(engine_id, ()),
                "43".into(),
                "remote".into(),
            )
            .unwrap();
        context.id()
    };
    let worker_dir = output.path().join(worker_context_id.to_string());
    let inventory = crate::Viewer::context_inventory(&worker_dir).unwrap();
    assert!(inventory.analysis_target_ids.contains(&engine_id));
    // Keep imports within the selected context when the root contains others.
    assert_eq!(
        crate::Viewer::import_events(&worker_dir).unwrap().count(),
        1
    );
    assert_eq!(
        crate::Viewer::import_events(&context_dir).unwrap().count(),
        EVENT_COUNT
    );

    let engine_events = crate::Viewer::import_events(&context_dir).unwrap();
    let worker_events = crate::Viewer::import_events(&worker_dir).unwrap();
    let combined =
        SiriusUiAnalyzer::try_new(engine_id, engine_events.chain(worker_events)).unwrap();
    assert_eq!(combined.model.workers.len(), 2);
}

#[test]
fn fsm_diagrams_use_final_states() {
    use quent_ui::fsm::{FsmTransitionDecl, FsmTypeDeclaration};

    use crate::boilerplate::{DataBatch, Task};

    // UI diagrams must end at the same states as recorded events.
    for (declaration, terminal) in [
        (Task::fsm_type_declaration(), "finalizing"),
        (DataBatch::fsm_type_declaration(), "destructed"),
    ] {
        assert!(declaration.states.iter().all(|state| state.name != "exit"));
        assert!(declaration.transitions.iter().any(
            |transition| matches!(transition, FsmTransitionDecl::Exit(state) if state == terminal)
        ));
        assert!(declaration.transitions.iter().all(
            |transition| !matches!(transition, FsmTransitionDecl::Transition(source, _) if source == terminal)
        ));
    }
}

#[test]
fn attempt_without_workers() {
    let events = fixture().into_iter().filter(|e| {
        matches!(
            e.data,
            E::Engine(_) | E::QueryGroup(_) | E::Query(_) | E::QueryAttempt(_)
        )
    });
    let analyzer = SiriusUiAnalyzer::try_new(id(1), events).unwrap();
    let attributes = analyzer
        .query_bundle(id(4))
        .unwrap()
        .entities
        .query
        .custom_attributes;
    assert!(attributes.contains(&DynamicAttribute::u64("attempt_count", 1)));
    assert!(attributes.contains(&DynamicAttribute::string("attempts", "1 successful")));
    assert!(
        !attributes
            .iter()
            .any(|attribute| attribute.key == "worker_queries")
    );
}

#[test]
fn standalone_query_attributes() {
    use quent_query_engine_analyzer::QueryEntity;

    let analyzer = SiriusUiAnalyzer::try_new(id(1), fixture().into_iter()).unwrap();
    let query = analyzer.model.queries[&id(4)].to_ui().unwrap();
    assert_eq!(
        query.custom_attributes,
        [
            DynamicAttribute::string("query_group", "group"),
            DynamicAttribute::string("success", "true"),
            DynamicAttribute::u64("attempt_count", 1),
            DynamicAttribute::string("attempts", "1 successful"),
            DynamicAttribute::string("worker_queries", "1 [worker-42 successful]"),
        ]
    );
    assert_eq!(
        analyzer.query_initial_group_by_attribute().as_deref(),
        Some(crate::boilerplate::QUERY_GROUP_ATTRIBUTE)
    );
}
