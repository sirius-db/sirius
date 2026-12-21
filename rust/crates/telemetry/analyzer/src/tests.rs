//! Generated-schema ingestion and UI response tests.

use crate::schema::{self as s, SiriusEvent as E};
use quent_analyzer::EntityHandle;
use quent_events::{EntityRef, Event};
use quent_query_engine_analyzer::ui::{UiAnalyzer, UiTimelineAnalyzer};
use quent_query_engine_ui::{OperatorFilter, QueryFilter};
use quent_ui::timeline::{
    categorical::CategoricalTimelineRequest,
    request::{
        EntityFilter, ResourceTimelineRequest, SingleTimelineRequest, TimelineConfig,
        TimelineRequest,
    },
    response::ResourceTimeline,
};
use uuid::Uuid;

use crate::SiriusUiAnalyzer;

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
            E::Query(s::QueryEvent::Init {
                seq: 0,
                instance_name: "select".into(),
                query_group_id: EntityRef::new(id(3), ()),
            }),
        ),
        ev(4, 1, E::Query(s::QueryEvent::Planning { seq: 1 })),
        ev(4, 2, E::Query(s::QueryEvent::Executing { seq: 2 })),
        ev(4, 10, E::Query(s::QueryEvent::Finished { seq: 3 })),
        ev(
            5,
            0,
            E::Plan(s::PlanEvent::Declaration {
                query_id: EntityRef::new(id(4), ()),
                label: "plan".into(),
                edges: vec![],
                worker_id: Some(EntityRef::new(id(2), ())),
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
    events.sort_by_key(|e| e.timestamp);
    events
}

#[test]
fn generated_events_feed_query_bundle() {
    let analyzer = SiriusUiAnalyzer::try_new(id(1), fixture().into_iter()).unwrap();
    let entities = analyzer.query_bundle(id(4)).unwrap().entities;
    assert_eq!(entities.operators.len(), 1);
    assert_eq!(entities.resources[&id(8)].parent_group_id, id(7));
    assert_eq!(entities.resources[&id(9)].parent_group_id, id(7));
    assert_eq!(
        entities.resource_groups[&id(11)].parent_group_id,
        Some(id(7))
    );
    assert_eq!(entities.resources[&id(12)].parent_group_id, id(11));
    assert_eq!(entities.recorded_fsm_paths, ["Task", "DataBatch"]);
    assert_eq!(
        analyzer
            .model
            .data_batch_on_worker(id(2).into(), 77)
            .unwrap()
            .id()
            .uuid(),
        id(13)
    );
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

fn transit_fixture(channel_source: u128, channel_destination: u128) -> Vec<Event<E>> {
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
                source_tier: EntityRef::new(id(channel_source), ()),
                destination_tier: EntityRef::new(id(channel_destination), ()),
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
    events
}

#[test]
fn transit_rejects_a_channel_in_the_opposite_direction() {
    let events = transit_fixture(16, 8);
    let error = SiriusUiAnalyzer::try_new(id(1), events.into_iter())
        .err()
        .expect("reversed channel was accepted")
        .to_string();
    assert!(error.contains(&format!("DataBatch {}", id(13))), "{error}");
    assert!(error.contains(&format!("Channel {}", id(17))), "{error}");
}

#[test]
fn transit_does_not_double_count_batch_bytes() {
    let events = transit_fixture(8, 16);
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

fn memory_timeline(
    entity_type: Option<&str>,
    config: TimelineConfig,
) -> TimelineRequest<OperatorFilter> {
    TimelineRequest::Resource(ResourceTimelineRequest {
        resource_id: id(8),
        long_entities_threshold_s: None,
        entity_filter: EntityFilter {
            entity_type_name: entity_type.map(str::to_owned),
        },
        application: OperatorFilter {
            operator_ids: vec![id(6)],
        },
        config,
    })
}

#[test]
fn resource_timelines_and_entity_listing_use_generated_fsms() {
    use quent_ui::entities::request::{
        EntityListEntry, EntityListFilter, EntityListRequest, EntitySortKey, Sort, SortDir,
        TimeWindow,
    };

    let analyzer = SiriusUiAnalyzer::try_new(id(1), fixture().into_iter()).unwrap();
    let config = TimelineConfig {
        num_bins: 10,
        start: 0.0,
        end: 10.0,
    };
    for (entity_type, state) in [("Task", "computing"), ("DataBatch", "stationary")] {
        let response = analyzer
            .single_resource_timeline(SingleTimelineRequest {
                entry: memory_timeline(Some(entity_type), config),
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
                    entity_type_name: Some("DataBatch".into()),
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
    assert!(
        analyzer
            .model
            .store
            .entity::<s::DataBatch>(id(13))
            .unwrap()
            .is_some()
    );
    assert!(
        analyzer
            .model
            .store
            .entity::<s::DataBatch>(id(15))
            .unwrap()
            .is_some()
    );
    assert!(
        analyzer
            .model
            .data_batch_on_worker(id(2).into(), 77)
            .is_none()
    );
}

fn other_query() -> [Event<E>; 4] {
    [
        ev(
            20,
            0,
            E::Query(s::QueryEvent::Init {
                seq: 0,
                instance_name: "other".into(),
                query_group_id: EntityRef::new(id(3), ()),
            }),
        ),
        ev(20, 1, E::Query(s::QueryEvent::Planning { seq: 1 })),
        ev(20, 2, E::Query(s::QueryEvent::Executing { seq: 2 })),
        ev(20, 10, E::Query(s::QueryEvent::Finished { seq: 3 })),
    ]
}

fn two_worker_fixture() -> Vec<Event<E>> {
    let mut events = fixture();
    events.extend(other_query());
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
            0,
            E::Plan(s::PlanEvent::Declaration {
                query_id: EntityRef::new(id(20), ()),
                label: "remote-plan".into(),
                edges: vec![],
                worker_id: Some(EntityRef::new(id(40), ())),
            }),
        ),
        ev(
            42,
            0,
            E::Operator(s::OperatorEvent::Declaration {
                plan_id: EntityRef::new(id(41), ()),
                label: "remote-scan".into(),
                type_name: "scan".into(),
                custom_attributes: Default::default(),
            }),
        ),
        ev(
            44,
            0,
            E::MemorySpace(s::MemorySpaceEvent::Declaration {
                label: HOST_SPACE_LABEL.into(),
                bounds: s::MemorySpaceBounds { bytes: 1000 },
                worker_id: EntityRef::new(id(40), ()),
                gpu_id: None,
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
                memory: EntityRef::new(id(44), s::MemorySpaceUsage { bytes: 1 }),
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
fn same_numeric_batch_id_on_two_workers_resolves_per_worker() {
    let analyzer = SiriusUiAnalyzer::try_new(id(1), two_worker_fixture().into_iter()).unwrap();
    for (query, memory) in [(4, 8), (20, 44)] {
        let bundle = analyzer.query_bundle(id(query)).unwrap();
        assert!(bundle.entities.resources.contains_key(&id(memory)));
    }
    let model = &analyzer.model;
    let resolve = |pipeline: Uuid, number| {
        model
            .data_batch_on_worker(model.pipeline_worker_id(pipeline.into()).unwrap(), number)
            .map(|batch| batch.id().uuid())
    };
    assert_eq!(resolve(id(6), 77), Some(id(13)));
    assert_eq!(resolve(id(42), 77), Some(id(43)));
}

#[test]
fn incomplete_query_is_rejected() {
    let mut events = fixture();
    events.extend([
        // Query 30 never reaches a final state, so its FSM is incomplete.
        ev(
            30,
            0,
            E::Query(s::QueryEvent::Init {
                seq: 0,
                instance_name: "aborted".into(),
                query_group_id: EntityRef::new(id(3), ()),
            }),
        ),
        ev(
            31,
            0,
            E::Plan(s::PlanEvent::Declaration {
                query_id: EntityRef::new(id(30), ()),
                label: "aborted-plan".into(),
                edges: vec![],
                worker_id: Some(EntityRef::new(id(2), ())),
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
    let error = SiriusUiAnalyzer::try_new(id(1), events.into_iter())
        .err()
        .unwrap();
    assert!(error.to_string().contains(&id(30).to_string()), "{error}");
}

#[test]
fn incomplete_data_batch_is_rejected() {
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
    let error = SiriusUiAnalyzer::try_new(id(1), events.into_iter())
        .err()
        .unwrap();
    assert!(error.to_string().contains(&id(16).to_string()), "{error}");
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
        "UNKNOWN",
        "memory_space(tier=DISK, device_id=0, limit=1)",
        "IN_TRANSIT",
        "memory_space(tier=HOST, device_id=0, limit=1)",
        "memory_space(tier=GPU, device_id=10, limit=1)",
        "memory_space(tier=GPU, device_id=2, limit=1)",
    ];
    labels.sort_unstable_by_key(|&label| crate::data_flow::memory_space_rank(label));
    assert_eq!(
        labels,
        [
            "memory_space(tier=GPU, device_id=2, limit=1)",
            "memory_space(tier=GPU, device_id=10, limit=1)",
            "memory_space(tier=HOST, device_id=0, limit=1)",
            "memory_space(tier=DISK, device_id=0, limit=1)",
            "IN_TRANSIT",
            "UNKNOWN",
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
    events.extend(other_query());
    events.extend([
        ev(
            21,
            0,
            E::Plan(s::PlanEvent::Declaration {
                query_id: EntityRef::new(id(20), ()),
                label: "other plan".into(),
                edges: vec![],
                worker_id: Some(EntityRef::new(id(2), ())),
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
    let view = analyzer.model.query_view(id(4).into()).unwrap();
    assert!(view.data_batches().any(|batch| batch.id().uuid() == id(23)));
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

#[cfg(feature = "filesystem")]
#[test]
fn generated_ndjson_imports_into_analyzer() {
    use quent_analyzer::{
        context::ContextSet,
        event::{CombinedEventLoader, filesystem::Loader},
    };
    use quent_io::{
        ExporterOptions,
        filesystem::{self, Format},
    };
    use quent_query_engine_analyzer::ui::{QuentViewer, ViewerEventStream};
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
        group.declaration("group", engine.as_entity_ref()).unwrap();
        let query = context
            .observer::<instrumentation::Query>()
            .handle()
            .init("select", group.as_entity_ref())
            .planning()
            .executing()
            .finished();
        let query_id = query.id();
        let mut worker = context.observer::<instrumentation::Worker>().handle();
        worker.init(engine.as_entity_ref(), "42", "worker").unwrap();
        let mut plan = context.observer::<instrumentation::Plan>().handle();
        plan.declaration(
            query.as_entity_ref(),
            "plan",
            vec![],
            Some(worker.as_entity_ref()),
        )
        .unwrap();

        (context_id, engine_id, query_id)
    };

    let stored = Loader::<s::Sirius>::try_new(output.path(), ContextSet::one(context_id))
        .unwrap()
        .combined_events()
        .unwrap()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(stored.len(), 8);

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
                "43",
                "remote",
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
        8
    );

    let engine_events = crate::Viewer::import_events(&context_dir).unwrap();
    let worker_events = crate::Viewer::import_events(&worker_dir).unwrap();
    let combined =
        SiriusUiAnalyzer::try_new(engine_id, engine_events.chain(worker_events)).unwrap();
    assert_eq!(
        combined
            .model
            .store
            .entity_ids::<s::Worker>()
            .unwrap()
            .count(),
        2
    );
}

#[test]
fn query_groups_use_ui_attributes() {
    let analyzer = SiriusUiAnalyzer::try_new(id(1), fixture().into_iter()).unwrap();
    let query = analyzer.queries().unwrap().pop().unwrap();
    assert_eq!(query.custom_attributes.len(), 1);
    let attribute = &query.custom_attributes[0];
    assert_eq!(attribute.key, crate::ui::QUERY_GROUP_ATTRIBUTE);
    assert!(matches!(
        &attribute.value,
        Some(quent_dynamic_attributes::DynamicValue::String(label)) if label == "group"
    ));
    assert_eq!(
        analyzer.query_initial_group_by_attribute().as_deref(),
        Some(crate::ui::QUERY_GROUP_ATTRIBUTE)
    );
}

#[test]
fn incomplete_task_is_rejected() {
    let events = fixture()
        .into_iter()
        .filter(|event| !matches!(event.data, E::Task(s::TaskEvent::Finalizing { .. })));
    let error = SiriusUiAnalyzer::try_new(id(1), events).err().unwrap();
    assert!(
        error.to_string().contains(&format!("Task {}", id(14))),
        "{error}"
    );
}

#[test]
fn unknown_entity_type_only_fails_the_requested_timeline() {
    use quent_query_engine_analyzer::AnalyzerError;
    use quent_ui::timeline::{request::BulkTimelineRequest, response::BulkTimelinesResponseEntry};

    let analyzer = SiriusUiAnalyzer::try_new(id(1), fixture().into_iter()).unwrap();
    let config = TimelineConfig {
        start: 3.0,
        end: 5.0,
        num_bins: 2,
    };
    let single = analyzer.single_resource_timeline(SingleTimelineRequest {
        app_params: QueryFilter { query_id: id(4) },
        entry: memory_timeline(Some("UnknownEntity"), config),
    });
    assert!(
        matches!(single, Err(AnalyzerError::UnknownEntityType(name)) if name == "UnknownEntity")
    );

    let response = analyzer
        .bulk_resource_timeline(BulkTimelineRequest {
            app_params: QueryFilter { query_id: id(4) },
            entries: [
                ("bad".into(), memory_timeline(Some("UnknownEntity"), config)),
                ("batch".into(), memory_timeline(Some("DataBatch"), config)),
            ]
            .into(),
        })
        .unwrap();
    assert!(matches!(
        &response.entries["bad"],
        BulkTimelinesResponseEntry::Error { message } if message.contains("UnknownEntity")
    ));
    let BulkTimelinesResponseEntry::Ok {
        data: ResourceTimeline::BinnedByState(timeline),
        ..
    } = &response.entries["batch"]
    else {
        panic!("expected state timeline")
    };
    assert_eq!(
        timeline.capacities_states_values["bytes"]["stationary"],
        [400.0; 2]
    );
}

#[test]
fn memory_timelines_only_include_claims_overlapping_each_window() {
    use quent_ui::timeline::{request::BulkTimelineRequest, response::BulkTimelinesResponseEntry};

    let analyzer = SiriusUiAnalyzer::try_new(id(1), fixture().into_iter()).unwrap();
    let window = |start, end| TimelineConfig {
        start,
        end,
        num_bins: 1,
    };
    // Both entities exist at 2 s. Batch residency starts at 3 s and task reservations at 5 s.
    let single = analyzer
        .single_resource_timeline(SingleTimelineRequest {
            app_params: QueryFilter { query_id: id(4) },
            entry: memory_timeline(None, window(2.0, 3.0)),
        })
        .unwrap();
    assert!(
        matches!(single.data, ResourceTimeline::Binned(data) if data.capacities_values.is_empty())
    );

    let task = |start, end| memory_timeline(Some("Task"), window(start, end));
    let bulk = analyzer
        .bulk_resource_timeline(BulkTimelineRequest {
            app_params: QueryFilter { query_id: id(4) },
            entries: [
                ("idle".into(), task(3.0, 5.0)),
                ("active".into(), task(6.0, 7.0)),
            ]
            .into(),
        })
        .unwrap();
    assert!(matches!(
        &bulk.entries["idle"],
        BulkTimelinesResponseEntry::Ok { data: ResourceTimeline::BinnedByState(data), .. }
            if data.capacities_states_values.is_empty()
    ));
    let BulkTimelinesResponseEntry::Ok {
        data: ResourceTimeline::BinnedByState(data),
        ..
    } = &bulk.entries["active"]
    else {
        panic!("expected state timeline")
    };
    let states = &data.capacities_states_values["bytes"];
    assert_eq!(states.len(), 1);
    assert_eq!(states["computing"], [100.0]);
}

#[test]
fn chunked_gpu_memory_includes_residency_and_reservations() {
    use quent_ui::timeline::{
        request::{BulkChunkedTimelineRequest, ResourceGroupTimelineRequest},
        response::BulkTimelinesResponseEntry,
    };
    let analyzer = SiriusUiAnalyzer::try_new(id(1), fixture().into_iter()).unwrap();
    let first = TimelineConfig {
        start: 3.0,
        end: 5.0,
        num_bins: 2,
    };
    let second = TimelineConfig {
        start: 5.0,
        end: 8.0,
        num_bins: 3,
    };
    let entry = |kind: Option<&str>| {
        TimelineRequest::ResourceGroup(ResourceGroupTimelineRequest {
            resource_group_id: id(7),
            resource_type_name: "MemorySpace".into(),
            long_entities_threshold_s: None,
            entity_filter: EntityFilter {
                entity_type_name: kind.map(str::to_owned),
            },
            app_params: OperatorFilter {
                operator_ids: vec![id(6)],
            },
            config: first,
        })
    };
    let response = analyzer
        .bulk_chunked_resource_timeline(BulkChunkedTimelineRequest {
            app_params: QueryFilter { query_id: id(4) },
            entries: [
                ("total".into(), entry(None)),
                ("batch".into(), entry(Some("DataBatch"))),
                ("task".into(), entry(Some("Task"))),
                ("bad".into(), entry(Some("UnknownEntity"))),
            ]
            .into(),
            configs: vec![first, second],
        })
        .unwrap();
    assert!(matches!(
        &response.entries["task"][0],
        BulkTimelinesResponseEntry::Ok { data: ResourceTimeline::BinnedByState(data), .. }
            if data.capacities_states_values.is_empty()
    ));
    assert!(matches!(
        &response.entries["task"][1],
        BulkTimelinesResponseEntry::Ok { data: ResourceTimeline::BinnedByState(data), .. }
            if data.capacities_states_values["bytes"]["computing"] == [0.0, 100.0, 100.0]
    ));
    assert_eq!(response.entries["bad"].len(), 2);
    for slot in &response.entries["bad"] {
        assert!(matches!(
            slot,
            BulkTimelinesResponseEntry::Error { message } if message.contains("UnknownEntity")
        ));
    }
    let totals = response.entries["total"]
        .iter()
        .map(|entry| {
            let BulkTimelinesResponseEntry::Ok {
                data: ResourceTimeline::Binned(timeline),
                ..
            } = entry
            else {
                panic!("{entry:?}")
            };
            timeline.capacities_values["bytes"].as_slice()
        })
        .collect::<Vec<_>>();
    assert_eq!(totals, [&[400.0; 2][..], &[500.0; 3][..]]);
    let BulkTimelinesResponseEntry::Ok {
        data: ResourceTimeline::BinnedByState(timeline),
        ..
    } = &response.entries["batch"][1]
    else {
        panic!("expected state timeline")
    };
    let states = &timeline.capacities_states_values["bytes"];
    assert_eq!(states.len(), 1);
    assert_eq!(states["stationary"], vec![400.0; 3]);
}

#[test]
fn query_timings_include_early_finishes_and_only_started_phases() {
    let mut events = fixture();
    let [init, planning, ..] = other_query();
    events.extend([
        init,
        planning,
        ev(20, 2, E::Query(s::QueryEvent::Finished { seq: 2 })),
        ev(
            21,
            3,
            E::Query(s::QueryEvent::Init {
                seq: 0,
                instance_name: "before planning".into(),
                query_group_id: EntityRef::new(id(3), ()),
            }),
        ),
        ev(21, 4, E::Query(s::QueryEvent::Finished { seq: 1 })),
    ]);
    let analyzer = SiriusUiAnalyzer::try_new(id(1), events.into_iter()).unwrap();
    let queries = analyzer.queries().unwrap();
    let timings = |n| {
        let query = queries.iter().find(|q| q.id == id(n)).unwrap();
        (query.planning_s, query.executing_s, query.completed_s)
    };
    assert_eq!(timings(21), (None, None, Some(1.0)));
    assert_eq!(timings(20), (Some(1.0), None, Some(2.0)));
    assert_eq!(timings(4), (Some(1.0), Some(2.0), Some(10.0)));
}

#[test]
fn multiple_root_plans_are_rejected_at_import() {
    let mut events = two_worker_fixture();
    for event in &mut events {
        if let E::Plan(s::PlanEvent::Declaration { query_id, .. }) = &mut event.data {
            query_id.target = id(4);
        }
    }
    let error = SiriusUiAnalyzer::try_new(id(1), events.into_iter())
        .err()
        .unwrap();
    assert!(error.to_string().contains(&id(4).to_string()), "{error}");
}

#[test]
fn leaf_plan_without_worker_is_rejected_at_import() {
    let mut events = fixture();
    for event in &mut events {
        if let E::Plan(s::PlanEvent::Declaration { worker_id, .. }) = &mut event.data {
            *worker_id = None;
        }
    }
    let error = SiriusUiAnalyzer::try_new(id(1), events.into_iter())
        .err()
        .unwrap();
    assert!(error.to_string().contains(&id(5).to_string()), "{error}");
}

fn add_plan_edges(events: &mut Vec<Event<E>>, ports: &[(u128, u128)], links: &[(u128, u128)]) {
    for &(port, operator) in ports {
        events.push(ev(
            port,
            0,
            E::Port(s::PortEvent::Declaration {
                operator_id: EntityRef::new(id(operator), ()),
                label: "port".into(),
            }),
        ));
    }
    for event in events {
        if event.id == id(5)
            && let E::Plan(s::PlanEvent::Declaration { edges, .. }) = &mut event.data
        {
            edges.extend(links.iter().map(|&(source, target)| s::Edge {
                source: EntityRef::new(id(source), ()),
                target: EntityRef::new(id(target), ()),
            }));
        }
    }
}

#[test]
fn plan_edges_cannot_reference_another_plans_ports() {
    for (source, target) in [(45, 46), (46, 45)] {
        let mut events = two_worker_fixture();
        add_plan_edges(&mut events, &[(45, 6), (46, 42)], &[(source, target)]);
        let error = SiriusUiAnalyzer::try_new(id(1), events.into_iter())
            .err()
            .unwrap();
        assert!(error.to_string().contains(&id(5).to_string()), "{error}");
        assert!(error.to_string().contains(&id(46).to_string()), "{error}");
    }
}

#[test]
fn plan_edges_cannot_form_operator_cycles() {
    let analyze = |links: &[(u128, u128)]| {
        let mut events = fixture();
        events.push(ev(
            15,
            0,
            E::Operator(s::OperatorEvent::Declaration {
                plan_id: EntityRef::new(id(5), ()),
                label: "filter".into(),
                type_name: "filter".into(),
                custom_attributes: Default::default(),
            }),
        ));
        // Use distinct input and output ports so only the operator graph has a cycle.
        let ports = [(16, 6), (17, 6), (18, 15), (19, 15)];
        add_plan_edges(&mut events, &ports, links);
        SiriusUiAnalyzer::try_new(id(1), events.into_iter())
    };
    analyze(&[(16, 18)]).unwrap();
    for links in [&[(16, 17)][..], &[(16, 18), (19, 17)]] {
        let error = analyze(links)
            .err()
            .expect("operator cycle was accepted")
            .to_string();
        assert!(error.contains(&format!("Plan {}", id(5))), "{error}");
        assert!(error.contains("cycle"), "{error}");
    }
}

#[test]
fn missing_plan_worker_is_rejected() {
    use quent_query_engine_analyzer::AnalyzerError;

    let mut events = fixture();
    for event in &mut events {
        if let E::Plan(s::PlanEvent::Declaration { worker_id, .. }) = &mut event.data {
            *worker_id = Some(EntityRef::new(id(99), ()));
        }
    }
    let error = SiriusUiAnalyzer::try_new(id(1), events.into_iter())
        .err()
        .unwrap();
    let AnalyzerError::Validation(message) = error else {
        panic!("expected a validation error, got {error}");
    };
    assert!(message.contains(&format!("Plan {}", id(5))), "{message}");
    assert!(message.contains(&format!("Worker {}", id(99))), "{message}");
}

#[test]
fn task_cannot_claim_a_queue_on_another_worker() {
    let mut events = two_worker_fixture();
    for event in &mut events {
        if let E::TaskQueue(s::TaskQueueEvent::Created {
            worker_id,
            gpu_device_id,
            ..
        }) = &mut event.data
        {
            worker_id.target = id(40);
            *gpu_device_id = None;
        }
    }
    assert_worker_mismatch(events, 9);
}

#[test]
fn batch_cannot_claim_memory_on_another_worker() {
    let mut events = two_worker_fixture();
    for event in &mut events {
        if event.id == id(43)
            && let E::DataBatch(s::DataBatchEvent::Stationary { memory, .. }) = &mut event.data
        {
            memory.target = id(8);
        }
    }
    assert_worker_mismatch(events, 8);
}

#[test]
fn channel_cannot_reference_memory_on_another_worker() {
    for (source, destination) in [(8, 44), (44, 8)] {
        let mut events = two_worker_fixture();
        events.push(ev(
            45,
            0,
            E::Channel(s::ChannelEvent::Declaration {
                source_tier: EntityRef::new(id(source), ()),
                destination_tier: EntityRef::new(id(destination), ()),
                worker_id: EntityRef::new(id(2), ()),
                gpu_id: None,
                label: "copy".into(),
            }),
        ));
        assert_worker_mismatch(events, 44);
    }
}

fn assert_worker_mismatch(events: Vec<Event<E>>, resource: u128) {
    let error = SiriusUiAnalyzer::try_new(id(1), events.into_iter())
        .err()
        .expect("cross-worker reference was accepted")
        .to_string();
    for expected in [resource, 2, 40] {
        assert!(error.contains(&id(expected).to_string()), "{error}");
    }
}

#[test]
fn queue_claim_cannot_target_memory() {
    let mut events = fixture();
    for event in &mut events {
        if let E::Task(s::TaskEvent::Queued { queue, .. }) = &mut event.data {
            queue.target = id(8);
        }
    }
    let error = SiriusUiAnalyzer::try_new(id(1), events.into_iter())
        .err()
        .unwrap();
    assert!(error.to_string().contains("TaskQueue"), "{error}");
    assert!(error.to_string().contains(&id(8).to_string()), "{error}");
}

#[test]
fn query_bundle_excludes_resources_on_unrelated_workers() {
    let mut events = fixture();
    events.extend([
        ev(
            40,
            0,
            E::Worker(s::WorkerEvent::Init {
                parent_engine_id: EntityRef::new(id(1), ()),
                process_id: "43".into(),
                tag: "other".into(),
            }),
        ),
        ev(
            41,
            0,
            E::TaskQueue(s::TaskQueueEvent::Created {
                worker_id: EntityRef::new(id(40), ()),
                gpu_device_id: None,
                label: "other queue".into(),
            }),
        ),
    ]);
    let analyzer = SiriusUiAnalyzer::try_new(id(1), events.into_iter()).unwrap();
    let entities = analyzer.query_bundle(id(4)).unwrap().entities;
    assert!(!entities.workers.contains_key(&id(40)));
    assert!(!entities.resources.contains_key(&id(41)));
    assert!(entities.resources.contains_key(&id(9)));
}
