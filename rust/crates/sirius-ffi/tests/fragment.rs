// Exercises the public `Fragment` binding. Every test that constructs a context requires one
// GPU and holds `GPU_CONTEXT_LOCK`: at most one engine context may be live in the process.
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Barrier, Mutex, MutexGuard};

use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use prost::Message;
use sirius_ffi::{
    ActivateState, AttemptKey, BuildState, Cancellation, ExecutionControl, ExecutionStatus,
    Fragment, SharedAttempt, SiriusContext, SiriusError, SubstraitResult, stream_view_name,
};
use substrait::proto::{NamedStruct, Plan, PlanRel, ReadRel, Rel, RelRoot, Type, plan_rel, rel};

static GPU_CONTEXT_LOCK: Mutex<()> = Mutex::new(());

fn gpu_lock() -> MutexGuard<'static, ()> {
    GPU_CONTEXT_LOCK
        .lock()
        .unwrap_or_else(|err| err.into_inner())
}

type Rows = Vec<(i64, String)>;

fn column_names() -> Vec<String> {
    vec!["id".to_string(), "name".to_string()]
}

/// Writes an `(id BIGINT, name VARCHAR)` Parquet file at `dir/file` holding one row per id,
/// named `n<id>`, and returns its whole-file `local_files` scan plan and its sorted rows.
fn parquet_fixture(dir: &Path, file: &str, ids: Range<i64>) -> (Vec<u8>, Rows) {
    let path = dir.join(file);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, false),
    ]));
    let id_column: ArrayRef = Arc::new(Int64Array::from(ids.clone().collect::<Vec<_>>()));
    let name_column: ArrayRef = Arc::new(StringArray::from(
        ids.clone().map(|i| format!("n{i}")).collect::<Vec<_>>(),
    ));
    let batch = RecordBatch::try_new(schema.clone(), vec![id_column, name_column]).unwrap();
    let mut writer =
        ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let rows = ids.map(|i| (i, format!("n{i}"))).collect();
    (scan_plan(&path), rows)
}

fn root_plan(read: ReadRel) -> Vec<u8> {
    Plan {
        relations: vec![PlanRel {
            rel_type: Some(plan_rel::RelType::Root(RelRoot {
                input: Some(Rel {
                    rel_type: Some(rel::RelType::Read(Box::new(read))),
                }),
                names: column_names(),
            })),
            ..Default::default()
        }],
        ..Default::default()
    }
    .encode_to_vec()
}

/// A whole-file `local_files` Parquet read of `path`.
fn scan_plan(path: &Path) -> Vec<u8> {
    use substrait::proto::read_rel::local_files::FileOrFiles;
    use substrait::proto::read_rel::local_files::file_or_files::{
        FileFormat, ParquetReadOptions, PathType,
    };
    use substrait::proto::read_rel::{LocalFiles, ReadType};

    root_plan(ReadRel {
        read_type: Some(ReadType::LocalFiles(LocalFiles {
            items: vec![FileOrFiles {
                path_type: Some(PathType::UriFile(path.to_str().unwrap().to_string())),
                file_format: Some(FileFormat::Parquet(ParquetReadOptions {})),
                ..Default::default()
            }],
            ..Default::default()
        })),
        ..Default::default()
    })
}

/// A read of input stream `stream_id`'s view, typed `(id BIGINT, name VARCHAR)`.
fn stream_read_plan(stream_id: u64) -> Vec<u8> {
    use substrait::proto::read_rel::{NamedTable, ReadType};
    use substrait::proto::r#type::{self, Kind, Nullability};

    let nullability = Nullability::Nullable as i32;
    let types = vec![
        Type {
            kind: Some(Kind::I64(r#type::I64 {
                type_variation_reference: 0,
                nullability,
            })),
        },
        Type {
            kind: Some(Kind::String(r#type::String {
                type_variation_reference: 0,
                nullability,
            })),
        },
    ];
    root_plan(ReadRel {
        base_schema: Some(NamedStruct {
            names: column_names(),
            r#struct: Some(r#type::Struct {
                types,
                type_variation_reference: 0,
                nullability: Nullability::Required as i32,
            }),
        }),
        read_type: Some(ReadType::NamedTable(NamedTable {
            names: vec![stream_view_name(stream_id)],
            ..Default::default()
        })),
        ..Default::default()
    })
}

/// Sorted `(id, name)` rows of a result, independent of batch boundaries.
fn rows(result: &SubstraitResult) -> Rows {
    let mut rows = Vec::new();
    for batch in &result.batches {
        assert_eq!(batch.num_columns(), 2, "expected id and name columns");
        assert_eq!(batch.column(0).null_count(), 0, "unexpected null id");
        assert_eq!(batch.column(1).null_count(), 0, "unexpected null name");
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .expect("id column");
        let names = batch
            .column(1)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("name column");
        for i in 0..batch.num_rows() {
            rows.push((ids.value(i), names.value(i).to_string()));
        }
    }
    rows.sort();
    rows
}

/// Builds and runs a result fragment over `plan` on `ctx` and returns its rows.
fn run_result_fragment(ctx: &SiriusContext, plan: &[u8]) -> Rows {
    let mut fragment = ctx.fragment().expect("create fragment");
    fragment.build(plan).expect("build");
    fragment.run().expect("run");
    rows(&fragment.result_to_arrow().expect("result_to_arrow"))
}

/// An intermediate fragment that scans `plan` into output stream `stream_id`; built, not run.
fn built_scan_into_stream(ctx: &SiriusContext, plan: &[u8], stream_id: u64) -> Fragment {
    let mut fragment = ctx.fragment().expect("create fragment");
    fragment.declare_output(stream_id).expect("declare_output");
    fragment.build(plan).expect("build");
    fragment
}

/// A result fragment that reads input stream `stream_id` (`id BIGINT`, `name VARCHAR`, from
/// sender 0); built, not run.
fn built_stream_reader(ctx: &SiriusContext, stream_id: u64) -> Fragment {
    let mut fragment = ctx.fragment().expect("create fragment");
    fragment
        .declare_input_column(stream_id, "id", "BIGINT")
        .expect("declare id");
    fragment
        .declare_input_column(stream_id, "name", "VARCHAR")
        .expect("declare name");
    fragment.build(&stream_read_plan(stream_id)).expect("build");
    fragment
}

/// A result fragment returns the schema and rows that `execute_substrait_result` returns for
/// the same plan on the same context.
#[test]
fn result_fragment_matches_execute_substrait_result() {
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, expected) = parquet_fixture(dir.path(), "t.parquet", 0..5);
    let mut ctx = SiriusContext::new().expect("bring up sirius context");

    let direct = ctx
        .execute_substrait_result(&plan)
        .expect("execute_substrait_result");
    assert_eq!(rows(&direct), expected);

    let mut fragment = ctx.fragment().expect("create fragment");
    fragment.build(&plan).expect("build");
    fragment.run().expect("run");
    let result = fragment.result_to_arrow().expect("result_to_arrow");
    assert_eq!(result.schema, direct.schema);
    assert_eq!(rows(&result), rows(&direct));
}

/// Rows parked on an intermediate fragment's output stream reach a reader of that stream's view
/// through `relay_from`.
#[test]
fn relay_moves_parked_batches_to_stream_reader() {
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, expected) = parquet_fixture(dir.path(), "t.parquet", 0..3);
    let ctx = SiriusContext::new().expect("bring up sirius context");

    let mut source = built_scan_into_stream(&ctx, &plan, 1);
    source.run().expect("run source");
    let parked = source.output_batch_count(1).expect("output_batch_count");
    assert!(parked >= 1, "parked batches: {parked}");
    assert_eq!(
        source.output_row_count(1).expect("output_row_count"),
        expected.len() as u64
    );
    assert_eq!(
        source.output_types().expect("output_types"),
        vec!["BIGINT", "VARCHAR"]
    );

    let mut reader = built_stream_reader(&ctx, 1);
    let moved = reader.relay_from(&mut source, 1, 1, 0).expect("relay_from");
    assert_eq!(moved, parked);
    reader.run().expect("run reader");
    assert_eq!(
        rows(&reader.result_to_arrow().expect("result_to_arrow")),
        expected
    );
}

/// Each misuse returns `Err`, and a correct fragment runs on the same context after it.
#[test]
fn misuse_is_an_error_and_engine_stays_usable() {
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, expected) = parquet_fixture(dir.path(), "t.parquet", 0..3);
    let ctx = SiriusContext::new().expect("bring up sirius context");
    let assert_usable_after = |misuse: &str| {
        assert_eq!(
            run_result_fragment(&ctx, &plan),
            expected,
            "a correct fragment after {misuse}"
        );
    };

    {
        let mut fragment = ctx.fragment().unwrap();
        fragment.build(&plan).unwrap();
        assert!(
            fragment.declare_input_column(1, "id", "BIGINT").is_err(),
            "declare_input_column after build"
        );
        assert!(
            fragment.declare_output(1).is_err(),
            "declare_output after build"
        );
    }
    assert_usable_after("a declaration after build");

    {
        let mut fragment = ctx.fragment().unwrap();
        fragment.build(&plan).unwrap();
        assert!(fragment.build(&plan).is_err(), "build twice");
    }
    assert_usable_after("build twice");

    {
        let mut fragment = ctx.fragment().unwrap();
        assert!(fragment.run().is_err(), "run before build");
    }
    assert_usable_after("run before build");

    {
        let mut fragment = built_scan_into_stream(&ctx, &plan, 1);
        fragment.run().unwrap();
        assert!(
            fragment.result_to_arrow().is_err(),
            "result_to_arrow on an intermediate fragment"
        );
    }
    assert_usable_after("result_to_arrow on an intermediate fragment");

    {
        let mut fragment = ctx.fragment().unwrap();
        fragment.build(&plan).unwrap();
        assert!(
            fragment.result_to_arrow().is_err(),
            "result_to_arrow before run"
        );
    }
    assert_usable_after("result_to_arrow before run");

    {
        let fragment = ctx.fragment().unwrap();
        assert!(
            fragment.output_row_count(1).is_err(),
            "output_row_count before build"
        );
        assert!(
            fragment.output_types().is_err(),
            "output_types before build"
        );
    }
    assert_usable_after("output_row_count and output_types before build");

    {
        let fragment = built_scan_into_stream(&ctx, &plan, 1);
        assert!(
            fragment.output_row_count(9).is_err(),
            "output_row_count of an unknown stream"
        );
        assert!(
            fragment.output_batch_count(9).is_err(),
            "output_batch_count of an unknown stream"
        );
        let mut reader = built_stream_reader(&ctx, 1);
        assert!(
            reader.close_input(9, 0).is_err(),
            "close_input of an unknown stream"
        );
    }
    assert_usable_after("an unknown stream id");

    {
        let mut source = built_scan_into_stream(&ctx, &plan, 1);
        let mut reader = built_stream_reader(&ctx, 1);
        assert!(
            reader.relay_from(&mut source, 1, 1, 0).is_err(),
            "relay_from a source that has not run"
        );
    }
    assert_usable_after("relay_from a source that has not run");
}

/// A `build()` that fails leaves the fragment unbuilt: a valid plan then builds and runs.
#[test]
fn failed_build_leaves_fragment_buildable() {
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, expected) = parquet_fixture(dir.path(), "t.parquet", 0..3);
    let ctx = SiriusContext::new().expect("bring up sirius context");

    let mut fragment = ctx.fragment().expect("create fragment");
    assert!(fragment.build(b"not a substrait plan").is_err());
    fragment.build(&plan).expect("build after a failed build");
    fragment.run().expect("run");
    assert_eq!(
        rows(&fragment.result_to_arrow().expect("result_to_arrow")),
        expected
    );
}

/// A fragment built on one thread is run, read and dropped on another.
#[test]
fn fragment_moves_to_another_thread() {
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, expected) = parquet_fixture(dir.path(), "t.parquet", 0..3);
    let ctx = SiriusContext::new().expect("bring up sirius context");

    let mut fragment = ctx.fragment().expect("create fragment");
    fragment.build(&plan).expect("build");
    let moved_rows = std::thread::spawn(move || {
        fragment.run().expect("run");
        let result_rows = rows(&fragment.result_to_arrow().expect("result_to_arrow"));
        drop(fragment);
        result_rows
    })
    .join()
    .expect("fragment thread");
    assert_eq!(moved_rows, expected);
}

#[test]
fn fragment_drops_its_engine_on_another_thread() {
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, expected) = parquet_fixture(dir.path(), "t.parquet", 0..3);
    let ctx = SiriusContext::new().expect("bring up sirius context");
    let mut fragment = built_scan_into_stream(&ctx, &plan, 1);
    drop(ctx);

    let count = std::thread::spawn(move || {
        fragment.run().expect("run");
        let count = fragment.output_row_count(1).expect("output_row_count");
        drop(fragment);
        count
    })
    .join()
    .expect("fragment thread");
    assert_eq!(count, expected.len() as u64);

    let next = SiriusContext::new().expect("a new context after the fragment thread exits");
    assert_eq!(run_result_fragment(&next, &plan), expected);
}

/// A fragment keeps its engine alive after the context is dropped, and the engine goes away
/// with the last fragment, so a new context can be constructed.
#[test]
fn fragment_outlives_its_context() {
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, expected) = parquet_fixture(dir.path(), "t.parquet", 0..3);
    let ctx = SiriusContext::new().expect("bring up sirius context");

    let mut fragment = ctx.fragment().expect("create fragment");
    drop(ctx);
    fragment
        .build(&plan)
        .expect("build after the context is dropped");
    fragment.run().expect("run after the context is dropped");
    let result_rows = rows(&fragment.result_to_arrow().expect("result_to_arrow"));
    assert_eq!(result_rows, expected);
    drop(fragment);

    let _ctx = SiriusContext::new().expect("a new context after the last fragment is dropped");
}

/// Two threads started together each build and run their own result fragment on one context.
#[test]
fn two_threads_run_fragments_on_one_context() {
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let fixtures = [
        parquet_fixture(dir.path(), "a.parquet", 0..4),
        parquet_fixture(dir.path(), "b.parquet", 100..103),
    ];
    let ctx = SiriusContext::new().expect("bring up sirius context");
    let start = Barrier::new(fixtures.len());

    let results: Vec<Rows> = std::thread::scope(|scope| {
        let threads: Vec<_> = fixtures
            .iter()
            .map(|(plan, _)| {
                let (ctx, start) = (&ctx, &start);
                scope.spawn(move || {
                    start.wait();
                    run_result_fragment(ctx, plan)
                })
            })
            .collect();
        threads
            .into_iter()
            .map(|thread| thread.join().expect("fragment thread"))
            .collect()
    });
    for ((_, expected), result_rows) in fixtures.iter().zip(&results) {
        assert_eq!(result_rows, expected);
    }
}

#[test]
fn stream_view_name_names_the_input_view() {
    assert_eq!(stream_view_name(7), "sirius_stream_7");
}

#[test]
fn fragment_is_send_and_context_is_send_and_sync() {
    fn assert_send<T: Send>() {}
    fn assert_send_and_sync<T: Send + Sync>() {}
    assert_send::<Fragment>();
    assert_send_and_sync::<Cancellation>();
    assert_send_and_sync::<SiriusContext>();
}

#[test]
fn fragment_calls_return_sirius_error() {
    fn takes<T>(_: Result<T, SiriusError>) {}

    // Type-check the calls without running them or requiring a particular fragment state.
    let _ = |ctx: &SiriusContext, fragment: &mut Fragment, source: &mut Fragment| {
        takes(ctx.fragment());
        takes(fragment.declare_input_column(1, "id", "BIGINT"));
        takes(fragment.declare_input_sender(1, 0));
        takes(fragment.declare_input_cardinality(1, 3));
        takes(fragment.declare_output(2));
        takes(fragment.declare_output_broadcast());
        takes(fragment.declare_output_hash_key(0));
        takes(fragment.build(&[]));
        takes(fragment.relay_from(source, 2, 1, 0));
        takes(fragment.close_input(1, 0));
        takes(fragment.run());
        takes(fragment.start());
        takes(fragment.wait());
        takes(fragment.output_batch_count(2));
        takes(fragment.output_row_count(2));
        takes(fragment.output_types());
        takes(fragment.result_to_arrow());
    };
    let _: fn() -> Result<SiriusContext, cxx::Exception> = SiriusContext::new;
    let _: fn(&Path) -> Result<SiriusContext, cxx::Exception> = SiriusContext::from_config_file;
}

#[test]
fn unbuilt_run_preserves_the_engine_exception() {
    let _guard = gpu_lock();
    let ctx = SiriusContext::new().expect("bring up sirius context");
    let mut fragment = ctx.fragment().expect("create fragment");
    match fragment.run().expect_err("run before build") {
        SiriusError::Engine(error) => {
            assert_eq!(error.what(), "Fragment: build() must run before run()")
        }
        other => panic!("expected the original engine exception, got {other:?}"),
    }
}

#[test]
fn async_rejection_retry_relay_and_late_cancel() {
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, expected) = parquet_fixture(dir.path(), "async.parquet", 5..24);
    let ctx = SiriusContext::new().unwrap();
    let mut sender = built_scan_into_stream(&ctx, &plan, 7);
    let mut receiver = built_stream_reader(&ctx, 7);
    assert!(matches!(receiver.start(), Err(SiriusError::Submission(_))));
    assert!(matches!(receiver.wait(), Err(SiriusError::Engine(_))));
    let stale = sender.start().unwrap();
    assert!(receiver.relay_from(&mut sender, 7, 7, 0).is_err());
    assert!(sender.output_row_count(7).is_err());
    sender.wait().unwrap();
    assert!(sender.wait().is_err());
    assert!(receiver.relay_from(&mut sender, 7, 7, 0).unwrap() > 0);
    drop(sender);
    drop(ctx);
    let signal = receiver.start().unwrap();
    stale.cancel();
    let result = std::thread::spawn(move || {
        receiver.wait().unwrap();
        receiver.result_to_arrow().unwrap()
    })
    .join()
    .unwrap();
    signal.cancel();
    assert_eq!(rows(&result), expected);
}

#[test]
fn async_execution_failure_is_distinct_from_rejection() {
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, _) = parquet_fixture(dir.path(), "vanished.parquet", 1..100);
    let ctx = SiriusContext::new().unwrap();
    let mut reader = ctx.fragment().unwrap();
    reader.build(&plan).unwrap();
    std::fs::remove_file(dir.path().join("vanished.parquet")).unwrap();
    let stop = reader.start().expect("physical read follows submission");
    let error = reader.wait().expect_err("file removed after binding");
    assert!(matches!(error, SiriusError::Execution { .. }), "{error:?}");
    stop.cancel();
    assert!(reader.result_to_arrow().is_err());
    let (next, expected) = parquet_fixture(dir.path(), "next.parquet", 5..10);
    assert_eq!(run_result_fragment(&ctx, &next), expected);
}

#[test]
fn async_schema_drift_reports_source_error() {
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, _) = parquet_fixture(dir.path(), "input.parquet", 1..6);
    let ctx = SiriusContext::new().unwrap();
    let mut reader = ctx.fragment().unwrap();
    reader.build(&plan).unwrap();

    // Replace a bound input with a valid file whose projected columns are absent.
    let path = dir.path().join("replacement.parquet");
    let batch =
        RecordBatch::try_from_iter([("other", Arc::new(Int64Array::from(vec![1])) as ArrayRef)])
            .unwrap();
    let mut writer =
        ArrowWriter::try_new(std::fs::File::create(&path).unwrap(), batch.schema(), None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    std::fs::rename(path, dir.path().join("input.parquet")).unwrap();

    let _stop = reader.start().unwrap();
    let error = reader.wait().unwrap_err();
    assert!(
        matches!(
            error,
            SiriusError::Execution {
                status: ExecutionStatus::SourceError,
                ..
            }
        ),
        "{error:?}"
    );
    assert!(reader.result_to_arrow().is_err());
}

#[test]
fn shared_stop_before_submission_and_after_acceptance() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SharedAttempt>();
    assert_send_sync::<ExecutionControl>();
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, _) = parquet_fixture(dir.path(), "parked.parquet", 0..12);
    let key = AttemptKey {
        query_hi: 0,
        query_lo: u64::MAX,
        attempt: 1,
    };
    let ctx = SiriusContext::new().unwrap();
    let expired = ctx
        .shared_attempt(key, Some(std::time::Instant::now()))
        .unwrap();
    assert!(expired.admit().is_err());
    let attempt = ctx.shared_attempt(key, None).unwrap();
    let mut rejected = attempt.fragment(0).unwrap();
    let early = rejected.execution_control().unwrap();
    assert!(rejected.prepare_shared(b"invalid").is_err());
    rejected.prepare_shared(&plan).unwrap();
    early.cancel();
    assert!(matches!(
        rejected.submit_parked(),
        Err(SiriusError::Submission(_))
    ));
    assert!(matches!(rejected.wait(), Err(SiriusError::Engine(_))));
    drop(rejected);

    let mut accepted = attempt.fragment(1).unwrap();
    let ctrl = Arc::new(accepted.execution_control().unwrap());
    assert!(accepted.build(&plan).is_err());
    assert_eq!(accepted.prepare_shared(&plan).unwrap(), BuildState::Built);
    assert!(accepted.start().is_err());
    accepted.submit_parked().unwrap();
    assert!(attempt.finish().is_err());
    let waiter = std::thread::spawn(move || accepted.wait());
    let stop = Arc::clone(&ctrl);
    std::thread::spawn(move || stop.cancel()).join().unwrap();
    assert!(matches!(
        waiter.join().unwrap(),
        Err(SiriusError::Execution {
            status: ExecutionStatus::Cancelled,
            ..
        })
    ));
    attempt.finish().unwrap();
    drop(attempt);
    drop(ctx);
    ctrl.cancel();
    assert_eq!(ctrl.try_activate().unwrap(), ActivateState::Completed);
}

#[test]
fn shared_input_requires_close_and_retries_with_a_private_stream_view() {
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, expected) = parquet_fixture(dir.path(), "input.parquet", 5..24);
    let ctx = SiriusContext::new().unwrap();
    let attempt = ctx
        .shared_attempt(
            AttemptKey {
                query_hi: 3,
                query_lo: 5,
                attempt: 8,
            },
            None,
        )
        .unwrap();
    let mut sender = attempt.fragment(0).unwrap();
    sender.declare_output(7).unwrap();
    sender.prepare_shared(&plan).unwrap();
    let mut receiver = attempt.fragment(1).unwrap();
    receiver.declare_input_column(7, "id", "BIGINT").unwrap();
    receiver.declare_input_column(7, "name", "VARCHAR").unwrap();
    receiver.prepare_shared(&stream_read_plan(7)).unwrap();
    let receive = receiver.execution_control().unwrap();
    assert!(matches!(
        receiver.submit_parked(),
        Err(SiriusError::Submission(_))
    ));
    assert!(receiver.wait().is_err());
    let send = sender.execution_control().unwrap();
    sender.submit_parked().unwrap();
    attempt.admit().unwrap();
    assert_eq!(send.try_activate().unwrap(), ActivateState::Activated);
    sender.wait().unwrap();
    let mut independent = built_stream_reader(&ctx, 7);
    assert!(matches!(
        independent.relay_from(&mut sender, 7, 7, 0),
        Err(SiriusError::Engine(_))
    ));
    assert!(independent.start().is_err());
    drop(independent);
    assert!(receiver.relay_from(&mut sender, 7, 7, 0).unwrap() > 0);
    receiver.submit_parked().unwrap();
    assert_eq!(receive.try_activate().unwrap(), ActivateState::Activated);
    drop(ctx);
    receiver.wait().unwrap();
    attempt.finish().unwrap();
    assert_eq!(rows(&receiver.result_to_arrow().unwrap()), expected);
}

#[test]
fn shared_deadline_only_shrinks_for_this_attempt() {
    use sirius_ffi::WaitOrigin;
    use std::time::{Duration, Instant};
    let _guard = gpu_lock();
    let dir = tempfile::tempdir().unwrap();
    let (plan, _) = parquet_fixture(dir.path(), "deadline.parquet", 0..12);
    let ctx = SiriusContext::new().unwrap();
    let key = AttemptKey {
        query_hi: 815,
        query_lo: 1,
        attempt: 1,
    };
    let old = ctx.shared_attempt(key, None).unwrap();
    old.tighten_deadline(Instant::now());
    old.tighten_deadline(Instant::now() + Duration::from_secs(30));
    assert!(old.admit().is_err());
    old.finish().unwrap();

    let owner = Arc::new(ctx.shared_attempt(key, None).unwrap());
    owner.admit().unwrap();
    let mut f = owner.fragment(0).unwrap();
    let c = f.execution_control().unwrap();
    f.prepare_shared(&plan).unwrap();
    f.submit_parked().unwrap();
    let seen = c.version();
    let end = Instant::now() + Duration::from_millis(80);
    let other = Arc::clone(&owner);
    let writer = std::thread::spawn(move || {
        other.tighten_deadline(end + Duration::from_secs(30));
    });
    owner.tighten_deadline(end);
    writer.join().unwrap();
    assert_ne!(seen, c.version());
    assert!(matches!(
        f.wait(),
        Err(SiriusError::Execution {
            status: ExecutionStatus::Cancelled,
            ..
        })
    ));
    assert_eq!(f.wait_origin(), WaitOrigin::ActivationDeadline);
    owner.finish().unwrap();
    owner.tighten_deadline(Instant::now());
    let next = ctx.shared_attempt(key, None).unwrap();
    next.admit().unwrap();
    let mut g = next.fragment(1).unwrap();
    g.prepare_shared(&plan).unwrap();
    let gate = g.execution_control().unwrap();
    g.submit_parked().unwrap();
    assert_eq!(gate.try_activate().unwrap(), ActivateState::Activated);
    g.wait().unwrap();
    assert_eq!(g.wait_origin(), WaitOrigin::Other);
    next.finish().unwrap();
}
