//! Native execution integration coverage. Run in a fresh process with a GPU:
//! `cargo test -p sirius --test execution -- --ignored --test-threads=1`.
//! SIRIUS_BUILD_DIR must point to a library built with the public execution API.
#![cfg(not(miri))]

use arrow_array::{Array, BooleanArray, Int64Array};
use sirius::{
    Bindings, Comparison, Context, ContextConfigBuilder, DataType, ExecutionError, Expression,
    Field, OutputDelivery, Plan, PlanNode, PrepareOptions, Schema, SourceCheck, StartedExecution,
};

fn fixture_plan() -> Plan {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../test/cpp/config/data/host_arrow_result.parquet");
    let schema = Schema::new(&[
        Field {
            name: "id",
            data_type: DataType::Int64,
            nullable: true,
        },
        Field {
            name: "flag",
            data_type: DataType::Boolean,
            nullable: true,
        },
    ])
    .unwrap();
    Plan::from_root(
        &PlanNode::scan_parquet(fixture, &schema)
            .unwrap()
            .output("result")
            .unwrap(),
    )
    .unwrap()
}

#[test]
#[ignore = "requires a GPU and the matching native Sirius library; run serially"]
fn retained_handles_nullable_arrow_and_count_only() -> Result<(), Box<dyn std::error::Error>> {
    let config = ContextConfigBuilder::new()?.build()?;
    let mut context = Context::create(&config)?;
    let plan = fixture_plan();
    let options = PrepareOptions::default().with_source_check(SourceCheck::AtPrepare);
    let prepared = plan.prepare_with(&mut context, Bindings::local(), options)?;
    assert_eq!(prepared.plan().describe(), plan.describe());
    // Neither the configuration nor the caller's plan reference is retained by Rust.
    drop(config);
    drop(plan);

    // Transfer a prepared plan and start it on another thread.
    let StartedExecution { execution, reader } = std::thread::spawn(move || prepared.start())
        .join()
        .unwrap()?;
    let mut reader = reader.expect("materialized delivery");
    assert_eq!(reader.schema().fields().len(), 2);
    assert_eq!(reader.schema().field(0).name(), "id");
    assert_eq!(reader.schema().field(1).name(), "flag");
    assert!(reader.schema().field(0).is_nullable());
    let report = std::thread::spawn(move || execution.wait())
        .join()
        .unwrap()?;
    assert_eq!(report.rows, 3);
    assert_eq!(report.output_name, "result");
    assert!(report.batches > 0);
    let mut batches = Vec::new();
    while let Some(batch) = reader.next_batch()? {
        batches.push(batch);
    }
    assert_eq!(batches.iter().map(|b| b.num_rows()).sum::<usize>(), 3);
    assert!(reader.next_batch()?.is_none());
    drop(reader);

    let plan = fixture_plan();
    let options = PrepareOptions::default().with_output_delivery(OutputDelivery::Discard);
    let started = context
        .prepare_with(&plan, Bindings::local(), options)?
        .start()?;
    assert!(started.reader.is_none());
    let count = started.execution.wait()?;
    assert_eq!(count.output_name, "result");
    assert_eq!(count.rows, 3);
    assert!(count.batches > 0);

    // Dropping the reader must not cancel its independently owned execution.
    let StartedExecution { execution, reader } =
        context.prepare(&plan, Bindings::local())?.start()?;
    drop(reader);
    assert_eq!(execution.wait()?.rows, 3);

    // The native lease follows retained children, not the Rust Context's lifetime.
    let prepared = context.prepare(&plan, Bindings::local())?;
    let config = ContextConfigBuilder::new()?.build()?;
    assert!(matches!(
        Context::create(&config),
        Err(ExecutionError::ContextInitialization(_))
    ));
    drop(context);
    drop(plan);
    assert!(matches!(
        Context::create(&config),
        Err(ExecutionError::ContextInitialization(_))
    ));
    let StartedExecution { execution, reader } = prepared.start()?;
    let mut reader = reader.expect("materialized delivery");
    assert!(matches!(
        Context::create(&config),
        Err(ExecutionError::ContextInitialization(_))
    ));
    assert_eq!(execution.wait()?.rows, 3);
    while let Some(batch) = reader.next_batch()? {
        batches.push(batch);
    }
    // Even a reader at EOF owns the engine and excludes replacement.
    assert!(matches!(
        Context::create(&config),
        Err(ExecutionError::ContextInitialization(_))
    ));
    let exported_schema = reader.schema();
    // Final engine teardown can run on another thread; exported buffers remain valid.
    std::thread::spawn(move || drop(reader)).join().unwrap();

    let mut rows = Vec::new();
    for batch in &batches {
        assert_eq!(batch.num_columns(), 2);
        let ids = batch
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let flags = batch
            .column(1)
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        for i in 0..batch.num_rows() {
            rows.push((
                (!ids.is_null(i)).then(|| ids.value(i)),
                (!flags.is_null(i)).then(|| flags.value(i)),
            ));
        }
    }
    rows.sort();
    let mut expected = [
        (Some(17), Some(true)),
        (None, Some(false)),
        (Some(31), None),
    ]
    .repeat(2);
    expected.sort();
    assert_eq!(rows, expected);
    // Exported arrays do not count as live engines.
    let config = ContextConfigBuilder::new()?.build()?;
    drop(Context::create(&config)?);
    assert_eq!(exported_schema.fields().len(), 2);
    drop(batches);
    Ok(())
}

#[test]
#[ignore = "requires a GPU and the matching native Sirius library; run serially"]
fn source_errors_and_empty_results() -> Result<(), Box<dyn std::error::Error>> {
    let config = ContextConfigBuilder::new()?.build()?;
    let mut context = Context::create(&config)?;
    let schema = Schema::new(&[Field {
        name: "id",
        data_type: DataType::Int64,
        nullable: true,
    }])?;
    let dir = tempfile::tempdir()?;
    let missing = Plan::from_root(
        &PlanNode::scan_parquet(dir.path().join("missing.parquet"), &schema)?.output("result")?,
    )?;
    let options = PrepareOptions::default().with_source_check(SourceCheck::AtPrepare);
    let remote = Plan::from_root(
        &PlanNode::scan_parquet("s3://bucket/data.parquet", &schema)?.output("result")?,
    )?;
    assert!(matches!(
        remote.prepare(&mut context, Bindings::local()),
        Err(ExecutionError::Unsupported(_))
    ));
    assert!(matches!(
        context.prepare_with(&missing, Bindings::local(), options),
        Err(ExecutionError::SourceMismatch(_))
    ));

    // Deferred open succeeds at submission and reports the original failure from
    // both independent handles. It must never produce partial output or EOF.
    let StartedExecution { execution, reader } =
        context.prepare(&missing, Bindings::local())?.start()?;
    let mut reader = reader.expect("materialized delivery");
    let terminal = execution.wait().unwrap_err();
    assert!(matches!(terminal, ExecutionError::SourceMismatch(_)));
    for _ in 0..2 {
        assert_eq!(
            reader.next_batch().unwrap_err().to_string(),
            terminal.to_string()
        );
    }
    drop(reader);

    let input = fixture_plan()
        .root()
        .input()
        .expect("output has a scan input");
    let predicate = input
        .column(0)?
        .compare(Comparison::Greater, &Expression::literal_int64(i64::MAX)?)?;
    let empty = Plan::from_root(&input.filter(&predicate)?.output("empty")?)?;
    let StartedExecution { execution, reader } =
        context.prepare(&empty, Bindings::local())?.start()?;
    let mut reader = reader.expect("materialized delivery");
    assert_eq!(reader.schema().fields().len(), 2);
    let report = execution.wait()?;
    assert_eq!((report.rows, report.batches), (0, 0));
    assert!(reader.next_batch()?.is_none());
    assert!(reader.next_batch()?.is_none());
    drop(reader);

    // Drop without wait must retire safely and leave the runtime reusable.
    let options = PrepareOptions::default().with_output_delivery(OutputDelivery::Discard);
    let execution = context
        .prepare_with(&fixture_plan(), Bindings::local(), options)?
        .start()?
        .execution;
    drop(execution);
    assert_eq!(
        context
            .prepare_with(&fixture_plan(), Bindings::local(), options)?
            .start()?
            .execution
            .wait()?
            .rows,
        3
    );
    Ok(())
}

#[test]
#[ignore = "requires a GPU and the matching native Sirius library; run serially"]
fn engine_lease_released_after_rollback_and_execution_retirement()
-> Result<(), Box<dyn std::error::Error>> {
    let invalid = tempfile::NamedTempFile::new()?;
    std::fs::write(
        invalid.path(),
        "sirius:\n  memory:\n    gpu:\n      usage_limit_bytes: 18446744073709551615\n",
    )?;
    let invalid_config = ContextConfigBuilder::from_yaml(invalid.path())?.build()?;
    assert!(matches!(
        Context::create(&invalid_config),
        Err(ExecutionError::ContextInitialization(_))
    ));
    let config = ContextConfigBuilder::new()?.build()?;
    let mut context = Context::create(&config)?;
    let options = PrepareOptions::default().with_output_delivery(OutputDelivery::Discard);
    let started = context
        .prepare_with(&fixture_plan(), Bindings::local(), options)?
        .start()?;
    assert!(started.reader.is_none());
    drop(context);
    assert!(matches!(
        Context::create(&config),
        Err(ExecutionError::ContextInitialization(_))
    ));
    let report = std::thread::spawn(move || started.execution.wait())
        .join()
        .unwrap()?;
    // Reports retain only copied metadata; neither they nor input plans hold the engine slot.
    drop(Context::create(&config)?);
    assert_eq!(report.rows, 3);
    assert_eq!(report.output_name, "result");
    Ok(())
}
