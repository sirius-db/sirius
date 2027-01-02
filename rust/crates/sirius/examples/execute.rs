use sirius::{
    Bindings, Context, ContextConfigBuilder, DataType, Field, OutputDelivery, Plan, PlanNode,
    PrepareOptions, Schema, StartedExecution,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Replace these paths and schema with your configuration and local Parquet file.
    let config = ContextConfigBuilder::from_yaml("sirius.yaml")?.build()?;
    let mut context = Context::create(&config)?;
    let schema = Schema::new(&[Field {
        name: "id",
        data_type: DataType::Int64,
        nullable: true,
    }])?;
    let scan = PlanNode::scan_parquet("data.parquet", &schema)?;
    let plan = Plan::from_root(&scan.output("result")?)?;
    let prepared = context.prepare(&plan, Bindings::local())?;
    let StartedExecution { execution, reader } = prepared.start()?;
    let mut reader = reader.expect("default delivery materializes host Arrow");
    println!("schema: {:?}", reader.schema());

    // wait consumes only query control. The independent reader remains usable.
    let report = execution.wait()?;
    while let Some(batch) = reader.next_batch()? {
        println!("received {} rows", batch.num_rows());
        // Each batch owns host buffers that can outlive every engine handle.
    }
    println!("{} rows in {} batches", report.rows, report.batches);

    // For counts without host materialization, prepare again and use:
    let options = PrepareOptions::default().with_output_delivery(OutputDelivery::Discard);
    let started = context
        .prepare_with(&plan, Bindings::local(), options)?
        .start()?;
    assert!(started.reader.is_none());
    println!("count-only: {} rows", started.execution.wait()?.rows);
    Ok(())
}
