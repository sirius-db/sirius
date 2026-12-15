#![cfg(not(miri))]

use sirius::{Plan, PlanError, PlanNodeKind};

#[test]
fn imported_scan_owns_its_plan() -> Result<(), PlanError> {
    let bytes = include_bytes!("fixtures/substrait_scan.bin").to_vec();
    let plan = Plan::try_from_substrait(&bytes)?;
    drop(bytes);

    let root = plan.root();
    assert_eq!(root.kind(), PlanNodeKind::Filter);
    assert_eq!(root.input().unwrap().kind(), PlanNodeKind::ParquetScan);
    assert!(plan.describe().contains("e0 = e1 > e2"));
    assert!(plan.describe().contains("sirius orders.parquet"));
    Ok(())
}

#[test]
fn rejects_amplified_plan_before_translation() {
    // Each empty Plan.relations entry occupies only two bytes on the wire.
    let bytes = [0x1a, 0x00].repeat(17_000);
    assert!(matches!(
        Plan::try_from_substrait(&bytes),
        Err(PlanError::InvalidArgument(message)) if message.contains("decode budget")
    ));
}
