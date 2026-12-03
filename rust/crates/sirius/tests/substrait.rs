#![cfg(not(miri))]

use sirius::{Plan, PlanError, PlanNodeKind};

#[test]
fn imported_scan_owns_its_plan() -> Result<(), PlanError> {
    let bytes = include_bytes!("fixtures/substrait_scan.bin").to_vec();
    let plan = Plan::try_from_substrait(&bytes)?;
    drop(bytes);

    assert_eq!(plan.root().kind(), PlanNodeKind::ParquetScan);
    assert!(plan.describe().contains("sirius orders.parquet"));
    Ok(())
}
