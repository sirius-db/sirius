// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};

use arrow_array::{Int64Array, RecordBatch};
use arrow_schema::{DataType, Field, Schema};
use parquet::arrow::ArrowWriter;
use prost::Message;
use sirius_ffi::{
    Fragment, LAKE_KNOWN_REASONS, LakeCallError, LakeClass, LakeColumn, LakeDeleteFile,
    LakeDeleteKind, LakeFile, LakeMissing, LakeOutcome, LakePhase, LakeProfile, LakeReason,
    LakeScan, LakeType, LakeVisibility, ObjectStoreConfigArgs, ObjectStoreSet, SiriusContext,
    SubstraitResult, lake_abi_version, lake_compiled_reasons, lake_scan_name, lake_scan_shape,
};
use substrait::proto::{
    NamedStruct, Plan, PlanRel, ReadRel, Rel, RelRoot, Type, plan_rel, read_rel, rel, r#type,
};

static GPU: Mutex<()> = Mutex::new(());

// Count range-sized Rust buffers on the test thread only. The C++ copy counter
// cannot see the two Vecs used to pass a slice of pairs through the bridge.
const RANGE_COUNT: usize = 4096;
thread_local! {
    static RANGE_ALLOCS: Cell<Option<usize>> = const { Cell::new(None) };
}
struct RangeWitness;
#[global_allocator]
static ALLOCATOR: RangeWitness = RangeWitness;
unsafe impl GlobalAlloc for RangeWitness {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= RANGE_COUNT * size_of::<u64>() {
            let _ = RANGE_ALLOCS.try_with(|c| c.set(c.get().map(|n| n + 1)));
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn count_range_allocations<T>(work: impl FnOnce() -> T) -> (T, usize) {
    RANGE_ALLOCS.set(Some(0));
    let result = work();
    (result, RANGE_ALLOCS.replace(None).unwrap())
}

fn context(dir: &Path) -> SiriusContext {
    let yaml = include_str!("../../../../test/cpp/scan/memory.yaml");
    let path = dir.join("lake.yaml");
    fs::write(&path, format!("{yaml}\n  lake_scan:\n    enabled: true\n")).unwrap();
    SiriusContext::from_config_file(&path).unwrap()
}

fn root_plan(read: ReadRel) -> Vec<u8> {
    Plan {
        relations: vec![PlanRel {
            rel_type: Some(plan_rel::RelType::Root(RelRoot {
                input: Some(Rel {
                    rel_type: Some(rel::RelType::Read(Box::new(read))),
                }),
                names: vec!["a".into()],
            })),
            ..Default::default()
        }],
        ..Default::default()
    }
    .encode_to_vec()
}

fn named(name: String) -> Vec<u8> {
    let ty = Type {
        kind: Some(r#type::Kind::I64(r#type::I64 {
            nullability: r#type::Nullability::Nullable as i32,
            type_variation_reference: 0,
        })),
    };
    root_plan(ReadRel {
        base_schema: Some(NamedStruct {
            names: vec!["a".into()],
            r#struct: Some(r#type::Struct {
                types: vec![ty],
                nullability: r#type::Nullability::Required as i32,
                type_variation_reference: 0,
            }),
        }),
        read_type: Some(read_rel::ReadType::NamedTable(read_rel::NamedTable {
            names: vec![name],
            ..Default::default()
        })),
        ..Default::default()
    })
}

fn local_parquet(path: &str) -> Vec<u8> {
    use read_rel::local_files::FileOrFiles;
    use read_rel::local_files::file_or_files::{FileFormat, ParquetReadOptions, PathType};

    root_plan(ReadRel {
        read_type: Some(read_rel::ReadType::LocalFiles(read_rel::LocalFiles {
            items: vec![FileOrFiles {
                path_type: Some(PathType::UriFile(path.to_owned())),
                file_format: Some(FileFormat::Parquet(ParquetReadOptions {})),
                ..Default::default()
            }],
            ..Default::default()
        })),
        ..Default::default()
    })
}

fn data(location: String, size: u64) -> LakeFile {
    LakeFile {
        location,
        size,
        version: None,
        ranges: None,
        row_count: None,
        delete_key: None,
        visibility: LakeVisibility::NotDeclared,
        deletes: vec![],
    }
}

fn scan(files: Vec<LakeFile>) -> LakeScan {
    LakeScan {
        profile: LakeProfile::ParquetFiles,
        profile_version: 1,
        selector: String::new(),
        label: String::new(),
        columns: vec![LakeColumn {
            name: "a".into(),
            ty: LakeType::BigInt,
            nullable: true,
            field_id: None,
            missing: LakeMissing::Required,
        }],
        delete_files: vec![],
        files,
    }
}

fn fixture(dir: &Path, physical: &str) -> LakeFile {
    let p = dir.join("input.parquet");
    let schema = Arc::new(Schema::new(vec![Field::new(
        physical,
        DataType::Int64,
        true,
    )]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from(vec![9, 37]))],
    )
    .unwrap();
    let mut writer = ArrowWriter::try_new(fs::File::create(&p).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    data(p.to_str().unwrap().into(), fs::metadata(p).unwrap().len())
}

fn ready(ctx: &SiriusContext, scan: &LakeScan) -> Fragment {
    let mut f = ctx.fragment().unwrap();
    f.declare_scan(1, scan).unwrap();
    f.build_typed(&named(lake_scan_name(1).unwrap())).unwrap();
    f
}

fn check_rows(value: &SubstraitResult, expected: &[i64]) {
    assert_eq!(value.schema.fields().len(), 1);
    let field = value.schema.field(0);
    assert_eq!(field.name(), "a");
    assert_eq!(field.data_type(), &DataType::Int64);
    let mut actual: Vec<i64> = value
        .batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
                .iter()
                .map(Option::unwrap)
        })
        .collect();
    actual.sort_unstable();
    assert_eq!(actual, expected);
}

fn raw(c: &LakeClass) -> u8 {
    match c {
        LakeClass::Invalid => 0,
        LakeClass::Unsupported => 1,
        LakeClass::Failed => 2,
        LakeClass::Cancelled => 3,
        LakeClass::Unknown(c) => *c,
    }
}

fn triple<T>(
    result: Result<T, LakeCallError>,
    cls: LakeClass,
    reason: &str,
    phase: LakePhase,
) -> LakeOutcome {
    let Err(LakeCallError::Outcome(o)) = result else {
        panic!("expected a structured lake error: {reason}")
    };
    assert_eq!(raw(&o.class), raw(&cls));
    assert_eq!(o.reason.name(), Some(reason));
    assert!(std::mem::discriminant(&o.phase) == std::mem::discriminant(&phase));
    o
}

#[test]
fn f02_named_fragment_exports_literal_rows_and_empty_schema() {
    let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let ctx = context(dir.path());
    for (request, expected) in [
        (scan(vec![fixture(dir.path(), "a")]), vec![9, 37]),
        (scan(vec![]), vec![]),
    ] {
        let mut f = ready(&ctx, &request);
        f.run_typed().unwrap();
        check_rows(&f.result_to_arrow_typed().unwrap(), &expected);
    }
}

#[test]
fn f12_reports_origin_at_declaration_build_route_and_run() {
    let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let ctx = context(dir.path());
    let mut malformed = fixture(dir.path(), "other");
    malformed.ranges = Some(vec![]);
    let mut f = ctx.fragment().unwrap();
    triple(
        f.declare_scan(1, &scan(vec![malformed])),
        LakeClass::Invalid,
        "lake_invalid_range",
        LakePhase::Construction,
    );
    let bytes = named(lake_scan_name(1).unwrap());
    let mut f = ctx.fragment().unwrap();
    let mut r = scan(vec![]);
    r.profile_version = 2;
    f.declare_scan(1, &r).unwrap();
    triple(
        f.build_typed(&bytes),
        LakeClass::Unsupported,
        "lake_profile_version",
        LakePhase::Validation,
    );
    let mut f = ctx.fragment().unwrap();
    let opts = ObjectStoreConfigArgs {
        endpoint: "http://127.0.0.1:10001".into(),
        region: "test-region".into(),
        access_key: "fixture-key".into(),
        secret_key: "fixture-secret".into(),
        uri_prefix: "s3://lake-peer/allowed/".into(),
        ..Default::default()
    };
    f.bind_object_stores(&ObjectStoreSet::new(&[opts]).unwrap())
        .unwrap();
    f.declare_scan(1, &scan(vec![data("s3://lake-peer/outside".into(), 42)]))
        .unwrap();
    triple(
        f.build_typed(&bytes),
        LakeClass::Unsupported,
        "lake_location_out_of_scope",
        LakePhase::Validation,
    );
    let fpath = dir.path().join("input.parquet");
    let mut f = ready(
        &ctx,
        &scan(vec![data(
            fpath.to_str().unwrap().into(),
            fs::metadata(&fpath).unwrap().len(),
        )]),
    );
    triple(
        f.run_typed(),
        LakeClass::Failed,
        "lake_file_schema",
        LakePhase::Execution,
    );
}

#[test]
fn f16_abi_and_independently_enumerated_reason_tables_agree() {
    use LakeClass::{Cancelled, Failed, Invalid, Unsupported};
    const EXPECTED: [(u16, &str, LakeClass); 54] = [
        (1, "lake_structural_limit", Invalid),
        (2, "lake_invalid_field", Invalid),
        (3, "lake_invalid_schema", Invalid),
        (4, "lake_invalid_range", Invalid),
        (5, "lake_duplicate_file", Invalid),
        (6, "lake_invalid_reference", Invalid),
        (7, "lake_invalid_visibility", Invalid),
        (8, "lake_request_version", Unsupported),
        (9, "lake_profile_version", Unsupported),
        (10, "lake_profile", Unsupported),
        (11, "lake_column_type", Unsupported),
        (12, "lake_missing_policy", Unsupported),
        (13, "lake_position_deletes", Unsupported),
        (14, "lake_range_with_positional_deletes", Unsupported),
        (15, "lake_equality_deletes", Unsupported),
        (16, "lake_deletion_vectors", Unsupported),
        (17, "lake_request_limit", Unsupported),
        (18, "lake_statement_limit", Unsupported),
        (19, "lake_allocation", Failed),
        (20, "lake_internal", Failed),
        (21, "lake_scan_undeclared", Invalid),
        (22, "lake_duplicate_scan", Invalid),
        (23, "lake_store_unconfigured", Unsupported),
        (24, "lake_location_scheme", Unsupported),
        (25, "lake_version_local", Unsupported),
        (26, "lake_missing_evidence", Unsupported),
        (27, "lake_object_size", Failed),
        (28, "lake_file_schema", Failed),
        (29, "lake_data_corrupt", Failed),
        (30, "lake_physical_encoding", Failed),
        (31, "lake_certificate_mismatch", Failed),
        (32, "lake_opened_identity", Failed),
        (33, "lake_executor", Failed),
        (34, "lake_prepared_statement", Unsupported),
        (35, "lake_location_out_of_scope", Unsupported),
        (36, "lake_location_unmatchable", Unsupported),
        (37, "lake_route_unavailable", Unsupported),
        (38, "lake_version_weak_validator", Unsupported),
        (39, "lake_version_id_unserved", Unsupported),
        (40, "lake_object_version", Failed),
        (41, "lake_object_changed", Failed),
        (42, "lake_credentials", Failed),
        (43, "lake_io", Failed),
        (44, "lake_cancelled", Cancelled),
        (45, "lake_disabled", Unsupported),
        (46, "lake_reserved_read", Invalid),
        (47, "lake_occurrence", Invalid),
        (48, "lake_call_order", Invalid),
        (49, "lake_namespace_collision", Failed),
        (50, "lake_commit", Failed),
        (51, "lake_export", Failed),
        (52, "lake_arrow_import", Failed),
        (53, "lake_arrow_drain", Failed),
        (54, "lake_runtime_unavailable", Failed),
    ];

    assert_eq!(lake_abi_version(), 1);
    let mut expected_map = BTreeMap::new();
    let (mut invalid, mut unsupported, mut failed, mut cancelled) = (0usize, 0, 0, 0);
    for (number, name, class) in &EXPECTED {
        match class {
            Invalid => invalid += 1,
            Unsupported => unsupported += 1,
            Failed => failed += 1,
            Cancelled => cancelled += 1,
            LakeClass::Unknown(_) => unreachable!(),
        }
        assert!(
            expected_map
                .insert(*number, ((*name).to_owned(), raw(class)))
                .is_none()
        );
    }
    assert_eq!((invalid, unsupported, failed, cancelled), (12, 22, 19, 1));

    let mut known = BTreeMap::new();
    for (number, name, class) in LAKE_KNOWN_REASONS {
        assert!(
            known
                .insert(*number, ((*name).to_owned(), raw(class)))
                .is_none()
        );
        assert_eq!(LakeReason(*number).name(), Some(*name));
        assert_eq!(
            LakeReason(*number).known_class().as_ref().map(raw),
            Some(raw(class))
        );
    }
    assert_eq!(LakeReason(0).name(), None);
    assert_eq!(LakeReason(55).name(), None);
    assert_eq!(known, expected_map);

    let mut compiled = BTreeMap::new();
    for (number, name, class) in lake_compiled_reasons() {
        assert!(compiled.insert(number, (name, class)).is_none());
    }
    assert_eq!(compiled, expected_map);
}

#[test]
fn refused_files_do_not_allocate_range_buffers() {
    let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let ctx = context(dir.path());
    let pairs: Vec<_> = (0..RANGE_COUNT as u64).map(|i| (2 * i, 1)).collect();
    let (_, control) = count_range_allocations(|| {
        std::hint::black_box(pairs.iter().copied().unzip::<_, _, Vec<_>, Vec<_>>())
    });
    assert!(control >= 2);
    for bad_end in [true, false] {
        let mut file = data(
            if bad_end { "/unused" } else { "" }.into(),
            2 * RANGE_COUNT as u64,
        );
        let mut ranges = pairs.clone();
        if bad_end {
            ranges.last_mut().unwrap().1 = 3;
        }
        file.ranges = Some(ranges);
        let request = scan(vec![file]);
        let reason = if bad_end {
            "lake_invalid_range"
        } else {
            "lake_invalid_field"
        };
        let (shape, copies) = count_range_allocations(|| lake_scan_shape(&request));
        triple(shape, LakeClass::Invalid, reason, LakePhase::Construction);
        assert_eq!(copies, 0);
        let mut f = ctx.fragment().unwrap();
        let (declared, copies) = count_range_allocations(|| f.declare_scan(1, &request));
        triple(
            declared,
            LakeClass::Invalid,
            reason,
            LakePhase::Construction,
        );
        assert_eq!(copies, 0);
    }
}

#[test]
fn oversized_range_list_is_refused_at_construction() {
    let mut file = data("/data".into(), 131_074);
    file.ranges = Some((0..65_537).map(|i| (2 * i, 1)).collect());
    let request = scan(vec![file]);
    triple(
        lake_scan_shape(&request),
        LakeClass::Invalid,
        "lake_structural_limit",
        LakePhase::Construction,
    );
    let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dir = tempfile::tempdir().unwrap();
    let ctx = context(dir.path());
    let mut f = ctx.fragment().unwrap();
    triple(
        f.declare_scan(1, &request),
        LakeClass::Invalid,
        "lake_structural_limit",
        LakePhase::Construction,
    );
    assert!(f.build_typed(&named(lake_scan_name(1).unwrap())).is_err());
}

#[test]
fn f18_name_checks_the_signed_id_boundary() {
    assert!(!lake_scan_name(i64::MAX as u64).unwrap().is_empty());
    triple(
        lake_scan_name(i64::MAX as u64 + 1),
        LakeClass::Invalid,
        "lake_invalid_field",
        LakePhase::Construction,
    );
}

#[test]
fn f21_shape_normalizes_twenty_eight_adjacent_ranges_but_not_empty_presence() {
    let mut d = data("/data".into(), 284);
    d.ranges = Some((0..28).map(|i| (4 + 10 * i, 10)).collect());
    d.visibility = LakeVisibility::Listed;
    d.deletes = vec![0];
    let mut r = scan(vec![d]);
    r.profile = LakeProfile::Iceberg;
    r.columns[0].field_id = Some(17);
    r.delete_files.push(LakeDeleteFile {
        kind: LakeDeleteKind::Position,
        location: "/positions".into(),
        size: 70,
        version: None,
    });
    let shape = lake_scan_shape(&r).unwrap();
    assert_eq!(shape.files.len(), 1);
    assert_eq!(
        shape.files[0].ranges.as_deref(),
        Some([(4, 280)].as_slice())
    );
    assert_eq!(shape.files[0].deletes, [0]);
    assert!(shape.identity_bytes > 0);
    r.files[0].ranges = Some(vec![]);
    triple(
        lake_scan_shape(&r),
        LakeClass::Invalid,
        "lake_invalid_range",
        LakePhase::Construction,
    );
}

#[cfg(feature = "testing")]
mod injected {
    use super::*;
    use sirius_ffi::{SiriusError, stream_view_name, testing};

    // The release witness lane preloads the same thread-local operator-new helper as C++.
    #[cfg(target_os = "linux")]
    fn check_allocator_failure(ctx: &SiriusContext) {
        use std::ffi::{c_char, c_void};
        #[link(name = "dl")]
        unsafe extern "C" {
            fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        }
        macro_rules! helper {
            ($name:expr, $ty:ty) => {{
                // SAFETY: RTLD_DEFAULT and a NUL-terminated static symbol name on Linux.
                let ptr = unsafe { dlsym(std::ptr::null_mut(), $name.as_ptr()) };
                assert!(!ptr.is_null(), "allocation witness helper is not preloaded");
                // SAFETY: these entry points have the specified C ABI in the test helper.
                unsafe { std::mem::transmute::<*mut c_void, $ty>(ptr) }
            }};
        }
        let arm = helper!(c"sirius_test_host_fault_arm", extern "C" fn(i32, usize));
        let minimum = helper!(c"sirius_test_host_fault_min_bytes", extern "C" fn(usize));
        let disarm = helper!(c"sirius_test_host_fault_disarm", extern "C" fn() -> usize);
        let fired = helper!(c"sirius_test_host_fault_fired", extern "C" fn() -> bool);
        let mut f = ctx.fragment().unwrap();
        let mut r = scan(vec![]);
        r.label = "l".repeat(240);
        arm(2, 1);
        minimum(r.label.len());
        let result = f.declare_scan(1, &r);
        let attempts = disarm();
        assert!(attempts > 0 && fired());
        triple(
            result,
            LakeClass::Failed,
            "lake_allocation",
            LakePhase::Construction,
        );
    }

    #[test]
    fn f12_f14_declaring_allocation_and_empty_detail_preserve_scalars() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let ctx = context(dir.path());
        #[cfg(target_os = "linux")]
        if std::env::var_os("SIRIUS_TEST_LAKE_ALLOCATOR").is_some() {
            check_allocator_failure(&ctx);
        }
        let mut f = ctx.fragment().unwrap();
        testing::fail_declaring_allocation_after(&mut f, 0);
        triple(
            f.declare_scan(1, &scan(vec![fixture(dir.path(), "a")])),
            LakeClass::Failed,
            "lake_allocation",
            LakePhase::Construction,
        );
        let mut next = ctx.fragment().unwrap();
        testing::fail_next_detail_allocation(&mut next);
        let failure = triple(
            next.run_typed(),
            LakeClass::Invalid,
            "lake_call_order",
            LakePhase::Execution,
        );
        assert!(failure.detail.is_empty());
        next.declare_scan(1, &scan(vec![])).unwrap();
        assert!(matches!(
            next.build_typed(&[0xff]),
            Err(LakeCallError::Other(SiriusError::Engine(_)))
        ));
    }

    #[test]
    fn f13_terminal_commit_cause_survives_relay_and_export() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let ctx = context(dir.path());
        let mut f = ctx.fragment().unwrap();
        triple(
            f.run_typed(),
            LakeClass::Invalid,
            "lake_call_order",
            LakePhase::Execution,
        );
        f.declare_output(17).unwrap();
        f.declare_scan(1, &scan(vec![fixture(dir.path(), "a")]))
            .unwrap();
        f.build_typed(&named(lake_scan_name(1).unwrap())).unwrap();
        let mut receiver = ctx.fragment().unwrap();
        receiver.declare_input_column(17, "a", "BIGINT").unwrap();
        receiver.build(&named(stream_view_name(17))).unwrap();
        testing::fail_next_run_commit(&mut f);
        triple(
            f.run_typed(),
            LakeClass::Failed,
            "lake_commit",
            LakePhase::Execution,
        );
        triple(
            receiver.relay_from_typed(&mut f, 17, 17, 0),
            LakeClass::Failed,
            "lake_commit",
            LakePhase::Execution,
        );
        triple(
            f.result_to_arrow_typed(),
            LakeClass::Failed,
            "lake_commit",
            LakePhase::Execution,
        );
    }

    #[test]
    fn f13_export_import_and_drain_fail_after_distinct_successful_commits() {
        let _lock = GPU.lock().unwrap_or_else(|e| e.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let ctx = context(dir.path());
        let file = fixture(dir.path(), "a");
        let r = scan(vec![file.clone()]);
        for reason in ["lake_export", "lake_arrow_import", "lake_arrow_drain"] {
            let mut f = ready(&ctx, &r);
            f.run_typed().unwrap();
            match reason {
                "lake_export" => testing::fail_next_export(&mut f),
                "lake_arrow_import" => testing::fail_next_arrow_import(),
                _ => testing::fail_next_arrow_drain(),
            }
            triple(
                f.result_to_arrow_typed(),
                LakeClass::Failed,
                reason,
                LakePhase::Execution,
            );
        }
        let mut ordinary = ctx.fragment().unwrap();
        ordinary.build(&local_parquet(&file.location)).unwrap();
        ordinary.run().unwrap();
        check_rows(&ordinary.result_to_arrow().unwrap(), &[9, 37]);
    }

    #[test]
    fn f16_unknown_wire_values_survive_decoding() {
        let o = testing::decode_raw_status(200, 65000, 9);
        assert!(matches!(o.class, LakeClass::Unknown(200)));
        assert_eq!(o.reason.0, 65000);
        assert!(o.reason.name().is_none());
        assert!(o.reason.known_class().is_none());
        assert!(matches!(o.phase, LakePhase::Unknown(9)));
    }
}
