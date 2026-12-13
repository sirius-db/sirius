// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#[path = "fixtures/lake/fixture.rs"]
mod fixture;

use fixture::{cell, host, params, receipt, ticket};
use starrocks_plan_translator::*;
use starrocks_thrift::{
    data_sinks::TPlanFragmentDestination,
    internal_service::TExecPlanFragmentParams,
    plan_nodes::{TFileScanNode, TJoinOp, TNestLoopJoinNode, TPlanNodeType, TScanRange},
    types::TTableType,
};
use std::{collections::BTreeMap, fs, path::Path, process::Command};
use substrait::proto::{
    Expression, Plan, Rel, expression, function_argument, plan_rel, read_rel, rel,
};
use thrift::protocol::{TBinaryInputProtocol, TSerializable};

const P1: &str = "P1-single";
const D2: &str = "D2-pilot-single";

fn translate(
    name: &str,
    p: &TExecPlanFragmentParams,
    r: Option<&AssignmentReceipt>,
) -> Result<TranslatedPlan, TranslateError> {
    PlanTranslator::new().translate_fragment_with_receipt(p, &host(), &ticket(name), r)
}

fn ok(name: &str) -> TranslatedPlan {
    translate(name, &params(name, 0), Some(&receipt(name))).unwrap()
}

fn refused(result: Result<TranslatedPlan, TranslateError>, reason: CnReason, invalid: bool) {
    let outcome = match result {
        Err(TranslateError::Lake { outcome, .. }) => outcome,
        Ok(plan) => panic!(
            "expected {reason:?}, got success with {} declared scans",
            plan.lake_scans.len()
        ),
        Err(other) => panic!("expected {reason:?}, got a different error: {other}"),
    };
    assert!(matches!(
        (&outcome.class, invalid),
        (LakeClassKind::Invalid, true) | (LakeClassKind::Unsupported, false)
    ));
    let ReasonCode::Cn(r) = outcome.reason else {
        panic!("translator invented an engine reason")
    };
    assert_eq!(r.0, reason.0);
    assert_eq!(outcome.phase, if invalid { 1 } else { 2 });
}

fn refused_at(result: Result<TranslatedPlan, TranslateError>, reason: CnReason, field: &str) {
    assert!(
        matches!(&result, Err(TranslateError::Lake { what, .. }) if *what == field),
        "expected refusal at {field}, got {result:?}"
    );
    let invalid = reason == CnReason::INVALID_ASSIGNMENT;
    refused(result, reason, invalid);
}

fn chain(plan: &Plan) -> (Vec<&Expression>, &[String]) {
    let Some(plan_rel::RelType::Root(root)) = &plan.relations[0].rel_type else {
        panic!("not a root")
    };
    let mut r: &Rel = root.input.as_ref().unwrap();
    let mut filters = vec![];
    loop {
        match r.rel_type.as_ref().unwrap() {
            rel::RelType::Project(p) => r = p.input.as_deref().unwrap(),
            rel::RelType::Fetch(f) => r = f.input.as_deref().unwrap(),
            rel::RelType::Filter(f) => {
                filters.push(f.condition.as_deref().unwrap());
                r = f.input.as_deref().unwrap();
            }
            rel::RelType::Read(read) => {
                let Some(read_rel::ReadType::NamedTable(t)) = &read.read_type else {
                    panic!("not a named lake read")
                };
                return (filters, &t.names);
            }
            _ => panic!("unexpected relation above scan"),
        }
    }
}

fn predicate(p: &Plan, e: &Expression) -> String {
    use substrait::proto::extensions::simple_extension_declaration::MappingType;
    match e.rex_type.as_ref().unwrap() {
        expression::RexType::Selection(s) => {
            let Some(expression::field_reference::ReferenceType::DirectReference(seg)) =
                &s.reference_type
            else {
                panic!("expected slot")
            };
            let Some(expression::reference_segment::ReferenceType::StructField(field)) =
                &seg.reference_type
            else {
                panic!("expected struct field")
            };
            format!("${}", field.field)
        }
        expression::RexType::Literal(l) => {
            use expression::literal::LiteralType;
            match l.literal_type.as_ref().unwrap() {
                LiteralType::Boolean(v) => v.to_string(),
                LiteralType::I64(v) => v.to_string(),
                LiteralType::I32(v) => v.to_string(),
                other => panic!("unexpected P2 literal: {other:?}"),
            }
        }
        expression::RexType::ScalarFunction(f) => {
            let name = p
                .extensions
                .iter()
                .find_map(|x| match x.mapping_type.as_ref()? {
                    MappingType::ExtensionFunction(n)
                        if n.function_anchor == f.function_reference =>
                    {
                        Some(n.name.as_str())
                    }
                    _ => None,
                })
                .unwrap();
            let mut arguments = f
                .arguments
                .iter()
                .map(|arg| {
                    let Some(function_argument::ArgType::Value(v)) = &arg.arg_type else {
                        panic!("expected value argument")
                    };
                    predicate(p, v)
                })
                .collect::<Vec<_>>();
            if matches!(name, "and" | "or" | "equal") {
                arguments.sort();
            }
            format!("{name}({})", arguments.join(","))
        }
        _ => panic!("unexpected P2 expression"),
    }
}

#[test]
fn t01_t02_plain_file_names_ranges_output_and_exact_residual() {
    for key in [P1, "P2-pilot-single"] {
        let t = ok(key);
        assert_eq!(t.lake_scans.len(), 1);
        let scan = &t.lake_scans[0];
        assert!(matches!(scan.profile, LakeProfileKind::ParquetFiles));
        assert_eq!(
            scan.columns
                .iter()
                .map(|c| c.name.as_str())
                .collect::<Vec<_>>(),
            ["id", "flag", "payload"]
        );
        assert!(scan.columns.iter().all(|c| c.field_id.is_none()
            && c.nullable
            && matches!(c.missing, LakeMissingKind::Required)));
        assert_eq!(scan.files.len(), 1);
        let file = &scan.files[0];
        assert_eq!(file.location, "s3://fixture-bucket-1/plain/p1.parquet");
        assert_eq!(file.size, 436);
        assert!(matches!(file.visibility, LakeVisibilityKind::NotDeclared));
        assert!(file.deletes.is_empty() && scan.delete_files.is_empty());
        if let LakeRanges::Ranged(ranges) = &file.ranges {
            assert_eq!(ranges, &[(0, 436)]);
        }
        assert_eq!(t.raw_ranges.len(), 1);
        assert_eq!(
            (
                t.raw_ranges[0].offset,
                t.raw_ranges[0].length,
                t.raw_ranges[0].file_length
            ),
            (0, 436, 436)
        );
        let (filters, names) = chain(&t.plan);
        assert_eq!(names.len(), 1);
        if key == P1 {
            assert!(filters.is_empty());
            assert_eq!(t.output_names, ["id", "flag", "payload"]);
        } else {
            assert_eq!(t.output_names, ["payload", "id"]);
            let [filter] = filters.as_slice() else {
                panic!("expected the scan's row filter")
            };
            assert_eq!(
                predicate(&t.plan, filter),
                "and(gte($0,2),or(equal($1,false),is_null($1)))"
            );
        }
    }
}

#[test]
fn t03_t04_iceberg_tuple_order_stable_ids_and_conditional_absence() {
    for (key, columns) in [
        ("I1-single", vec![("id", 1), ("flag", 2), ("payload", 3)]),
        (
            "I2-pilot-single",
            vec![("id", 1), ("flag", 2), ("renamed", 3)],
        ),
        (
            "I3-pilot-single",
            vec![("payload", 3), ("id", 1), ("flag", 2)],
        ),
    ] {
        let t = ok(key);
        let scan = &t.lake_scans[0];
        assert!(matches!(scan.profile, LakeProfileKind::Iceberg));
        assert_eq!(
            scan.columns
                .iter()
                .map(|c| (c.name.as_str(), c.field_id.unwrap()))
                .collect::<Vec<_>>(),
            columns
        );
        for f in &scan.files {
            assert!(matches!(f.visibility, LakeVisibilityKind::ProvedEmpty));
        }
        let actual: Vec<_> = scan.files.iter().map(|f| (&f.location, f.size)).collect();
        let inv = cell(key)["evidence"]["scans"][0]["inventory"]
            .as_array()
            .unwrap();
        assert_eq!(actual.len(), inv.len());
        for i in inv {
            assert!(
                actual
                    .iter()
                    .any(|(p, s)| p.as_str() == i[0].as_str().unwrap()
                        && *s == i[1].as_u64().unwrap())
            );
        }
    }
    let key = "I4-pilot-single";
    let p = params(key, 0);
    let extra = cell(key)["evidence"]["writer_extra_values"]
        .as_array()
        .unwrap();
    assert!(extra.iter().any(|v| v.as_i64() == Some(99)) && extra.iter().any(|v| v.is_null()));
    for mode in 0..4 {
        let mut r = receipt(key);
        let ScanSource::Iceberg { fields, .. } = &mut r.scans[0].source else {
            panic!("I4 is Iceberg")
        };
        fields.iter_mut().find(|f| f.field_id == 4).unwrap().source = match mode {
            0 => FieldSource::NullWhenAbsent,
            1 => FieldSource::Physical,
            2 => FieldSource::External,
            _ => FieldSource::Unknown,
        };
        let res = translate(key, &p, Some(&r));
        if mode >= 2 {
            refused(res, CnReason::MISSING_EVIDENCE, false);
            continue;
        }
        let t = res.unwrap();
        let s = &t.lake_scans[0];
        assert_eq!(s.files.len(), 2);
        let c = s.columns.iter().find(|c| c.name == "extra").unwrap();
        assert_eq!(c.field_id, Some(4));
        assert!(c.nullable);
        assert!(matches!(
            (&c.missing, mode),
            (LakeMissingKind::NullIfAbsent, 0) | (LakeMissingKind::Required, 1)
        ));
    }
}

#[test]
fn t05_t06_actual_sidecar_edges_and_all_raw_d2_ranges() {
    for (key, edge_count) in [
        ("D1-pilot-single", 1),
        (D2, 1),
        ("D3-pilot-single", 2),
        ("D4-pilot-single", 1),
    ] {
        let t = ok(key);
        let s = &t.lake_scans[0];
        let evidence = &cell(key)["evidence"]["scans"][0];
        assert_eq!(s.delete_files.len(), 1);
        assert_eq!(
            s.files.len(),
            evidence["inventory"].as_array().unwrap().len()
        );
        assert_eq!(evidence["edges"].as_array().unwrap().len(), edge_count);
        assert_eq!(
            s.files.iter().map(|f| f.deletes.len()).sum::<usize>(),
            edge_count
        );
        for file in &s.files {
            let edge = evidence["edges"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e[0].as_str() == Some(&file.location));
            if let Some(e) = edge {
                assert!(matches!(file.visibility, LakeVisibilityKind::Listed));
                assert_eq!(file.deletes.len(), 1);
                let side = &s.delete_files[file.deletes[0] as usize];
                assert!(matches!(side.kind, LakeDeleteKindKind::Position));
                assert_eq!(side.location, e[1].as_str().unwrap());
                assert_eq!(side.size, e[2].as_u64().unwrap());
                assert_eq!(
                    file.delete_key.as_deref().unwrap_or(&file.location),
                    e[3].as_str().unwrap()
                );
            } else {
                assert!(matches!(file.visibility, LakeVisibilityKind::ProvedEmpty));
                assert!(file.deletes.is_empty());
            }
        }
        if key == D2 {
            let ranges = evidence["ranges"].as_array().unwrap();
            assert_eq!(ranges.len(), 28);
            assert_eq!(t.raw_ranges.len(), 28);
            for (i, (r, w)) in t.raw_ranges.iter().zip(ranges).enumerate() {
                assert_eq!(r.index, i);
                assert!(matches!(r.map, RangeMap::PerNode));
                assert_eq!(r.driver, None);
                assert_eq!(r.location, w[0].as_str().unwrap());
                assert_eq!(
                    (r.offset, r.length),
                    (w[1].as_i64().unwrap(), w[2].as_i64().unwrap())
                );
            }
        }
    }
}

#[test]
fn t07_missing_authority_is_not_a_route_refusal_or_a_substitute_for_an_epoch() {
    let p = params(P1, 0);
    refused(translate(P1, &p, None), CnReason::MISSING_EVIDENCE, false);
    for change in 0..6 {
        let mut r = receipt(P1);
        let mut h = host();
        match change {
            0 => r.attempt.epoch += 1,
            1 => r.scans[0].complete_once = false,
            2 => {
                let ScanSource::PlainFiles {
                    immutable,
                    inventory,
                    ..
                } = &mut r.scans[0].source
                else {
                    unreachable!()
                };
                *immutable = false;
                for i in inventory {
                    i.strong_etag = None;
                }
            }
            3 => r.producer.incremental_scan_ranges = true,
            4 => r.producer.iceberg_identity_column_optimize = true,
            _ => h.authorized_prefixes.clear(),
        }
        refused(
            PlanTranslator::new().translate_fragment_with_receipt(&p, &h, &ticket(P1), Some(&r)),
            CnReason::MISSING_EVIDENCE,
            false,
        );
    }
    let outside = HostConfig {
        authorized_prefixes: vec!["s3://designated-elsewhere/".into()],
    };
    let t = PlanTranslator::new()
        .translate_fragment_with_receipt(&p, &outside, &ticket(P1), Some(&receipt(P1)))
        .unwrap();
    assert_eq!(
        t.lake_scans[0].files[0].location,
        "s3://fixture-bucket-1/plain/p1.parquet"
    );
    let key = "I5-fe-default-single";
    refused(
        translate(key, &params(key, 0), Some(&receipt(key))),
        CnReason::MISSING_EVIDENCE,
        false,
    );
}

#[test]
fn t07_version_dependent_declarations_never_silently_drop_either_validator() {
    let name = "D1-pilot-single";
    let mut r = receipt(name);
    let ScanSource::Iceberg {
        immutable,
        inventory,
        sidecars,
        ..
    } = &mut r.scans[0].source
    else {
        unreachable!()
    };
    *immutable = false;
    assert_eq!(inventory.len(), 1);
    assert_eq!(sidecars.len(), 1);
    inventory[0].strong_etag = Some("\"data-validator\"".into());
    sidecars[0].strong_etag = Some("\"sidecar-validator\"".into());
    match translate(name, &params(name, 0), Some(&r)) {
        Ok(t) => {
            let s = &t.lake_scans[0];
            assert_eq!(
                s.files[0].strong_etag.as_deref(),
                Some("\"data-validator\"")
            );
            assert_eq!(
                s.delete_files[0].strong_etag.as_deref(),
                Some("\"sidecar-validator\"")
            );
        }
        // An explicitly immutable-only implementation is allowed to refuse before emission.
        Err(TranslateError::Lake { outcome, .. }) => {
            assert!(matches!(outcome.class, LakeClassKind::Unsupported) && outcome.phase == 2)
        }
        _ => panic!("version-dependent input lost its declaration or typed refusal"),
    }
}

fn range(p: &mut TExecPlanFragmentParams, index: usize) -> &mut TScanRange {
    &mut p
        .params
        .as_mut()
        .unwrap()
        .per_node_scan_ranges
        .get_mut(&0)
        .unwrap()[index]
        .scan_range
}

#[test]
fn the_wire_query_must_match_the_selected_ticket() {
    let mut p = params(P1, 0);
    p.params.as_mut().unwrap().query_id.lo += 1;
    refused(
        translate(P1, &p, Some(&receipt(P1))),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn a_mutable_inventory_needs_a_strong_validator_not_an_empty_string() {
    let mut r = receipt(P1);
    let ScanSource::PlainFiles {
        immutable,
        inventory,
        ..
    } = &mut r.scans[0].source
    else {
        unreachable!()
    };
    *immutable = false;
    inventory[0].strong_etag = Some(String::new());
    refused(
        translate(P1, &params(P1, 0), Some(&r)),
        CnReason::MISSING_EVIDENCE,
        false,
    );
}

#[test]
fn one_schema_id_cannot_bind_two_distinct_field_names() {
    let name = "I1-single";
    let mut p = params(name, 0);
    let table = &mut p
        .desc_tbl
        .as_mut()
        .unwrap()
        .table_descriptors
        .as_mut()
        .unwrap()[0];
    let schema = table
        .iceberg_table
        .as_mut()
        .unwrap()
        .iceberg_schema
        .as_mut()
        .unwrap()
        .fields
        .as_mut()
        .unwrap();
    let id = schema
        .iter()
        .find(|f| f.name.as_deref() == Some("id"))
        .unwrap()
        .field_id;
    let mut alias = schema
        .iter()
        .find(|f| f.name.as_deref() == Some("id"))
        .unwrap()
        .clone();
    alias.name = Some("unprojected_alias".to_owned());
    assert!(id.is_some());
    schema.push(alias);
    refused(
        translate(name, &p, Some(&receipt(name))),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn standalone_receipt_cannot_hide_a_second_instance() {
    let mut p = params(P1, 0);
    p.params.as_mut().unwrap().instances_number = Some(2);
    refused(
        translate(P1, &p, Some(&receipt(P1))),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn singleton_receipt_excludes_an_output_destination() {
    let mut p = params(P1, 0);
    let exec = p.params.as_mut().unwrap();
    let mut other = exec.fragment_instance_id.clone();
    other.lo += 1;
    exec.destinations = Some(vec![TPlanFragmentDestination::new(other, None, None, None)]);
    refused(
        translate(P1, &p, Some(&receipt(P1))),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn singleton_receipt_excludes_an_exchange_sender() {
    let mut p = params(P1, 0);
    p.params.as_mut().unwrap().per_exch_num_senders.insert(3, 1);
    refused(
        translate(P1, &p, Some(&receipt(P1))),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn singleton_sender_hints_are_optional_but_cannot_contradict_the_receipt() {
    for (count, index, field) in [
        (Some(2), Some(0), Some("num_senders")),
        (Some(1), Some(1), Some("sender_id")),
        (None, None, None),
    ] {
        let mut p = params(P1, 0);
        let ex = p.params.as_mut().unwrap();
        ex.num_senders = count;
        ex.sender_id = index;
        let translated = translate(P1, &p, Some(&receipt(P1)));
        if let Some(field) = field {
            refused_at(translated, CnReason::INVALID_ASSIGNMENT, field);
        } else {
            assert_eq!(translated.unwrap().lake_scans.len(), 1);
        }
    }
}

#[test]
fn mutable_file_validators_follow_the_engine_byte_alphabet() {
    for (tag, valid) in [
        ("\"a b\"", false),
        ("\"a\tb\"", false),
        ("\"a\x7fb\"", false),
        ("\"!#~\u{80}\"", true),
    ] {
        let mut r = receipt(P1);
        let ScanSource::PlainFiles {
            immutable,
            inventory,
            ..
        } = &mut r.scans[0].source
        else {
            unreachable!()
        };
        *immutable = false;
        inventory[0].strong_etag = Some(tag.into());
        let translated = translate(P1, &params(P1, 0), Some(&r));
        if valid {
            assert_eq!(
                translated.unwrap().lake_scans[0].files[0]
                    .strong_etag
                    .as_deref(),
                Some(tag)
            );
        } else {
            refused(translated, CnReason::MISSING_EVIDENCE, false);
        }
    }
}

#[test]
fn immutable_inventory_cannot_supply_a_weak_validator() {
    let name = "D1-pilot-single";
    let p = params(name, 0);
    for sidecar in [false, true] {
        let mut r = receipt(name);
        let ScanSource::Iceberg {
            immutable,
            inventory,
            sidecars,
            ..
        } = &mut r.scans[0].source
        else {
            unreachable!()
        };
        assert!(*immutable);
        let f = if sidecar {
            &mut sidecars[0]
        } else {
            &mut inventory[0]
        };
        f.strong_etag = Some("W/\"fixture-tag\"".into());
        refused(
            translate(name, &p, Some(&r)),
            CnReason::MISSING_EVIDENCE,
            false,
        );
    }
}

#[test]
fn every_sidecar_in_the_inventory_must_be_listed() {
    let mut r = receipt(D2);
    let ScanSource::Iceberg { sidecars, .. } = &mut r.scans[0].source else {
        unreachable!()
    };
    let mut extra = sidecars[0].clone();
    extra.location.push_str(".unlisted");
    sidecars.push(extra);
    refused(
        translate(D2, &params(D2, 0), Some(&r)),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn scan_tuple_and_parent_row_must_agree() {
    let mut p = params(P1, 0);
    let node = &mut p.fragment.as_mut().unwrap().plan.as_mut().unwrap().nodes[0];
    assert_eq!(
        node.row_tuples,
        [node.hdfs_scan_node.as_ref().unwrap().tuple_id.unwrap()]
    );
    node.row_tuples[0] += 100;
    refused(
        translate(P1, &p, Some(&receipt(P1))),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn an_assignment_for_an_unknown_scan_node_is_not_discarded() {
    let mut p = params(P1, 0);
    let ranges = &mut p.params.as_mut().unwrap().per_node_scan_ranges;
    ranges.insert(17, ranges[&0].clone());
    refused(
        translate(P1, &p, Some(&receipt(P1))),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn an_hdfs_assignment_on_an_ordinary_node_is_not_a_named_read() {
    let mut p = params(P1, 0);
    let node = &mut p.fragment.as_mut().unwrap().plan.as_mut().unwrap().nodes[0];
    node.node_type = TPlanNodeType::FILE_SCAN_NODE;
    node.hdfs_scan_node = None;
    refused(translate(P1, &p, None), CnReason::INVALID_ASSIGNMENT, true);
}

#[test]
fn a_lake_range_cannot_also_select_a_second_arm() {
    let mut p = params(P1, 0);
    range(&mut p, 0).kudu_scan_token = Some(vec![1]);
    refused(
        translate(P1, &p, Some(&receipt(P1))),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn missing_materialized_slot_type_is_a_classified_lake_refusal() {
    let mut p = params(P1, 0);
    p.desc_tbl
        .as_mut()
        .unwrap()
        .slot_descriptors
        .as_mut()
        .unwrap()[0]
        .slot_type = None;
    refused(
        translate(P1, &p, Some(&receipt(P1))),
        CnReason::MISSING_EVIDENCE,
        false,
    );
}

#[test]
fn missing_slot_identity_parent_and_type_report_the_actual_field() {
    for (field, reason) in [
        ("slot_descriptors.id", CnReason::INVALID_ASSIGNMENT),
        ("slot_descriptors.parent", CnReason::INVALID_ASSIGNMENT),
        ("slot_type", CnReason::MISSING_EVIDENCE),
    ] {
        let mut p = params(P1, 0);
        let slot = &mut p
            .desc_tbl
            .as_mut()
            .unwrap()
            .slot_descriptors
            .as_mut()
            .unwrap()[0];
        match field {
            "slot_descriptors.id" => slot.id = None,
            "slot_descriptors.parent" => slot.parent = None,
            _ => slot.slot_type = None,
        }
        refused_at(translate(P1, &p, Some(&receipt(P1))), reason, field);
    }
}

#[test]
fn empty_assignment_preserves_raw_ranges_but_cannot_mask_an_overlap() {
    for (next, overlap) in [(4, true), (8, false)] {
        let (mut p, mut r) = (params(P1, 0), receipt(P1));
        let sent = p
            .params
            .as_mut()
            .unwrap()
            .per_node_scan_ranges
            .get_mut(&0)
            .unwrap();
        let base = sent.pop().unwrap();
        let evidence = r.scans[0].ranges.pop().unwrap();
        let expected = [(0, 8), (2, 0), (next, 4)];
        for (offset, length) in expected {
            let mut entry = base.clone();
            let hdfs = entry.scan_range.hdfs_scan_range.as_mut().unwrap();
            hdfs.offset = Some(offset);
            hdfs.length = Some(length);
            sent.push(entry);
            r.scans[0].ranges.push(RangeEvidence {
                offset,
                length,
                ..evidence.clone()
            });
        }
        let translated = translate(P1, &p, Some(&r));
        if overlap {
            refused_at(translated, CnReason::INVALID_ASSIGNMENT, "offset");
        } else {
            assert_eq!(
                translated
                    .unwrap()
                    .raw_ranges
                    .iter()
                    .map(|r| (r.offset, r.length))
                    .collect::<Vec<_>>(),
                expected
            );
        }
    }
}

#[test]
fn a_repeated_range_is_not_once_only_even_if_the_receipt_repeats_it() {
    let mut p = params(P1, 0);
    let ranges = p
        .params
        .as_mut()
        .unwrap()
        .per_node_scan_ranges
        .get_mut(&0)
        .unwrap();
    ranges.push(ranges[0].clone());
    let mut r = receipt(P1);
    let assigned = &mut r.scans[0].ranges;
    assigned.push(assigned[0].clone());
    refused(
        translate(P1, &p, Some(&r)),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn split_file_count_is_consistent_when_supplied() {
    let mut p = params(D2, 0);
    let first = range(&mut p, 0)
        .hdfs_scan_range
        .as_ref()
        .unwrap()
        .record_count
        .unwrap();
    range(&mut p, 1)
        .hdfs_scan_range
        .as_mut()
        .unwrap()
        .record_count = Some(first + 1);
    refused(
        translate(D2, &p, Some(&receipt(D2))),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn later_split_must_verify_its_own_sidecar_metadata() {
    let mut p = params(D2, 0);
    let delete = &mut range(&mut p, 1)
        .hdfs_scan_range
        .as_mut()
        .unwrap()
        .delete_files
        .as_mut()
        .unwrap()[0];
    delete.length = Some(delete.length.unwrap() + 1);
    refused(
        translate(D2, &p, Some(&receipt(D2))),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn listed_delete_needs_a_nonempty_target_key() {
    let mut r = receipt(D2);
    let ScanSource::Iceberg { edges, .. } = &mut r.scans[0].source else {
        unreachable!()
    };
    edges[0].target_key.clear();
    refused(
        translate(D2, &params(D2, 0), Some(&r)),
        CnReason::MISSING_EVIDENCE,
        false,
    );
}

#[test]
fn conflicting_sidecar_inventory_entries_are_not_first_wins() {
    let mut r = receipt(D2);
    let ScanSource::Iceberg { sidecars, .. } = &mut r.scans[0].source else {
        unreachable!()
    };
    let mut other = sidecars[0].clone();
    other.size += 1;
    sidecars.push(other);
    refused(
        translate(D2, &params(D2, 0), Some(&r)),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn t08_t09_single_changed_wire_field_distinguishes_unsupported_contradictory_and_unproved() {
    for key in ["X3-orc-pilot-single", "P6-pilot-single"] {
        refused(
            translate(key, &params(key, 0), Some(&receipt(key))),
            CnReason::UNSUPPORTED_SCAN,
            false,
        );
    }
    let valid = params(D2, 0);
    let trusted = receipt(D2);
    for mode in 0..10 {
        let mut p = valid.clone();
        let h = range(&mut p, 0).hdfs_scan_range.as_mut().unwrap();
        let (why, invalid) = match mode {
            0 => {
                h.file_length = h.file_length.map(|n| n + 1);
                (CnReason::INVALID_ASSIGNMENT, true)
            }
            1 => {
                let list = h.delete_files.as_mut().unwrap();
                list.push(list[0].clone());
                (CnReason::INVALID_ASSIGNMENT, true)
            }
            2 => {
                h.table_id = Some(987654);
                (CnReason::INVALID_ASSIGNMENT, true)
            }
            3 => {
                h.delete_files = None;
                (CnReason::INVALID_ASSIGNMENT, true)
            }
            4 => {
                h.identity_partition_slot_ids = Some(vec![0]);
                (CnReason::UNSUPPORTED_SCAN, false)
            }
            5 => {
                for v in p
                    .params
                    .as_mut()
                    .unwrap()
                    .per_node_scan_ranges
                    .get_mut(&0)
                    .unwrap()
                {
                    v.scan_range
                        .hdfs_scan_range
                        .as_mut()
                        .unwrap()
                        .delete_files
                        .as_mut()
                        .unwrap()[0]
                        .file_format =
                        Some(starrocks_thrift::descriptors::THdfsFileFormat::UNKNOWN);
                }
                (CnReason::UNSUPPORTED_SCAN, false)
            }
            6 => {
                p.params
                    .as_mut()
                    .unwrap()
                    .per_node_scan_ranges
                    .get_mut(&0)
                    .unwrap()[0]
                    .has_more = Some(true);
                (CnReason::UNSUPPORTED_SCAN, false)
            }
            7 => {
                let q = params("P2-pilot-single", 0);
                let expr = q
                    .fragment
                    .unwrap()
                    .plan
                    .unwrap()
                    .nodes
                    .into_iter()
                    .find_map(|x| x.conjuncts.filter(|v| !v.is_empty()))
                    .unwrap()
                    .remove(0);
                p.fragment.as_mut().unwrap().plan.as_mut().unwrap().nodes[0]
                    .hdfs_scan_node
                    .as_mut()
                    .unwrap()
                    .partition_conjuncts = Some(vec![expr]);
                (CnReason::UNSUPPORTED_SCAN, false)
            }
            8 => {
                let count = params("P7-count-pilot-single", 1)
                    .fragment
                    .unwrap()
                    .plan
                    .unwrap()
                    .nodes
                    .into_iter()
                    .find_map(|n| n.hdfs_scan_node)
                    .unwrap();
                assert_eq!(count.can_use_count_opt, Some(true));
                p.fragment.as_mut().unwrap().plan.as_mut().unwrap().nodes[0]
                    .hdfs_scan_node
                    .as_mut()
                    .unwrap()
                    .can_use_count_opt = count.can_use_count_opt;
                (CnReason::UNSUPPORTED_SCAN, false)
            }
            _ => {
                h.deletion_vector_descriptor = Some(
                    starrocks_thrift::plan_nodes::TDeletionVectorDescriptor::new(
                        Some("p".into()),
                        Some("s3://fixture-bucket-1/vector".into()),
                        Some(0),
                        Some(16),
                        Some(1),
                    ),
                );
                (CnReason::UNSUPPORTED_SCAN, false)
            }
        };
        refused(translate(D2, &p, Some(&trusted)), why, invalid);
    }
    let mut p = params("I1-single", 0);
    range(&mut p, 0)
        .hdfs_scan_range
        .as_mut()
        .unwrap()
        .delete_files = Some(vec![]);
    refused(
        translate("I1-single", &p, Some(&receipt("I1-single"))),
        CnReason::MISSING_EVIDENCE,
        false,
    );
    let mut p = params(P1, 0);
    range(&mut p, 0)
        .hdfs_scan_range
        .as_mut()
        .unwrap()
        .delete_files = range(&mut valid.clone(), 0)
        .hdfs_scan_range
        .as_ref()
        .unwrap()
        .delete_files
        .clone();
    refused(
        translate(P1, &p, Some(&receipt(P1))),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
    assert!(translate(D2, &valid, Some(&trusted)).is_ok()); // captured position content, absent sidecar format
}

#[test]
fn t10_whole_x1_is_refused_even_for_a_locally_ordinary_leaf() {
    for key in ["X1-pilot-default", "P1-default"] {
        let r = receipt(key);
        for i in 0..cell(key)["wire"].as_array().unwrap().len() {
            let res = translate(key, &params(key, i), Some(&r));
            if key == "P1-default" && i == 1 {
                let sender = res.unwrap();
                assert_eq!(sender.lake_scans.len(), 1);
                assert_eq!(sender.output_stream, Some(1));
            } else if key == "P1-default" {
                refused(res, CnReason::UNSUPPORTED_TOPOLOGY, false);
            } else {
                assert!(matches!(res, Err(TranslateError::Lake { .. })));
            } // several independent reasons
        }
    }
}

fn joined_scans() -> TExecPlanFragmentParams {
    let mut p = params(P1, 0);
    let desc = p.desc_tbl.as_mut().unwrap();
    let mut tuple = desc
        .tuple_descriptors
        .iter()
        .find(|t| t.id == Some(0))
        .unwrap()
        .clone();
    tuple.id = Some(100);
    desc.tuple_descriptors.push(tuple);
    let slots = desc.slot_descriptors.as_mut().unwrap();
    let other: Vec<_> = slots
        .iter()
        .filter(|c| c.parent == Some(0))
        .cloned()
        .map(|mut c| {
            c.parent = Some(100);
            c
        })
        .collect();
    slots.extend(other);
    let plan = p.fragment.as_mut().unwrap().plan.as_mut().unwrap();
    let left = plan.nodes[0].clone();
    let mut right = left.clone();
    right.node_id = 7;
    right.row_tuples = vec![100];
    right.hdfs_scan_node.as_mut().unwrap().tuple_id = Some(100);
    let mut join = left.clone();
    join.node_type = TPlanNodeType::NESTLOOP_JOIN_NODE;
    join.node_id = 8;
    join.num_children = 2;
    join.hdfs_scan_node = None;
    join.row_tuples = vec![0, 100];
    join.nullable_tuples = vec![false, false];
    join.nestloop_join_node = Some(TNestLoopJoinNode::new(
        Some(TJoinOp::CROSS_JOIN),
        None,
        Some(vec![]),
        None,
        None,
        None,
    ));
    plan.nodes = vec![join, left, right];
    p
}

#[test]
fn lake_node_id_is_unique_even_without_assignment_or_receipt() {
    let mut p = joined_scans();
    let right = &mut p.fragment.as_mut().unwrap().plan.as_mut().unwrap().nodes[2];
    right.node_id = 0;
    right.node_type = TPlanNodeType::FILE_SCAN_NODE;
    right.hdfs_scan_node = None;
    right.file_scan_node = Some(TFileScanNode::new(100, None, None, None));
    let r = receipt(P1);
    for assigned in [true, false] {
        if !assigned {
            p.params.as_mut().unwrap().per_node_scan_ranges.clear();
        }
        for evidence in [Some(&r), None] {
            refused_at(
                translate(P1, &p, evidence),
                CnReason::INVALID_ASSIGNMENT,
                "node_id",
            );
        }
    }
}

#[test]
fn t09_two_individually_qualified_nodes_cannot_override_one_anothers_store() {
    let mut p = joined_scans();
    let maps = &mut p.params.as_mut().unwrap().per_node_scan_ranges;
    maps.insert(7, maps[&0].clone());
    let mut r = receipt(P1);
    let mut second = receipt(P1).scans.remove(0);
    second.node_id = 7;
    r.scans.push(second);
    assert_eq!(translate(P1, &p, Some(&r)).unwrap().lake_scans.len(), 2);
    let node = &mut p.fragment.as_mut().unwrap().plan.as_mut().unwrap().nodes[2];
    let props = node
        .hdfs_scan_node
        .as_mut()
        .unwrap()
        .cloud_configuration
        .as_mut()
        .unwrap()
        .cloud_properties
        .as_mut()
        .unwrap();
    let prior = props["aws.s3.endpoint"].clone();
    let new = "http://192.0.2.44:10101";
    for v in props.values_mut() {
        *v = v.replace(&prior, new);
    }
    refused(
        translate(P1, &p, Some(&r)),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
}

#[test]
fn t11_role_and_sdk_chain_are_not_static_store_settings() {
    for (key, value) in [
        ("aws.s3.iam_role_arn", "fixture-role"),
        ("aws.s3.use_aws_sdk_default_behavior", "true"),
    ] {
        let mut p = params(P1, 0);
        let h = p.fragment.as_mut().unwrap().plan.as_mut().unwrap().nodes[0]
            .hdfs_scan_node
            .as_mut()
            .unwrap();
        h.cloud_configuration
            .as_mut()
            .unwrap()
            .cloud_properties
            .as_mut()
            .unwrap()
            .insert(key.into(), value.into());
        refused(
            translate(P1, &p, Some(&receipt(P1))),
            CnReason::UNSUPPORTED_STORE,
            false,
        );
    }
    let mut p = params(P1, 0);
    let mut r = receipt(P1);
    let other = "gs://fixture-bucket-1/plain/p1.parquet";
    range(&mut p, 0).hdfs_scan_range.as_mut().unwrap().full_path = Some(other.into());
    p.desc_tbl
        .as_mut()
        .unwrap()
        .table_descriptors
        .as_mut()
        .unwrap()[0]
        .file_table
        .as_mut()
        .unwrap()
        .location = Some(other.into());
    r.scans[0].ranges[0].location = other.into();
    if let ScanSource::PlainFiles { inventory, .. } = &mut r.scans[0].source {
        inventory[0].location = other.into();
    }
    refused(
        translate(P1, &p, Some(&r)),
        CnReason::UNSUPPORTED_STORE,
        false,
    );
}

#[test]
fn t12_i0_is_fe_local_in_both_layouts_without_an_empty_cn_request() {
    for case in ["I0-pilot-default", "I0-pilot-single"] {
        let c = cell(case);
        let e = &c["evidence"];
        assert_eq!(e["explained"].as_u64(), Some(1));
        assert_eq!(e["instances"].as_u64(), Some(0));
        assert!(c["wire"].as_array().unwrap().is_empty());
        assert!(e["dumps"].as_array().unwrap().is_empty());
        assert_eq!(
            e["frontend"]["columns"],
            serde_json::json!(["id", "flag", "payload"])
        );
        assert!(e["frontend"]["rows"].as_array().unwrap().is_empty());
    }
}

#[test]
fn t14_all_fixtures_and_their_decoded_binary_payloads_are_scrubbed() {
    assert!(
        Command::new("python3")
            .arg("-B")
            .arg(fixture::directory().join("derive_fixtures.py"))
            .arg("--audit")
            .status()
            .unwrap()
            .success()
    );
}

#[test]
fn t15_ordinary_exchange_inputs_keep_base_bytes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for name in ["gather", "leaf", "merge"] {
        let bytes = fs::read(root.join(format!("2cn-files-group-by/{name}.bin"))).unwrap();
        let p = TExecPlanFragmentParams::read_from_in_protocol(&mut TBinaryInputProtocol::new(
            bytes.as_slice(),
            true,
        ))
        .unwrap();
        let slots = p
            .desc_tbl
            .as_ref()
            .and_then(|t| t.slot_descriptors.as_deref())
            .unwrap_or_default();
        let inputs: Vec<_> = p
            .fragment
            .as_ref()
            .unwrap()
            .plan
            .as_ref()
            .unwrap()
            .nodes
            .iter()
            .filter(|n| n.node_type == TPlanNodeType::EXCHANGE_NODE)
            .map(|n| {
                let tuples = &n.exchange_node.as_ref().unwrap().input_row_tuples;
                let width = slots
                    .iter()
                    .filter(|s| {
                        s.is_materialized != Some(false)
                            && s.parent.is_some_and(|v| tuples.contains(&v))
                    })
                    .count();
                ExchangeInput {
                    node_id: n.node_id,
                    stream_view: format!("sirius_stream_{}", n.node_id),
                    names: (0..width).map(|i| format!("c{i}")).collect(),
                }
            })
            .collect();
        let got = PlanTranslator::new()
            .translate_fragment_with_exchange_inputs(&p, &inputs)
            .unwrap();
        let reference = fs::read(root.join(format!("lake/reference/{name}.substrait")))
            .expect("record independent lower-base bytes before stage G");
        assert_eq!(got.to_substrait_bytes(), reference);
        if name != "merge" {
            let mut evidence = receipt("P1-default");
            let exec = p.params.as_ref().unwrap();
            evidence.attempt.query_hi = exec.query_id.hi;
            evidence.attempt.query_lo = exec.query_id.lo;
            let role = if name == "gather" {
                MemberRole::Root
            } else {
                MemberRole::Sender
            };
            let member = evidence
                .members
                .iter_mut()
                .find(|m| m.role == role)
                .unwrap();
            member.instance = (exec.fragment_instance_id.hi, exec.fragment_instance_id.lo);
            evidence.scans.clear();
            let bind = |r: &AssignmentReceipt| {
                PlanTranslator::new().translate_fragment_with_exchange_inputs_and_receipt(
                    &p,
                    &inputs,
                    &host(),
                    &r.attempt,
                    Some(r),
                )
            };
            assert_eq!(evidence.members.len(), 2);
            refused_at(bind(&evidence), CnReason::MISSING_EVIDENCE, "receipt.scans");
            if name == "gather" {
                evidence.members.retain(|m| m.role == MemberRole::Root);
                let standalone = bind(&evidence).unwrap();
                assert!(standalone.lake_scans.is_empty());
                assert_eq!(standalone.to_substrait_bytes(), reference);
            }
        }
    }
}

#[test]
fn t16_merge_disjoint_maps_but_not_duplicate_and_never_lower_unknown_table_to_named_read() {
    let mut p = params(D2, 0);
    let r = receipt(D2);
    let ex = p.params.as_mut().unwrap();
    let rest = ex.per_node_scan_ranges.get_mut(&0).unwrap().split_off(13);
    ex.node_to_per_driver_seq_scan_ranges =
        Some(BTreeMap::from([(0, BTreeMap::from([(3, rest)]))]));
    let t = translate(D2, &p, Some(&r)).unwrap();
    for (driver, start, end) in [(None, 0, 13), (Some(3), 13, 28)] {
        let got: Vec<_> = t
            .raw_ranges
            .iter()
            .filter(|v| v.node_id == 0 && v.driver == driver)
            .collect();
        assert_eq!(got.len(), end - start);
        for (i, v) in got.iter().enumerate() {
            let e = &cell(D2)["evidence"]["scans"][0]["ranges"][start + i];
            assert!(matches!(
                (&v.map, driver),
                (RangeMap::PerNode, None) | (RangeMap::PerDriverSequence, Some(3))
            ));
            assert_eq!(v.index, i);
            assert_eq!(
                (v.offset, v.length),
                (e[1].as_i64().unwrap(), e[2].as_i64().unwrap())
            );
        }
    }
    let ex = p.params.as_mut().unwrap();
    let duplicate = ex.per_node_scan_ranges[&0][0].clone();
    ex.node_to_per_driver_seq_scan_ranges
        .as_mut()
        .unwrap()
        .get_mut(&0)
        .unwrap()
        .get_mut(&3)
        .unwrap()
        .push(duplicate);
    refused(
        translate(D2, &p, Some(&r)),
        CnReason::INVALID_ASSIGNMENT,
        true,
    );
    let mut p = params(P1, 0);
    p.desc_tbl
        .as_mut()
        .unwrap()
        .table_descriptors
        .as_mut()
        .unwrap()[0]
        .table_type = TTableType(999);
    assert!(matches!(
        translate(P1, &p, Some(&receipt(P1))),
        Err(TranslateError::Lake { .. })
    ));
}

#[test]
fn c6_p7_count_root_admits_checked_bigint_ifnull_and_refuses_other_signatures() {
    use starrocks_thrift::exprs::TExprNodeType;
    use starrocks_thrift::types::{
        TPrimitiveType, TScalarType, TTypeDesc, TTypeNode, TTypeNodeType,
    };
    use substrait::proto::extensions::simple_extension_declaration::MappingType;
    use substrait::proto::r#type;

    let name = "P7-count-pilot-default";
    let bytes = fs::read(fixture::directory().join(format!("{name}-0.bin"))).unwrap();
    let base = TExecPlanFragmentParams::read_from_in_protocol(&mut TBinaryInputProtocol::new(
        bytes.as_slice(),
        true,
    ))
    .unwrap();
    let r = receipt(name);
    let inputs = [ExchangeInput {
        node_id: 2,
        stream_view: "sirius_stream_2".to_string(),
        names: vec!["c0".to_string()],
    }];
    let run = |p: &TExecPlanFragmentParams| {
        PlanTranslator::new().translate_fragment_with_exchange_inputs_and_receipt(
            p,
            &inputs,
            &host(),
            &r.attempt,
            Some(&r),
        )
    };
    let scalar_ty = |prim: TPrimitiveType, prec: Option<i32>, scale: Option<i32>| {
        TTypeDesc::new(Some(vec![TTypeNode::new(
            TTypeNodeType::SCALAR,
            Some(TScalarType::new(prim, None, prec, scale)),
            None,
            None,
        )]))
    };
    let int32_ty = scalar_ty(TPrimitiveType::INT, None, None);
    let dec_ty = scalar_ty(TPrimitiveType::DECIMAL128, Some(18), Some(2));
    fn ifnull_expr(p: &mut TExecPlanFragmentParams) -> &mut starrocks_thrift::exprs::TExpr {
        p.fragment
            .as_mut()
            .unwrap()
            .plan
            .as_mut()
            .unwrap()
            .nodes
            .iter_mut()
            .find(|n| n.node_id == 4)
            .unwrap()
            .project_node
            .as_mut()
            .unwrap()
            .slot_map
            .as_mut()
            .unwrap()
            .get_mut(&4)
            .unwrap()
    }

    // Arity 1 refusal.
    let refused_ifnull = |result: Result<TranslatedPlan, TranslateError>, label: &str| match result
    {
        Err(TranslateError::UnsupportedExpression {
            node_type: TExprNodeType::FUNCTION_CALL,
            ..
        }) => {}
        Err(TranslateError::MalformedPlan(msg))
            if msg.contains("ifnull") || msg.contains("FUNCTION_CALL") => {}
        Err(TranslateError::MissingField {
            context: "FUNCTION_CALL" | "TFunction",
            ..
        }) => {}
        other => {
            panic!("expected FUNCTION_CALL/ifnull expression rejection for {label}, got {other:?}")
        }
    };
    {
        let mut bad = base.clone();
        let expr = ifnull_expr(&mut bad);
        expr.nodes[0].num_children = 1;
        expr.nodes[0].fn_.as_mut().unwrap().arg_types.truncate(1);
        expr.nodes.truncate(2);
        refused_ifnull(run(&bad), "1-arg ifnull");
    }
    // Arity 3 refusal.
    {
        let mut bad = base.clone();
        let expr = ifnull_expr(&mut bad);
        expr.nodes[0].num_children = 3;
        let extra_arg = expr.nodes[0].fn_.as_ref().unwrap().arg_types[1].clone();
        expr.nodes[0]
            .fn_
            .as_mut()
            .unwrap()
            .arg_types
            .push(extra_arg);
        let extra_child = expr.nodes[2].clone();
        expr.nodes.push(extra_child);
        refused_ifnull(run(&bad), "3-arg ifnull");
    }
    // DECIMAL signature refusal (all surrounding slots/agg consistent so ifnull itself decides).
    {
        let mut bad = base.clone();
        for slot in bad
            .desc_tbl
            .as_mut()
            .unwrap()
            .slot_descriptors
            .as_mut()
            .unwrap()
        {
            if matches!(slot.parent, Some(2..=4)) {
                slot.slot_type = Some(dec_ty.clone());
            }
        }
        bad.fragment
            .as_mut()
            .unwrap()
            .output_exprs
            .as_mut()
            .unwrap()[0]
            .nodes[0]
            .type_ = dec_ty.clone();
        let agg = bad
            .fragment
            .as_mut()
            .unwrap()
            .plan
            .as_mut()
            .unwrap()
            .nodes
            .iter_mut()
            .find(|n| n.node_id == 3)
            .unwrap()
            .agg_node
            .as_mut()
            .unwrap();
        agg.aggregate_functions[0].nodes[0].type_ = dec_ty.clone();
        agg.aggregate_functions[0].nodes[1].type_ = dec_ty.clone();
        let agg_fn = agg.aggregate_functions[0].nodes[0].fn_.as_mut().unwrap();
        agg_fn.arg_types = vec![dec_ty.clone()];
        agg_fn.ret_type = dec_ty.clone();
        let expr = ifnull_expr(&mut bad);
        expr.nodes[0].type_ = dec_ty.clone();
        expr.nodes[1].type_ = dec_ty.clone();
        expr.nodes[2].node_type = TExprNodeType::NULL_LITERAL;
        expr.nodes[2].int_literal = None;
        expr.nodes[2].type_ = dec_ty.clone();
        let f = expr.nodes[0].fn_.as_mut().unwrap();
        f.arg_types = vec![dec_ty.clone(), dec_ty.clone()];
        f.ret_type = dec_ty;
        refused_ifnull(run(&bad), "DECIMAL ifnull");
    }
    // Inconsistent metadata / fid / varargs / child-vs-declared-signature refusals.
    for kind in 0..7 {
        let mut bad = base.clone();
        if kind == 6 {
            for slot in bad
                .desc_tbl
                .as_mut()
                .unwrap()
                .slot_descriptors
                .as_mut()
                .unwrap()
            {
                if slot.parent == Some(4) {
                    slot.slot_type = Some(int32_ty.clone());
                }
            }
            bad.fragment
                .as_mut()
                .unwrap()
                .output_exprs
                .as_mut()
                .unwrap()[0]
                .nodes[0]
                .type_ = int32_ty.clone();
        }
        let expr = ifnull_expr(&mut bad);
        match kind {
            0 => expr.nodes[0].fn_.as_mut().unwrap().fid = None,
            1 => expr.nodes[0].fn_.as_mut().unwrap().fid = Some(70205),
            2 => expr.nodes[0].fn_.as_mut().unwrap().has_var_args = true,
            3 => expr.nodes[0].fn_.as_mut().unwrap().arg_types[0] = int32_ty.clone(),
            4 => expr.nodes[2].type_ = int32_ty.clone(),
            5 => expr.nodes[0].fn_.as_mut().unwrap().ret_type = int32_ty.clone(),
            _ => expr.nodes[0].type_ = int32_ty.clone(),
        }
        refused_ifnull(run(&bad), &format!("metadata variant {kind}"));
    }

    // Admitted representation: Cast(coalesce($0, 0_i64), i64, ThrowException) under URN_COMPARISON,
    // with one copy of each child and no IfThen rewrite.
    let got = run(&base).expect("qualified P7-count root must translate");
    let Some(plan_rel::RelType::Root(plan_root)) = &got.plan.relations[0].rel_type else {
        panic!("missing plan root");
    };
    let mut cur = plan_root.input.as_ref().unwrap();
    let project_expr = loop {
        match cur.rel_type.as_ref().unwrap() {
            rel::RelType::Project(p) => {
                let next = p.input.as_deref().unwrap();
                if matches!(next.rel_type.as_ref().unwrap(), rel::RelType::Aggregate(_)) {
                    assert_eq!(p.expressions.len(), 1);
                    break &p.expressions[0];
                }
                cur = next;
            }
            other => panic!("unexpected relation above merge aggregate: {other:?}"),
        }
    };

    fn count_nodes(e: &Expression) -> (usize, usize, usize) {
        match e.rex_type.as_ref().unwrap() {
            expression::RexType::Selection(_) => (1, 0, 0),
            expression::RexType::Literal(_) => (0, 1, 0),
            expression::RexType::IfThen(it) => {
                let mut total = (0, 0, 1);
                for clause in &it.ifs {
                    for sub in [clause.r#if.as_ref(), clause.then.as_ref()]
                        .into_iter()
                        .flatten()
                    {
                        let c = count_nodes(sub);
                        total = (total.0 + c.0, total.1 + c.1, total.2 + c.2);
                    }
                }
                if let Some(el) = it.r#else.as_deref() {
                    let c = count_nodes(el);
                    total = (total.0 + c.0, total.1 + c.1, total.2 + c.2);
                }
                total
            }
            expression::RexType::Cast(c) => count_nodes(c.input.as_deref().unwrap()),
            expression::RexType::ScalarFunction(f) => {
                let mut total = (0, 0, 0);
                for arg in &f.arguments {
                    if let Some(function_argument::ArgType::Value(v)) = &arg.arg_type {
                        let c = count_nodes(v);
                        total = (total.0 + c.0, total.1 + c.1, total.2 + c.2);
                    }
                }
                total
            }
            other => panic!("unexpected expression node in lowered ifnull: {other:?}"),
        }
    }
    assert_eq!(
        count_nodes(project_expr),
        (1, 1, 0),
        "lowered ifnull must contain each child once and no IfThen"
    );

    let Some(expression::RexType::Cast(cast)) = project_expr.rex_type.as_ref() else {
        panic!("expected outer checked i64 Cast, got {project_expr:?}");
    };
    assert_eq!(
        cast.failure_behavior,
        expression::cast::FailureBehavior::ThrowException as i32
    );
    assert!(matches!(
        cast.r#type.as_ref().and_then(|t| t.kind.as_ref()),
        Some(r#type::Kind::I64(_))
    ));
    let Some(expression::RexType::ScalarFunction(coalesce)) =
        cast.input.as_deref().and_then(|e| e.rex_type.as_ref())
    else {
        panic!(
            "expected inner ScalarFunction coalesce, got {:?}",
            cast.input
        );
    };
    let ext = got
        .plan
        .extensions
        .iter()
        .find_map(|d| match d.mapping_type.as_ref()? {
            MappingType::ExtensionFunction(f)
                if f.function_anchor == coalesce.function_reference =>
            {
                Some(f)
            }
            _ => None,
        })
        .expect("missing extension function declaration for coalesce");
    let urn = got
        .plan
        .extension_urns
        .iter()
        .find(|u| u.extension_urn_anchor == ext.extension_urn_reference)
        .expect("missing extension URN for coalesce");
    assert_eq!(urn.urn, URN_COMPARISON);
    assert_eq!(ext.name.split(':').next(), Some("coalesce"));
    assert_eq!(coalesce.arguments.len(), 2);
    assert_eq!(
        predicate(&got.plan, cast.input.as_deref().unwrap()),
        "coalesce($0,0)"
    );
}

fn d2_exchange_inputs(p: &TExecPlanFragmentParams) -> Vec<ExchangeInput> {
    let slots = p
        .desc_tbl
        .as_ref()
        .and_then(|d| d.slot_descriptors.as_deref())
        .unwrap_or_default();
    p.fragment
        .as_ref()
        .unwrap()
        .plan
        .as_ref()
        .unwrap()
        .nodes
        .iter()
        .filter(|n| n.node_type == TPlanNodeType::EXCHANGE_NODE)
        .map(|n| {
            let tuples = &n.exchange_node.as_ref().unwrap().input_row_tuples;
            let width = slots
                .iter()
                .filter(|s| {
                    s.is_materialized != Some(false)
                        && s.parent.is_some_and(|parent| tuples.contains(&parent))
                })
                .count();
            ExchangeInput {
                node_id: n.node_id,
                stream_view: format!("sirius_stream_{}", n.node_id),
                names: (0..width).map(|i| format!("c{i}")).collect(),
            }
        })
        .collect()
}

fn d2_scalar_type(
    prim: starrocks_thrift::types::TPrimitiveType,
) -> starrocks_thrift::types::TTypeDesc {
    use starrocks_thrift::types::{TScalarType, TTypeDesc, TTypeNode, TTypeNodeType};
    TTypeDesc::new(Some(vec![TTypeNode::new(
        TTypeNodeType::SCALAR,
        Some(TScalarType::new(prim, None, None, None)),
        None,
        None,
    )]))
}

fn d2_add_disjoint_slot(
    p: &mut TExecPlanFragmentParams,
    ty: starrocks_thrift::types::TTypeDesc,
) -> (i32, i32) {
    use starrocks_thrift::descriptors::{TSlotDescriptor, TTupleDescriptor};
    let desc = p.desc_tbl.as_mut().unwrap();
    let foreign_tuple = desc
        .tuple_descriptors
        .iter()
        .filter_map(|t| t.id)
        .max()
        .unwrap()
        + 1;
    let table_id = desc.tuple_descriptors[0].table_id;
    desc.tuple_descriptors.push(TTupleDescriptor::new(
        Some(foreign_tuple),
        Some(-1),
        Some(-1),
        table_id,
        Some(-1),
    ));
    let reused_slot = desc.slot_descriptors.as_ref().unwrap()[0].id.unwrap();
    let slot = TSlotDescriptor::new(
        Some(reused_slot),
        Some(foreign_tuple),
        Some(ty),
        Some(-1),
        Some(-1),
        Some(-1),
        Some(-1),
        Some("___count___".to_string()),
        None,
        Some(true),
        Some(false),
        Some(true),
        Some(-1),
        None,
    );
    desc.slot_descriptors.as_mut().unwrap().insert(0, slot);
    (foreign_tuple, reused_slot)
}

#[test]
fn d2_scope_equivalence() {
    use starrocks_thrift::types::{TPrimitiveType, TTypeNodeType};
    use std::collections::BTreeSet;

    let pair = "P1-default";
    let clean_req = params(pair, 0);
    let r = receipt(pair);
    let inputs = d2_exchange_inputs(&clean_req);
    assert_eq!(inputs.len(), 1);
    assert_eq!((inputs[0].node_id, inputs[0].names.len()), (1, 3));

    let clean = PlanTranslator::new()
        .translate_fragment_with_exchange_inputs_and_receipt(
            &clean_req,
            &inputs,
            &host(),
            &r.attempt,
            Some(&r),
        )
        .expect("clean P1-default receiver control must translate");

    let mut clone_req = clean_req.clone();
    let (foreign_tuple, reused_slot) =
        d2_add_disjoint_slot(&mut clone_req, d2_scalar_type(TPrimitiveType::NULL_TYPE));
    assert_ne!(foreign_tuple, 0);
    assert_eq!(reused_slot, 1);

    // Exercise Some(empty) on inert optional collections.
    {
        let frag = clone_req.fragment.as_mut().unwrap();
        frag.partition.partition_exprs = Some(vec![]);
        frag.partition.partition_infos = Some(vec![]);
        frag.query_global_dicts = Some(vec![]);
        frag.load_global_dicts = Some(vec![]);
        frag.query_global_dict_exprs = Some(BTreeMap::new());
        let node = &mut frag.plan.as_mut().unwrap().nodes[0];
        node.conjuncts = Some(vec![]);
        node.probe_runtime_filters = Some(vec![]);
        node.filter_null_value_columns = Some(vec![]);
        node.local_rf_waiting_set = Some(BTreeSet::new());
        clone_req
            .params
            .as_mut()
            .unwrap()
            .node_to_per_driver_seq_scan_ranges = Some(BTreeMap::new());
    }

    assert!(matches!(
        PlanTranslator::new().translate_fragment_with_exchange_inputs(&clone_req, &inputs),
        Err(TranslateError::UnsupportedType {
            primitive: Some(TPrimitiveType::NULL_TYPE),
            node_type: Some(TTypeNodeType::SCALAR),
            ..
        })
    ));

    let scoped = PlanTranslator::new()
        .translate_fragment_with_exchange_inputs_and_receipt(
            &clone_req,
            &inputs,
            &host(),
            &r.attempt,
            Some(&r),
        )
        .expect("qualified scanless receiver with disjoint unused NULL_TYPE tuple must translate");

    assert_eq!(scoped.to_substrait_bytes(), clean.to_substrait_bytes());
    assert_eq!(scoped.output_names, clean.output_names);
    assert_eq!(scoped.stream_inputs, clean.stream_inputs);
    assert!(scoped.lake_scans.is_empty());
}

#[test]
fn d2_scope_refusals() {
    use starrocks_thrift::descriptors::{TSlotDescriptor, TTupleDescriptor};
    use starrocks_thrift::plan_nodes::TPlanNodeCommon;
    use starrocks_thrift::types::{
        TPrimitiveType, TScalarType, TTypeDesc, TTypeNode, TTypeNodeType,
    };

    let pair = "P1-default";
    let clean_req = params(pair, 0);
    let r = receipt(pair);
    let mut base_disjoint = clean_req.clone();
    let (foreign_tuple, reused_slot) = d2_add_disjoint_slot(
        &mut base_disjoint,
        d2_scalar_type(TPrimitiveType::NULL_TYPE),
    );

    let check_matches_strict = |bad: &TExecPlanFragmentParams, label: &str| {
        let inputs = d2_exchange_inputs(bad);
        let Err(strict_err) =
            PlanTranslator::new().translate_fragment_with_exchange_inputs(bad, &inputs)
        else {
            panic!("strict twin unexpectedly succeeded for {label}");
        };
        assert!(
            matches!(
                strict_err,
                TranslateError::UnsupportedType { .. }
                    | TranslateError::MissingField { .. }
                    | TranslateError::Descriptor(_)
                    | TranslateError::MalformedPlan(_)
            ),
            "unexpected strict error variant for {label}: {strict_err:?}"
        );
        let Err(got_err) = PlanTranslator::new()
            .translate_fragment_with_exchange_inputs_and_receipt(
                bad,
                &inputs,
                &host(),
                &r.attempt,
                Some(&r),
            )
        else {
            panic!("scoped call unexpectedly admitted {label}");
        };
        assert_eq!(got_err, strict_err, "mismatch with strict twin for {label}");
    };

    // 1. Null's tuple used via row_tuples / exchange input_row_tuples.
    {
        let mut bad = base_disjoint.clone();
        let node = &mut bad.fragment.as_mut().unwrap().plan.as_mut().unwrap().nodes[0];
        node.row_tuples.push(foreign_tuple);
        node.nullable_tuples.push(false);
        node.exchange_node
            .as_mut()
            .unwrap()
            .input_row_tuples
            .push(foreign_tuple);
        check_matches_strict(&bad, "foreign null tuple in row/input tuples");
    }

    // 2. Null's tuple used ONLY via an expression TSlotRef (row/input tuples remain [0]).
    {
        let mut bad = base_disjoint.clone();
        let sr = bad
            .fragment
            .as_mut()
            .unwrap()
            .output_exprs
            .as_mut()
            .unwrap()[0]
            .nodes[0]
            .slot_ref
            .as_mut()
            .unwrap();
        sr.tuple_id = foreign_tuple;
        sr.slot_id = reused_slot;
        check_matches_strict(&bad, "foreign null tuple referenced only by TSlotRef");
    }

    // 3. Unprojected materialized NULL_TYPE slot inside a used tuple (tuple 0).
    {
        let mut bad = clean_req.clone();
        let pruned = TSlotDescriptor::new(
            Some(99),
            Some(0),
            Some(d2_scalar_type(TPrimitiveType::NULL_TYPE)),
            Some(-1),
            Some(-1),
            Some(-1),
            Some(-1),
            Some("pruned_null".to_string()),
            None,
            Some(true),
            Some(false),
            Some(true),
            Some(-1),
            None,
        );
        bad.desc_tbl
            .as_mut()
            .unwrap()
            .slot_descriptors
            .as_mut()
            .unwrap()
            .insert(0, pruned);
        check_matches_strict(&bad, "unprojected materialized null slot in used tuple");
    }

    // 4. Missing type / ID / parent / missing parent tuple on a later foreign entry (triggering null kept first),
    // and as the first foreign entry without a preceding null.
    let make_extra_slot = |id: Option<i32>, parent: Option<i32>, ty: Option<TTypeDesc>| {
        TSlotDescriptor::new(
            id,
            parent,
            ty,
            Some(-1),
            Some(-1),
            Some(-1),
            Some(-1),
            Some("extra".to_string()),
            None,
            Some(true),
            Some(false),
            Some(true),
            Some(-1),
            None,
        )
    };
    let bigint = d2_scalar_type(TPrimitiveType::BIGINT);
    for (label, id, parent, ty) in [
        ("missing slotType", Some(50), Some(foreign_tuple), None),
        (
            "missing slot id",
            None,
            Some(foreign_tuple),
            Some(bigint.clone()),
        ),
        ("missing slot parent", Some(50), None, Some(bigint.clone())),
        (
            "missing parent tuple",
            Some(50),
            Some(9999),
            Some(bigint.clone()),
        ),
    ] {
        let mut after_null = base_disjoint.clone();
        after_null
            .desc_tbl
            .as_mut()
            .unwrap()
            .slot_descriptors
            .as_mut()
            .unwrap()
            .push(make_extra_slot(id, parent, ty.clone()));
        check_matches_strict(&after_null, &format!("{label} after triggering null"));

        let mut direct = clean_req.clone();
        d2_add_disjoint_slot(&mut direct, bigint.clone());
        direct
            .desc_tbl
            .as_mut()
            .unwrap()
            .slot_descriptors
            .as_mut()
            .unwrap()[0] = make_extra_slot(id, parent, ty);
        check_matches_strict(&direct, &format!("{label} direct"));
    }

    // 5. Unsupported non-NULL types (LARGEINT, HLL, DECIMAL256) both direct and after triggering null.
    for prim in [
        TPrimitiveType::LARGEINT,
        TPrimitiveType::HLL,
        TPrimitiveType::DECIMAL256,
    ] {
        let mut direct = clean_req.clone();
        d2_add_disjoint_slot(&mut direct, d2_scalar_type(prim));
        check_matches_strict(&direct, &format!("direct non-null {prim:?}"));

        let mut after_null = base_disjoint.clone();
        after_null
            .desc_tbl
            .as_mut()
            .unwrap()
            .slot_descriptors
            .as_mut()
            .unwrap()
            .push(make_extra_slot(
                Some(51),
                Some(foreign_tuple),
                Some(d2_scalar_type(prim)),
            ));
        check_matches_strict(&after_null, &format!("later non-null {prim:?} after null"));
    }

    // 6. Duplicate tuple ID and duplicate (parent, slot) key (with triggering null kept first).
    {
        let mut dup_tuple = base_disjoint.clone();
        dup_tuple
            .desc_tbl
            .as_mut()
            .unwrap()
            .tuple_descriptors
            .push(TTupleDescriptor::new(
                Some(foreign_tuple),
                Some(-1),
                Some(-1),
                None,
                Some(-1),
            ));
        check_matches_strict(&dup_tuple, "duplicate foreign tuple ID");

        let mut dup_foreign_slot = base_disjoint.clone();
        dup_foreign_slot
            .desc_tbl
            .as_mut()
            .unwrap()
            .slot_descriptors
            .as_mut()
            .unwrap()
            .push(make_extra_slot(
                Some(reused_slot),
                Some(foreign_tuple),
                Some(bigint.clone()),
            ));
        check_matches_strict(&dup_foreign_slot, "duplicate foreign (parent, slot)");

        let mut dup_used_slot = base_disjoint.clone();
        dup_used_slot
            .desc_tbl
            .as_mut()
            .unwrap()
            .slot_descriptors
            .as_mut()
            .unwrap()
            .push(make_extra_slot(Some(1), Some(0), Some(bigint)));
        check_matches_strict(&dup_used_slot, "duplicate used (parent, slot)");
    }

    // 7. Malformed multi-node or struct_fields NULL_TYPE descriptors (direct and after valid triggering null).
    let two_node_null = TTypeDesc::new(Some(vec![
        TTypeNode::new(
            TTypeNodeType::SCALAR,
            Some(TScalarType::new(
                TPrimitiveType::NULL_TYPE,
                None,
                None,
                None,
            )),
            None,
            None,
        ),
        TTypeNode::new(
            TTypeNodeType::SCALAR,
            Some(TScalarType::new(TPrimitiveType::BIGINT, None, None, None)),
            None,
            None,
        ),
    ]));
    let struct_fields_null = TTypeDesc::new(Some(vec![TTypeNode::new(
        TTypeNodeType::SCALAR,
        Some(TScalarType::new(
            TPrimitiveType::NULL_TYPE,
            None,
            None,
            None,
        )),
        Some(vec![]),
        None,
    )]));
    for (label, bad_ty) in [
        ("two-node NULL_TYPE", two_node_null),
        ("struct_fields NULL_TYPE", struct_fields_null),
    ] {
        let mut direct = clean_req.clone();
        d2_add_disjoint_slot(&mut direct, bad_ty.clone());
        check_matches_strict(&direct, &format!("{label} direct"));

        let mut after_null = base_disjoint.clone();
        after_null
            .desc_tbl
            .as_mut()
            .unwrap()
            .slot_descriptors
            .as_mut()
            .unwrap()
            .push(make_extra_slot(Some(52), Some(foreign_tuple), Some(bad_ty)));
        check_matches_strict(&after_null, &format!("{label} after triggering null"));
    }

    // 8. Nonempty unaccounted-for optional payloads on node / fragment.
    {
        let mut bad_filter_cols = base_disjoint.clone();
        bad_filter_cols
            .fragment
            .as_mut()
            .unwrap()
            .plan
            .as_mut()
            .unwrap()
            .nodes[0]
            .filter_null_value_columns = Some(vec![1]);
        check_matches_strict(&bad_filter_cols, "nonempty filter_null_value_columns");

        let sample_expr = base_disjoint
            .fragment
            .as_ref()
            .unwrap()
            .output_exprs
            .as_ref()
            .unwrap()[0]
            .clone();
        let mut bad_heavy = base_disjoint.clone();
        bad_heavy
            .fragment
            .as_mut()
            .unwrap()
            .plan
            .as_mut()
            .unwrap()
            .nodes[0]
            .common = Some(TPlanNodeCommon::new(Some(BTreeMap::from([(
            1,
            sample_expr.clone(),
        )]))));
        check_matches_strict(&bad_heavy, "nonempty node.common.heavy_exprs");

        let mut bad_dict = base_disjoint;
        bad_dict.fragment.as_mut().unwrap().query_global_dict_exprs =
            Some(BTreeMap::from([(1, sample_expr)]));
        check_matches_strict(&bad_dict, "nonempty query_global_dict_exprs");
    }
}

#[test]
fn d2_qualification_precedence() {
    use starrocks_thrift::plan_nodes::TSortInfo;
    use starrocks_thrift::types::{TPrimitiveType, TTypeNodeType};

    let pair = "P1-default";
    let mut disjoint_root = params(pair, 0);
    d2_add_disjoint_slot(
        &mut disjoint_root,
        d2_scalar_type(TPrimitiveType::NULL_TYPE),
    );
    let r = receipt(pair);
    let inputs = d2_exchange_inputs(&disjoint_root);

    // 1. No receipt and no lake range -> strict UnsupportedType.
    assert!(matches!(
        PlanTranslator::new().translate_fragment_with_exchange_inputs_and_receipt(
            &disjoint_root,
            &inputs,
            &host(),
            &r.attempt,
            None,
        ),
        Err(TranslateError::UnsupportedType {
            primitive: Some(TPrimitiveType::NULL_TYPE),
            node_type: Some(TTypeNodeType::SCALAR),
            ..
        })
    ));

    // 2. Single-member empty-scans ordinary pass-through -> strict UnsupportedType.
    {
        let mut single = r.clone();
        single.members.retain(|m| m.role == MemberRole::Root);
        single.scans.clear();
        assert_eq!(single.members.len(), 1);
        assert!(matches!(
            PlanTranslator::new().translate_fragment_with_exchange_inputs_and_receipt(
                &disjoint_root,
                &inputs,
                &host(),
                &single.attempt,
                Some(&single),
            ),
            Err(TranslateError::UnsupportedType {
                primitive: Some(TPrimitiveType::NULL_TYPE),
                node_type: Some(TTypeNodeType::SCALAR),
                ..
            })
        ));
    }

    // 3. Receipt present + unbound exchange -> Lake / UNSUPPORTED_TOPOLOGY / 2.
    refused(
        PlanTranslator::new().translate_fragment_with_receipt(
            &disjoint_root,
            &host(),
            &r.attempt,
            Some(&r),
        ),
        CnReason::UNSUPPORTED_TOPOLOGY,
        false,
    );

    // 4. Receipt present + merging exchange -> Lake / UNSUPPORTED_TOPOLOGY / 2.
    {
        let mut merging = disjoint_root.clone();
        merging
            .fragment
            .as_mut()
            .unwrap()
            .plan
            .as_mut()
            .unwrap()
            .nodes[0]
            .exchange_node
            .as_mut()
            .unwrap()
            .sort_info = Some(TSortInfo::new(vec![], vec![], vec![], None));
        refused(
            PlanTranslator::new().translate_fragment_with_exchange_inputs_and_receipt(
                &merging,
                &inputs,
                &host(),
                &r.attempt,
                Some(&r),
            ),
            CnReason::UNSUPPORTED_TOPOLOGY,
            false,
        );
    }

    // 5a. Contradictory assignment with receipt -> Lake / INVALID_ASSIGNMENT / 1.
    {
        let mut contradictory = disjoint_root.clone();
        contradictory
            .params
            .as_mut()
            .unwrap()
            .per_exch_num_senders
            .insert(1, 2);
        refused(
            PlanTranslator::new().translate_fragment_with_exchange_inputs_and_receipt(
                &contradictory,
                &inputs,
                &host(),
                &r.attempt,
                Some(&r),
            ),
            CnReason::INVALID_ASSIGNMENT,
            true,
        );
    }

    // 5b. Unexpected HDFS range WITHOUT a receipt -> Lake / INVALID_ASSIGNMENT / 1.
    {
        let mut unexpected_range = disjoint_root.clone();
        let sender_ranges = params(pair, 1)
            .params
            .unwrap()
            .per_node_scan_ranges
            .remove(&0)
            .unwrap();
        unexpected_range
            .params
            .as_mut()
            .unwrap()
            .per_node_scan_ranges
            .insert(1, sender_ranges);
        refused(
            PlanTranslator::new().translate_fragment_with_exchange_inputs_and_receipt(
                &unexpected_range,
                &inputs,
                &host(),
                &r.attempt,
                None,
            ),
            CnReason::INVALID_ASSIGNMENT,
            true,
        );
    }

    // 6. Empty scan evidence for two members -> Lake / MISSING_EVIDENCE / 2.
    {
        let mut empty_scans = r.clone();
        empty_scans.scans.clear();
        assert_eq!(empty_scans.members.len(), 2);
        refused(
            PlanTranslator::new().translate_fragment_with_exchange_inputs_and_receipt(
                &disjoint_root,
                &inputs,
                &host(),
                &empty_scans.attempt,
                Some(&empty_scans),
            ),
            CnReason::MISSING_EVIDENCE,
            false,
        );
    }

    // 7. Inline scanning sender with the null descriptor -> Lake / UNSUPPORTED_SCAN / 2.
    {
        let mut sender = params(pair, 1);
        d2_add_disjoint_slot(&mut sender, d2_scalar_type(TPrimitiveType::NULL_TYPE));
        refused(
            PlanTranslator::new().translate_fragment_with_receipt(
                &sender,
                &host(),
                &r.attempt,
                Some(&r),
            ),
            CnReason::UNSUPPORTED_SCAN,
            false,
        );
    }
}
