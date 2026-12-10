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
            if key == "P1-default" {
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
