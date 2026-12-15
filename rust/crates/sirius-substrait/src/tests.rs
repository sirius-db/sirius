use super::{Error, SubstraitConsumer};
use prost::Message;
use sirius_plan_builder::{DataType, PlanNodeKind};
use substrait::proto as p;

fn scan_schema() -> p::NamedStruct {
    p::NamedStruct {
        names: vec!["id".into()],
        r#struct: Some(p::r#type::Struct {
            types: vec![p::Type {
                kind: Some(p::r#type::Kind::I64(p::r#type::I64 {
                    nullability: p::r#type::Nullability::Nullable as i32,
                    ..Default::default()
                })),
            }],
            nullability: p::r#type::Nullability::Required as i32,
            ..Default::default()
        }),
    }
}

fn scan() -> p::Rel {
    use p::read_rel::local_files::file_or_files::{FileFormat, PathType};
    p::Rel {
        rel_type: Some(p::rel::RelType::Read(Box::new(p::ReadRel {
            base_schema: Some(scan_schema()),
            read_type: Some(p::read_rel::ReadType::LocalFiles(p::read_rel::LocalFiles {
                items: vec![p::read_rel::local_files::FileOrFiles {
                    path_type: Some(PathType::UriFile(
                        "file:///does-not-exist/sirius%20orders.parquet".into(),
                    )),
                    file_format: Some(FileFormat::Parquet(Default::default())),
                    ..Default::default()
                }],
                ..Default::default()
            })),
            ..Default::default()
        }))),
    }
}

fn column(index: i32) -> p::Expression {
    use p::expression::{field_reference, reference_segment};
    p::Expression {
        rex_type: Some(p::expression::RexType::Selection(Box::new(
            p::expression::FieldReference {
                reference_type: Some(field_reference::ReferenceType::DirectReference(
                    p::expression::ReferenceSegment {
                        reference_type: Some(reference_segment::ReferenceType::StructField(
                            Box::new(reference_segment::StructField {
                                field: index,
                                child: None,
                            }),
                        )),
                    },
                )),
                root_type: Some(field_reference::RootType::RootReference(Default::default())),
            },
        ))),
    }
}

fn literal(value: i64) -> p::Expression {
    p::Expression {
        rex_type: Some(p::expression::RexType::Literal(p::expression::Literal {
            literal_type: Some(p::expression::literal::LiteralType::I64(value)),
            ..Default::default()
        })),
    }
}

fn comparison(index: i32, value: i64) -> p::Expression {
    p::Expression {
        rex_type: Some(p::expression::RexType::ScalarFunction(
            p::expression::ScalarFunction {
                function_reference: 1,
                arguments: vec![column(index), literal(value)]
                    .into_iter()
                    .map(|value| p::FunctionArgument {
                        arg_type: Some(p::function_argument::ArgType::Value(value)),
                    })
                    .collect(),
                output_type: Some(p::Type {
                    kind: Some(p::r#type::Kind::Bool(p::r#type::Boolean {
                        nullability: p::r#type::Nullability::Nullable as i32,
                        ..Default::default()
                    })),
                }),
                ..Default::default()
            },
        )),
    }
}

fn filtered(input: p::Rel) -> p::Rel {
    p::Rel {
        rel_type: Some(p::rel::RelType::Filter(Box::new(p::FilterRel {
            input: Some(Box::new(input)),
            condition: Some(Box::new(comparison(0, 10))),
            ..Default::default()
        }))),
    }
}

fn plan(input: p::Rel) -> p::Plan {
    p::Plan {
        version: Some(p::Version {
            major_number: substrait::version::SUBSTRAIT_MAJOR_VERSION,
            minor_number: substrait::version::SUBSTRAIT_MINOR_VERSION,
            patch_number: substrait::version::SUBSTRAIT_PATCH_VERSION,
            ..Default::default()
        }),
        execution_behavior: Some(p::ExecutionBehavior {
            variable_eval_mode: p::execution_behavior::VariableEvaluationMode::PerPlan as i32,
        }),
        extension_urns: vec![p::extensions::SimpleExtensionUrn {
            extension_urn_anchor: 1,
            urn: "extension:io.substrait:functions_comparison".into(),
        }],
        extensions: vec![p::extensions::SimpleExtensionDeclaration {
            mapping_type: Some(
                p::extensions::simple_extension_declaration::MappingType::ExtensionFunction(
                    p::extensions::simple_extension_declaration::ExtensionFunction {
                        extension_urn_reference: 1,
                        function_anchor: 1,
                        name: "gt:i64_i64".into(),
                    },
                ),
            ),
        }],
        relations: vec![p::PlanRel {
            rel_type: Some(p::plan_rel::RelType::Root(p::RelRoot {
                input: Some(input),
                names: vec!["id".into()],
            })),
            ..Default::default()
        }],
        ..Default::default()
    }
}

fn root(plan: &mut p::Plan) -> &mut p::RelRoot {
    let Some(p::plan_rel::RelType::Root(root)) = &mut plan.relations[0].rel_type else {
        unreachable!()
    };
    root
}

fn read(plan: &mut p::Plan) -> &mut p::ReadRel {
    let Some(p::rel::RelType::Read(read)) = &mut root(plan).input.as_mut().unwrap().rel_type else {
        unreachable!()
    };
    read
}

fn files(plan: &mut p::Plan) -> &mut p::read_rel::LocalFiles {
    let Some(p::read_rel::ReadType::LocalFiles(files)) = &mut read(plan).read_type else {
        unreachable!()
    };
    files
}

fn structure(schema: &mut p::NamedStruct) -> &mut p::r#type::Struct {
    schema.r#struct.as_mut().unwrap()
}

fn i64_type(schema: &mut p::NamedStruct) -> &mut p::r#type::I64 {
    let Some(p::r#type::Kind::I64(ty)) = &mut structure(schema).types[0].kind else {
        unreachable!()
    };
    ty
}

fn call(plan: &mut p::Plan) -> &mut p::expression::ScalarFunction {
    let Some(p::rel::RelType::Filter(filter)) = &mut root(plan).input.as_mut().unwrap().rel_type
    else {
        unreachable!()
    };
    let Some(p::expression::RexType::ScalarFunction(call)) =
        &mut filter.condition.as_mut().unwrap().rex_type
    else {
        unreachable!()
    };
    call
}

fn rejects(plan: &p::Plan) {
    assert!(matches!(
        SubstraitConsumer::from_plan(plan),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn translates_scan_without_opening_source_and_owns_schema() {
    let translated = SubstraitConsumer::from_bytes(&plan(scan()).encode_to_vec()).unwrap();
    let root = translated.root();
    drop(translated);
    assert_eq!(root.kind(), PlanNodeKind::ParquetScan);
    assert!(root.input().is_none());
    let schema = root.schema();
    drop(root);
    assert_eq!(schema.field_count(), 1);
    let field = schema.field(0).unwrap();
    assert_eq!(field.name, "id");
    assert_eq!(field.data_type, DataType::Int64);
    assert!(field.nullable);
}

#[test]
fn preserves_the_local_path_and_filter_column() {
    let mut input = plan(scan());
    files(&mut input).items[0].path_type =
        Some(p::read_rel::local_files::file_or_files::PathType::UriFile(
            "file:///does-not-exist/link/../sirius%20orders.parquet%7C".into(),
        ));
    let schema = read(&mut input).base_schema.as_mut().unwrap();
    schema.names.push("quantity".into());
    let types = &mut schema.r#struct.as_mut().unwrap().types;
    types.push(types[0].clone());
    root(&mut input).names.push("quantity".into());
    read(&mut input).filter = Some(Box::new(comparison(1, 10)));

    let translated = SubstraitConsumer::from_bytes(&input.encode_to_vec()).unwrap();
    let description = translated.describe();
    assert!(
        description
            .contains(r#"ParquetScan(path="/does-not-exist/link/../sirius orders.parquet|")"#)
    );
    assert!(description.lines().any(|line| line.ends_with(" = $1")));
}

#[test]
fn translates_all_comparisons_and_signatures() {
    for (name, symbol) in [
        ("equal", " = "),
        ("not_equal", " != "),
        ("lt", " < "),
        ("lte", " <= "),
        ("gt", " > "),
        ("gte", " >= "),
    ] {
        for signature in ["", ":i64_i64", ":any_any"] {
            let mut input = plan(filtered(scan()));
            let Some(p::extensions::simple_extension_declaration::MappingType::ExtensionFunction(
                function,
            )) = &mut input.extensions[0].mapping_type
            else {
                unreachable!()
            };
            function.name = format!("{name}{signature}");
            let translated = SubstraitConsumer::from_plan(&input).unwrap();
            assert_eq!(translated.root().kind(), PlanNodeKind::Filter);
            assert_eq!(
                translated.root().input().unwrap().kind(),
                PlanNodeKind::ParquetScan
            );
            assert!(
                translated
                    .describe()
                    .lines()
                    .any(|line| line == format!("e0 = e1{symbol}e2")),
                "{name}: {}",
                translated.describe()
            );
            assert!(translated.describe().contains("10"));
        }
    }
}

#[test]
fn translates_read_filter_and_chained_filters_in_each_input_scope() {
    let mut input = plan(scan());
    read(&mut input).filter = Some(Box::new(comparison(0, i64::MIN)));
    read(&mut input).best_effort_filter = Some(Box::new(p::Expression::default()));
    let scan = root(&mut input).input.take().unwrap();
    root(&mut input).input = Some(filtered(filtered(scan)));
    let translated = SubstraitConsumer::from_plan(&input).unwrap();
    let mut node = translated.root();
    for _ in 0..3 {
        assert_eq!(node.kind(), PlanNodeKind::Filter);
        assert_eq!(node.schema().field(0).unwrap().name, "id");
        node = node.input().unwrap();
    }
    assert_eq!(node.kind(), PlanNodeKind::ParquetScan);
    assert!(translated.describe().contains(&i64::MIN.to_string()));
}

#[test]
fn resolves_function_declarations_only_for_required_predicates() {
    let mut input = plan(scan());
    input.extension_urns[0].urn = "extension:example:custom".into();
    read(&mut input).best_effort_filter = Some(Box::new(comparison(0, 10)));

    let translated = SubstraitConsumer::from_bytes(&input.encode_to_vec()).unwrap();
    assert_eq!(translated.root().kind(), PlanNodeKind::ParquetScan);

    let read = read(&mut input);
    read.filter = read.best_effort_filter.take();
    assert!(matches!(
        SubstraitConsumer::from_bytes(&input.encode_to_vec()),
        Err(Error::Unsupported("Unsupported function namespace"))
    ));
}

#[test]
fn rejects_malformed_and_oversized_binary() {
    assert!(matches!(
        SubstraitConsumer::from_bytes(&[0xff]),
        Err(Error::Decode(_))
    ));
    assert!(matches!(
        SubstraitConsumer::from_bytes(&vec![0; SubstraitConsumer::MAX_PLAN_BYTES + 1]),
        Err(Error::Unsupported(_))
    ));
}

#[test]
fn rejects_invalid_plan_roots_versions_and_extensions() {
    let mutations: &[fn(&mut p::Plan)] = &[
        |p| p.version = None,
        |p| p.version.as_mut().unwrap().major_number += 1,
        |p| p.version.as_mut().unwrap().minor_number += 1,
        |p| p.relations.clear(),
        |p| p.relations.push(p.relations[0].clone()),
        |p| p.relations[0].rel_type = Some(p::plan_rel::RelType::Rel(scan())),
        |p| root(p).input = None,
        |p| root(p).names = vec!["renamed".into()],
        |p| p.advanced_extensions = Some(Default::default()),
        |p| p.expected_type_urls.push("unsupported".into()),
        |p| p.extension_urns.push(p.extension_urns[0].clone()),
        |p| p.extensions.push(p.extensions[0].clone()),
        |p| p.extensions[0].mapping_type = None,
    ];
    for mutate in mutations {
        let mut input = plan(scan());
        mutate(&mut input);
        rejects(&input);
    }
}

#[test]
fn rejects_unsupported_scan_schemas() {
    let mutations: &[fn(&mut p::NamedStruct)] = &[
        |p| p.r#struct = None,
        |p| p.names.clear(),
        |p| structure(p).types[0].kind = None,
        |p| structure(p).type_variation_reference = 1,
        |p| structure(p).nullability = p::r#type::Nullability::Nullable as i32,
        |p| i64_type(p).type_variation_reference = 1,
        |p| i64_type(p).nullability = p::r#type::Nullability::Required as i32,
    ];
    for mutate in mutations {
        let mut schema = scan_schema();
        mutate(&mut schema);
        assert!(matches!(
            super::schema::ScanSchema::try_from(&schema),
            Err(Error::Unsupported(_))
        ));
    }
}

#[test]
fn checks_schema_shape_before_the_file_and_native_field_names_after_it() {
    let mut input = plan(scan());
    files(&mut input).items[0].start = 1;
    let schema = read(&mut input).base_schema.as_mut().unwrap();
    schema.names.push(schema.names[0].clone());
    assert!(matches!(
        SubstraitConsumer::from_plan(&input),
        Err(Error::Unsupported("Unsupported schema variation or names"))
    ));

    let types = &mut structure(read(&mut input).base_schema.as_mut().unwrap()).types;
    types.push(types[0].clone());
    assert!(matches!(
        SubstraitConsumer::from_plan(&input),
        Err(Error::Unsupported(
            "Byte ranges and partitioned reads are unsupported"
        ))
    ));

    files(&mut input).items[0].start = 0;
    assert!(matches!(
        SubstraitConsumer::from_plan(&input),
        Err(Error::Sirius(sirius_plan_builder::PlanError::InvalidArgument(message)))
            if message == "Duplicate field name"
    ));
}

#[test]
fn rejects_unsupported_scan_semantics() {
    let mutations: &[fn(&mut p::Plan)] = &[
        |p| read(p).base_schema = None,
        |p| {
            read(p).common = Some(p::RelCommon {
                emit_kind: Some(p::rel_common::EmitKind::Emit(Default::default())),
                ..Default::default()
            })
        },
        |p| {
            read(p).common = Some(p::RelCommon {
                hint: Some(p::rel_common::Hint {
                    advanced_extension: Some(Default::default()),
                    ..Default::default()
                }),
                ..Default::default()
            })
        },
        |p| read(p).projection = Some(Default::default()),
        |p| read(p).advanced_extension = Some(Default::default()),
        |p| read(p).read_type = None,
        |p| files(p).items.clear(),
        |p| {
            let file = files(p).items[0].clone();
            files(p).items.push(file);
        },
        |p| files(p).advanced_extension = Some(Default::default()),
        |p| files(p).items[0].start = 1,
        |p| files(p).items[0].length = 1,
        |p| files(p).items[0].partition_index = 1,
        |p| files(p).items[0].file_format = None,
        |p| files(p).items[0].path_type = None,
    ];
    for mutate in mutations {
        let mut input = plan(scan());
        mutate(&mut input);
        rejects(&input);
    }
}

#[test]
fn rejects_nonlocal_or_ambiguous_file_uris() {
    use p::read_rel::local_files::file_or_files::PathType;
    for uri in [
        "relative.parquet",
        "file:relative.parquet",
        "file:///orders%2.parquet",
        "file:///orders%",
        "file:///tmp/a|b.parquet",
        "file:///orders%2farchive.parquet",
        "file:///orders%2Farchive.parquet",
        "https://example.com/orders.parquet",
        "s3://bucket/orders.parquet",
        "file://remote/orders.parquet",
        "file:///orders.parquet?part=1",
        "file:///orders.parquet#fragment",
    ] {
        let mut input = plan(scan());
        files(&mut input).items[0].path_type = Some(PathType::UriFile(uri.into()));
        rejects(&input);
    }
}

#[test]
fn rejects_unsupported_comparison_semantics() {
    let mutations: &[fn(&mut p::Plan)] = &[
        |p| call(p).function_reference = 99,
        |p| call(p).output_type = None,
        |p| {
            call(p).arguments.pop();
        },
        |p| call(p).arguments[0].arg_type = None,
        |p| call(p).arguments[1].arg_type = None,
        |p| call(p).arguments.swap(0, 1),
        |p| call(p).arguments[0].arg_type = Some(p::function_argument::ArgType::Value(column(-1))),
        |p| call(p).arguments[1].arg_type = Some(p::function_argument::ArgType::Value(column(0))),
    ];
    for mutate in mutations {
        let mut input = plan(filtered(scan()));
        mutate(&mut input);
        rejects(&input);
    }
}

#[test]
fn out_of_range_column_reports_builder_error() {
    let mut input = plan(filtered(scan()));
    call(&mut input).arguments[0].arg_type = Some(p::function_argument::ArgType::Value(column(1)));
    assert!(matches!(
        SubstraitConsumer::from_plan(&input),
        Err(Error::Sirius(_))
    ));
}

#[test]
fn relation_depth_is_bounded_for_decoded_plans() {
    let mut input = scan();
    for _ in 0..63 {
        input = filtered(input);
    }
    assert!(SubstraitConsumer::from_plan(&plan(input.clone())).is_ok());
    assert!(matches!(
        SubstraitConsumer::from_plan(&plan(filtered(input))),
        Err(Error::Unsupported("Relation nesting exceeds 64"))
    ));
}

#[test]
fn rejects_unknown_comparison_names_signatures_and_urn_references() {
    for (name, urn) in [
        ("gt:", 1),
        ("add:i64_i64", 1),
        ("gt:fp64_fp64", 1),
        ("gt:i64_i64", 99),
    ] {
        let mut input = plan(filtered(scan()));
        let Some(p::extensions::simple_extension_declaration::MappingType::ExtensionFunction(
            function,
        )) = &mut input.extensions[0].mapping_type
        else {
            unreachable!()
        };
        function.name = name.into();
        function.extension_urn_reference = urn;
        rejects(&input);
    }
}

#[test]
fn ignores_variable_evaluation_mode_for_variable_free_plans() {
    let mut input = plan(scan());
    input
        .execution_behavior
        .as_mut()
        .unwrap()
        .variable_eval_mode = i32::MAX;
    SubstraitConsumer::from_plan(&input).unwrap();
    input.execution_behavior = None;
    SubstraitConsumer::from_plan(&input).unwrap();
}

#[test]
fn translated_plan_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<sirius_plan_builder::Plan>();
    let plan = SubstraitConsumer::from_plan(&plan(filtered(scan()))).unwrap();
    let kind = std::thread::spawn(move || plan.root().kind())
        .join()
        .unwrap();
    assert_eq!(kind, PlanNodeKind::Filter);
}

#[test]
fn entry_points_share_semantics_and_keep_function_anchors_local() {
    let greater = plan(filtered(scan()));
    let mut less = greater.clone();
    let Some(p::extensions::simple_extension_declaration::MappingType::ExtensionFunction(function)) =
        &mut less.extensions[0].mapping_type
    else {
        unreachable!()
    };
    function.name = "lt:i64_i64".into();

    let threads: Vec<_> = [(greater, " > "), (less, " < ")]
        .into_iter()
        .map(|(input, symbol)| {
            std::thread::spawn(move || {
                let decoded = SubstraitConsumer::from_plan(&input).unwrap();
                let binary = SubstraitConsumer::from_bytes(&input.encode_to_vec()).unwrap();
                assert_eq!(decoded.describe(), binary.describe());
                assert!(decoded.describe().contains(symbol));
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
}

#[test]
fn validates_common_metadata_for_filter_relations() {
    let mutations: &[fn(&mut p::FilterRel)] = &[
        |filter| filter.input = None,
        |filter| filter.condition = None,
        |filter| filter.advanced_extension = Some(Default::default()),
        |filter| {
            filter.common = Some(p::RelCommon {
                emit_kind: Some(p::rel_common::EmitKind::Emit(Default::default())),
                ..Default::default()
            });
        },
        |filter| {
            filter.common = Some(p::RelCommon {
                rel_anchor: Some(Default::default()),
                ..Default::default()
            });
        },
        |filter| {
            filter.common = Some(p::RelCommon {
                advanced_extension: Some(Default::default()),
                ..Default::default()
            });
        },
        |filter| {
            filter.common = Some(p::RelCommon {
                hint: Some(Default::default()),
                ..Default::default()
            });
        },
    ];
    for mutate in mutations {
        let mut input = plan(filtered(scan()));
        let Some(p::rel::RelType::Filter(filter)) =
            &mut root(&mut input).input.as_mut().unwrap().rel_type
        else {
            unreachable!()
        };
        mutate(filter);
        rejects(&input);
    }
}

#[test]
fn accepts_explicit_direct_output_for_supported_relations() {
    let direct = p::RelCommon {
        emit_kind: Some(p::rel_common::EmitKind::Direct(Default::default())),
        ..Default::default()
    };
    let mut input = plan(scan());
    read(&mut input).common = Some(direct.clone());
    let scan = root(&mut input).input.take().unwrap();
    let mut filter = filtered(scan);
    let Some(p::rel::RelType::Filter(node)) = &mut filter.rel_type else {
        unreachable!()
    };
    node.common = Some(direct);
    root(&mut input).input = Some(filter);
    let translated = SubstraitConsumer::from_plan(&input).unwrap();
    assert_eq!(translated.root().kind(), PlanNodeKind::Filter);
    assert_eq!(
        translated.root().input().unwrap().kind(),
        PlanNodeKind::ParquetScan
    );
}

#[test]
fn decode_budget_is_per_plan_and_precedes_translation() {
    use super::decode::DecodeBudget;

    let bytes = plan(scan()).encode_to_vec();
    let decoded = DecodeBudget::new(256 * 1024).decode(&bytes).unwrap();
    SubstraitConsumer::from_plan(&decoded).unwrap();

    // Two empty PlanRel messages. A later malformed key must never be reached.
    let amplified = [0x1a, 0, 0x1a, 0, 0xff];
    assert!(matches!(
        DecodeBudget::new(4096).decode(&amplified),
        Err(Error::Unsupported("Substrait decode budget exceeded"))
    ));
    assert!(matches!(
        DecodeBudget::new(8192).decode(&amplified),
        Err(Error::Decode(_))
    ));
}

#[test]
fn decode_budget_descends_into_message_fields_only() {
    use super::decode::DecodeBudget;

    // Plan.relations -> PlanRel.root -> RelRoot.names, with an empty name.
    let nested = [0x1a, 4, 0x12, 2, 0x12, 0];
    assert!(matches!(
        DecodeBudget::new(8192).decode(&nested),
        Err(Error::Unsupported(_))
    ));
    // A one-byte Plan.expected_type_urls value costs a header plus its payload.
    let url = [0x2a, 1, b'x'];
    DecodeBudget::new(132).decode(&url).unwrap();
    assert!(matches!(
        DecodeBudget::new(131).decode(&url),
        Err(Error::Unsupported(_))
    ));

    // An unknown length-delimited field is opaque to the generated decoder.
    let unknown = [0x7a, 4, 0x12, 2, 0x12, 0];
    DecodeBudget::new(0).decode(&unknown).unwrap();
}
