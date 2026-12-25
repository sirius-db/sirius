// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native construction of Sirius browser bundles from collector output.

use std::{cell::Cell, fs, io, path::Path};

use quent_browser_bundle::Capabilities;
use quent_browser_bundle_build::{BuildOptions, Error, GenerationSummary};
use sirius_telemetry_analyzer::schema::{EngineEvent, SCHEMA_DIGEST, Sirius, SiriusEvent};

use crate::{MODEL_NAME, engine_id};

/// Recorded in bundle metadata so a bundle names the analyzer revision that wrote it.
///
/// Without a commit (for example, a build outside a Git checkout) this is
/// `unknown+<crate version>`, so the missing revision is obvious.
pub const ANALYZER_REVISION: &str = match option_env!("QUENT_SOURCE_COMMIT") {
    Some(commit) => commit,
    None => concat!("unknown+", env!("CARGO_PKG_VERSION")),
};

/// Convert a completed collector directory or Quent ZIP to a new browser bundle.
///
/// The input must contain an engine initialization, and all workers must refer to that
/// same engine. Every context directory under the input root is included. Returns an
/// error if the output already exists.
pub fn generate_bundle(input: &Path, output: &Path) -> Result<GenerationSummary, Error> {
    generate_bundle_with_overwrite(input, output, false)
}

/// Like [`generate_bundle`], but allow replacing an existing file after successful
/// conversion when `overwrite` is true.
pub fn generate_bundle_with_overwrite(
    input: &Path,
    output: &Path,
    overwrite: bool,
) -> Result<GenerationSummary, Error> {
    // Quent checks that all reported IDs agree. A worker can report an ID even
    // if the engine init is missing. Stage on the destination filesystem so we
    // can publish the completed bundle without copying it.
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let staging = tempfile::tempdir_in(parent)?;
    let staged_output =
        tempfile::TempPath::try_from_path(staging.path().join("trace.quent-browser"))?;
    let saw_engine_init = Cell::new(false);
    let summary = quent_browser_bundle_build::generate_bundle::<Sirius>(
        input,
        &staged_output,
        &BuildOptions {
            model_name: MODEL_NAME,
            schema_digest: SCHEMA_DIGEST,
            analyzer_revision: ANALYZER_REVISION,
            capabilities: Capabilities {
                data_flow: true,
                // NVTX ranges are served by the native server, not stored in the bundle.
                nvtx: false,
            },
        },
        |event| {
            if matches!(event.data, SiriusEvent::Engine(EngineEvent::Init { .. })) {
                saw_engine_init.set(true);
            }
            engine_id(event)
        },
    )?;
    if !saw_engine_init.get() {
        return Err(Error::UnexpectedEngineCount { found: 0 });
    }

    if overwrite {
        staged_output.persist(output)
    } else {
        staged_output.persist_noclobber(output)
    }
    .map_err(io::Error::from)?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use quent_events::Event;
    use quent_io::{
        ExporterOptions,
        filesystem::{self, Format},
    };
    use quent_query_engine_analyzer::ui::UiAnalyzer;
    use sirius_telemetry_analyzer::SiriusUiAnalyzer;
    use sirius_telemetry_instrumentation as instrumentation;
    use uuid::Uuid;

    use super::*;

    fn new_context(root: &Path) -> instrumentation::Context<instrumentation::Sirius> {
        instrumentation::Context::<instrumentation::Sirius>::try_new(ExporterOptions::FileSystem(
            filesystem::exporter::Options::new(Format::Ndjson, root.to_path_buf()),
        ))
        .unwrap()
    }

    /// Write one context holding an engine, a query group, a finished query, and its plan and worker.
    fn write_context(root: &Path) -> (Uuid, Uuid, Uuid) {
        let context = new_context(root);
        let mut engine = context.observer::<instrumentation::Engine>().handle();
        engine.init(Some("Sirius".into())).unwrap();
        let mut group = context.observer::<instrumentation::QueryGroup>().handle();
        group.declaration("group", engine.as_entity_ref()).unwrap();
        let query = context
            .observer::<instrumentation::Query>()
            .handle()
            .init("select", group.as_entity_ref())
            .planning()
            .executing()
            .finished();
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
        (context.id(), engine.id(), query.id())
    }

    fn write_worker_context(root: &Path, engine_id: Uuid) {
        let context = new_context(root);
        context
            .observer::<instrumentation::Worker>()
            .handle()
            .init(
                instrumentation::EntityRef::new(engine_id, ()),
                "43",
                "remote",
            )
            .unwrap();
    }

    #[test]
    fn converts_collector_output_and_the_analyzer_loads_it() {
        let temp = tempfile::tempdir().unwrap();
        let (context_id, engine_id, query_id) = write_context(temp.path());
        let output = temp.path().join("nested").join("trace.quent-browser");

        let summary = generate_bundle(temp.path(), &output).unwrap();
        let bytes = std::fs::read(&output).unwrap();
        let decoded = quent_browser_bundle::decode(&bytes).unwrap();
        let events: Vec<Event<SiriusEvent>> = postcard::from_bytes(decoded.payload).unwrap();

        assert_eq!(summary.engine_id, engine_id);
        assert_eq!(summary.context_count, 1);
        assert_eq!(summary.event_count, events.len());
        assert_eq!(summary.schema_digest, SCHEMA_DIGEST);
        assert!(summary.event_count >= 3, "{}", summary.event_count);
        assert_eq!(decoded.metadata.model_name, MODEL_NAME);
        assert_eq!(decoded.metadata.schema_digest, SCHEMA_DIGEST);
        assert_eq!(decoded.metadata.codec, "postcard");
        assert_eq!(decoded.metadata.engine_id, engine_id);
        assert_eq!(decoded.metadata.context_ids, vec![context_id]);
        assert_eq!(decoded.metadata.analyzer_revision, ANALYZER_REVISION);
        assert_eq!(
            decoded.metadata.capabilities,
            Capabilities {
                data_flow: true,
                nvtx: false
            }
        );
        assert_eq!(
            decoded.metadata.model_provenance.unwrap()["model"]["name"],
            "sirius"
        );

        crate::load_browser_service(&bytes).expect("analyzer accepts the generated bundle");
        let analyzer = SiriusUiAnalyzer::try_new(engine_id, events.into_iter()).unwrap();
        assert_eq!(analyzer.query_bundle(query_id).unwrap().query_id, query_id);
    }

    #[test]
    fn converts_a_zip_archive() {
        let temp = tempfile::tempdir().unwrap();
        let collected = temp.path().join("collected");
        let (context_id, engine_id, _) = write_context(&collected);

        let archive = temp.path().join("trace.zip");
        let mut zip = zip::ZipWriter::new(std::fs::File::create(&archive).unwrap());
        let options = zip::write::SimpleFileOptions::default();
        for entry in walk(&collected) {
            let name = entry.strip_prefix(&collected).unwrap().to_str().unwrap();
            zip.start_file(name, options).unwrap();
            zip.write_all(&std::fs::read(&entry).unwrap()).unwrap();
        }
        zip.finish().unwrap();
        let output = temp.path().join("trace.quent-browser");

        let summary = generate_bundle(&archive, &output).unwrap();
        assert_eq!(summary.engine_id, engine_id);
        assert_eq!(summary.context_count, 1);
        let bytes = std::fs::read(&output).unwrap();
        let decoded = quent_browser_bundle::decode(&bytes).unwrap();
        assert_eq!(decoded.metadata.context_ids, vec![context_id]);
        crate::load_browser_service(&bytes).expect("analyzer accepts the generated bundle");
    }

    #[test]
    fn rejects_input_without_an_engine() {
        let temp = tempfile::tempdir().unwrap();
        write_worker_context(temp.path(), Uuid::now_v7());
        let output = temp.path().join("trace.quent-browser");
        fs::write(&output, b"existing output").unwrap();

        let error = generate_bundle_with_overwrite(temp.path(), &output, true).unwrap_err();
        assert!(matches!(error, Error::UnexpectedEngineCount { found: 0 }));
        assert_eq!(fs::read(&output).unwrap(), b"existing output");
    }

    #[test]
    fn rejects_input_with_more_than_one_engine() {
        let temp = tempfile::tempdir().unwrap();
        write_context(temp.path());
        write_context(temp.path());

        let error =
            generate_bundle(temp.path(), &temp.path().join("trace.quent-browser")).unwrap_err();
        assert!(error.to_string().contains("exactly one engine"), "{error}");
    }

    #[test]
    fn rejects_a_worker_context_from_another_engine() {
        let temp = tempfile::tempdir().unwrap();
        write_context(temp.path());
        write_worker_context(temp.path(), Uuid::now_v7());
        let output = temp.path().join("trace.quent-browser");

        let error = generate_bundle(temp.path(), &output).unwrap_err();
        assert!(matches!(error, Error::UnexpectedEngineCount { found: 2 }));
        assert!(!output.exists());
    }

    #[test]
    fn accepts_a_worker_context_for_the_same_engine() {
        let temp = tempfile::tempdir().unwrap();
        let (_, engine_id, _) = write_context(temp.path());
        write_worker_context(temp.path(), engine_id);
        let output = temp.path().join("trace.quent-browser");

        let summary = generate_bundle(temp.path(), &output).unwrap();
        assert_eq!(summary.engine_id, engine_id);
        assert_eq!(summary.context_count, 2);
        crate::load_browser_service(&fs::read(output).unwrap()).unwrap();
    }

    #[test]
    fn rejects_input_without_contexts() {
        let temp = tempfile::tempdir().unwrap();

        let error =
            generate_bundle(temp.path(), &temp.path().join("trace.quent-browser")).unwrap_err();
        assert!(error.to_string().contains("context"), "{error}");
    }

    /// All regular files under `dir`, in a stable order.
    fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
        let mut paths = std::fs::read_dir(dir)
            .unwrap()
            .flat_map(|entry| {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    walk(&path)
                } else {
                    vec![path]
                }
            })
            .collect::<Vec<_>>();
        paths.sort();
        paths
    }
}
