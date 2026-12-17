// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Convert Sirius telemetry output into a `.quent-browser` file.

use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser;
use serde_json::{Value, json};
use sirius_telemetry_browser::{MODEL_NAME, generate::generate_bundle, quent_revision};

/// Convert a Sirius telemetry directory or Quent ZIP into a browser bundle.
///
/// The input must contain exactly one Sirius engine.
///
/// Host the matching analyzer's JavaScript and WASM on the Quent UI's origin.
/// Open the viewer with the analyzer's JavaScript path as the module parameter
/// and the hosted bundle URL as the data parameter:
///
/// ?module=/analyzers/sirius/sirius_telemetry_browser.js&data=https://traces.example/run.quent-browser#/
#[derive(Parser)]
#[command(version)]
struct Args {
    /// Telemetry output directory (containing one directory per context) or Quent ZIP.
    input: PathBuf,
    /// Browser bundle to write.
    #[arg(short, long)]
    output: PathBuf,

    /// Write the bundle summary as JSON to stdout (or to the given path).
    #[arg(long, value_name = "PATH", num_args = 0..=1, default_missing_value = "-")]
    metadata_json: Option<PathBuf>,
}

fn main() -> ExitCode {
    let args = Args::parse();
    if same_path(&args.input, &args.output) {
        eprintln!("input and output cannot be the same");
        return ExitCode::FAILURE;
    }
    let metadata_file = args
        .metadata_json
        .as_deref()
        .filter(|path| *path != Path::new("-"));
    if metadata_file
        .is_some_and(|path| same_path(path, &args.input) || same_path(path, &args.output))
    {
        eprintln!("metadata output must differ from the input and bundle paths");
        return ExitCode::FAILURE;
    }
    match generate_bundle(&args.input, &args.output) {
        Ok(summary) => {
            if args.metadata_json.is_some() {
                // Now that the bundle exists, catch aliases that didn't resolve before generation.
                if metadata_file.is_some_and(|path| same_path(path, &args.output)) {
                    eprintln!("metadata output must differ from the input and bundle paths");
                    return ExitCode::FAILURE;
                }
                let metadata = json!({
                    "model_name": MODEL_NAME,
                    "schema_digest": summary.schema_digest,
                    "format_version": summary.format_version,
                    "quent_revision": quent_revision(),
                    "engine_id": summary.engine_id.to_string(),
                    "context_count": summary.context_count,
                    "event_count": summary.event_count,
                });
                return match write_metadata(&metadata, metadata_file) {
                    Ok(()) => ExitCode::SUCCESS,
                    Err(error) => {
                        eprintln!("error writing metadata: {error}");
                        ExitCode::FAILURE
                    }
                };
            }
            println!("wrote {}", args.output.display());
            println!("model_name: {MODEL_NAME}");
            println!("schema_digest: {}", summary.schema_digest);
            println!("format_version: {}", summary.format_version);
            println!("quent_revision: {}", quent_revision());
            println!("engine_id: {}", summary.engine_id);
            println!("contexts: {}", summary.context_count);
            println!("events: {}", summary.event_count);
            ExitCode::SUCCESS
        }
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::FAILURE
        }
    }
}

fn parent_dir(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}

fn same_path(left: &Path, right: &Path) -> bool {
    fn resolve(path: &Path) -> Option<PathBuf> {
        // Resolve an existing parent as well, since an output file may not exist yet.
        path.canonicalize().ok().or_else(|| {
            Some(
                parent_dir(path)
                    .canonicalize()
                    .ok()?
                    .join(path.file_name()?),
            )
        })
    }
    left == right || matches!((resolve(left), resolve(right)), (Some(a), Some(b)) if a == b)
}

fn write_metadata(metadata: &Value, path: Option<&Path>) -> io::Result<()> {
    fn write_json(mut writer: impl Write, metadata: &Value) -> io::Result<()> {
        serde_json::to_writer_pretty(&mut writer, metadata)?;
        writeln!(writer)
    }

    match path {
        None => write_json(io::stdout().lock(), metadata),
        Some(path) => {
            let parent = parent_dir(path);
            fs::create_dir_all(parent)?;
            let mut file = tempfile::NamedTempFile::new_in(parent)?;
            write_json(file.as_file_mut(), metadata)?;
            file.persist(path).map_err(|err| err.error)?;
            Ok(())
        }
    }
}
