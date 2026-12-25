// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Convert Sirius telemetry output into a `.quent-browser` file.

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Parser;
use sirius_telemetry_browser::{
    MODEL_NAME, generate::generate_bundle_with_overwrite, quent_revision,
};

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
    /// Replace an existing output file after successful conversion.
    #[arg(long)]
    force: bool,
}

fn main() -> ExitCode {
    let args = Args::parse();
    // A new output won't canonicalize; compare resolved paths only if both exist.
    if args.input == args.output
        || matches!(
            (args.input.canonicalize(), args.output.canonicalize()),
            (Ok(input), Ok(output)) if input == output
        )
    {
        eprintln!("input and output cannot be the same");
        return ExitCode::FAILURE;
    }
    if !args.force && args.output.exists() {
        eprintln!(
            "{} already exists. Use --force to replace it.",
            args.output.display()
        );
        return ExitCode::FAILURE;
    }
    match generate_bundle_with_overwrite(&args.input, &args.output, args.force) {
        Ok(summary) => {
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
