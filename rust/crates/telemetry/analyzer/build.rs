use std::path::Path;

use quent_analyzer_build::{EventOptions, Options, generate};
use sha2::{Digest, Sha256};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    quent_build_info::emit_source();

    let model = Path::new(env!("CARGO_MANIFEST_DIR")).join("../model.yaml");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", model.display());

    // `sha256:<hex>` digest of the schema. Parsing the YAML and serializing
    // to JSON so innocuous changes (whitespace, comments, etc.) don't affect
    // the computed digest. Any fields that are part of the model, including
    // `doc` fields, are included in the digest.
    let parsed = quent_yaml::parse_from_file(&model)?;
    let canonical = serde_json::to_vec(&parsed.schema)?;
    let digest = Sha256::digest(canonical);
    let digest = digest
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    println!("cargo:rustc-env=SIRIUS_SCHEMA_DIGEST=sha256:{digest}");

    for warning in &parsed.warnings {
        println!("cargo:warning={warning}");
    }

    let generated = generate(
        &parsed.schema,
        &Options {
            events: EventOptions {
                combined_event: true,
                serde: true,
                ..Options::default().events
            },
            filesystem: std::env::var_os("CARGO_FEATURE_FILESYSTEM").is_some(),
            ..Default::default()
        },
    )?;

    for warning in generated.warnings {
        println!("cargo:warning={warning}");
    }
    Ok(())
}
