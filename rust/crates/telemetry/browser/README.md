# Sirius Quent browser analyzer

This crate exposes the Sirius analyzer (`SiriusUiAnalyzer`) to a static Quent
viewer through WASM, and converts Sirius telemetry into the `.quent-browser`
file that analyzer opens. It follows the same contract as the cudf-polars
browser crate.

## Bundles

A bundle is a `QNTBR001` envelope holding metadata and a postcard-encoded list
of Sirius events. This crate gives Quent's shared `load_browser_service` its model
name, schema digest, and a way to recognize the engine event. The loader rejects a
bundle unless:

- `format_version` is supported and `model_name` is `sirius`;
- `schema_digest` equals the SHA-256 digest of this build's parsed schema
  (from [`model.yaml`](../model.yaml), serialized as JSON and exported by
  `sirius-telemetry-store` as `SCHEMA_DIGEST` in `sha256:<hex>` form);
- `quent_revision` exactly matches this analyzer's Quent revision;
- `codec` is `postcard`;
- the events contain an engine initialization whose ID equals the metadata's
  `engine_id`, and all worker initializations refer to that same engine.

Hosts should select the analyzer by
`(model_name, schema_digest, format_version, quent_revision)`. A bundle only
loads with an analyzer build that matches that key. Schema changes affect the
digest; YAML formatting and comments do not. Even a schema-preserving Quent
upgrade changes the revision in the key.
Keep the Quent ZIP as the durable trace artifact; the `.quent-browser` file is
a derived artifact for the matching analyzer build.

## Generate a bundle

The `generate` feature adds native filesystem loading and the
`sirius-quent-browser-bundle` binary. From the repository root:

```bash
pixi run -e browser quent-browser-bundle <telemetry_dir_or_zip> trace.quent-browser
```

This runs `cargo run --release -p sirius-telemetry-browser --features generate
--bin sirius-quent-browser-bundle -- <input> --output <output>` in the `browser`
pixi environment.

It prints the model name, schema digest, format version, Quent revision, engine
ID, and the number of contexts and events. Every context directory under the
input is included. `analyzer_revision` in the bundle metadata is the Sirius commit
this binary was built from, or `unknown+<crate version>` if the build had no
Git checkout to read it from.

For scripts, pass `--metadata-json` to emit just the JSON summary on stdout.
Pass a path to write the summary to a separate file instead. Use `--` after the
Pixi task's positional arguments to forward the flag to the binary:

```bash
pixi run -e browser quent-browser-bundle telemetry_data trace.quent-browser -- --metadata-json
pixi run -e browser quent-browser-bundle telemetry_data trace.quent-browser -- --metadata-json metadata.json
```

The summary contains `model_name`, `schema_digest`, `format_version`,
`quent_revision`, `engine_id`, `context_count`, and `event_count`.

## Build the analyzer

```bash
pixi run -e browser build-quent-browser build/quent-browser
```

The task builds the crate for `wasm32-unknown-unknown` and runs `wasm-bindgen`
([`scripts/build_quent_browser.sh`](../../../../scripts/build_quent_browser.sh)).
The `wasm-bindgen` CLI must match the `wasm-bindgen` crate version in
[`Cargo.lock`](../../../Cargo.lock); the script fails if the `wasm-bindgen-cli`
pinned in the `browser` feature of `pixi.toml` drifts from it. Update both
together.

## Hosting Guidance

Build the Quent UI from a Quent checkout at the revision pinned in
[`rust/Cargo.toml`](../../../Cargo.toml). The generated JavaScript exports
Quent's standardized `BrowserServer`, so no Sirius-specific Web Worker is
needed. Host the analyzer JavaScript and WASM on the same origin as that UI and
open the bundle with the viewer URL:

```text
?module=/analyzers/sirius/sirius_telemetry_browser.js&data=https://traces.example/run.quent-browser#/
```

The hosted bundle will include information from query and session labels (which
might include SQL text), worker process IDs, operator names, and metadata from
the `model.qmi` like git remote URL and branch.

## Features

| Feature | Effect |
|---------|--------|
| `generate` | Native bundle generation and the CLI. Off for the WASM build. |

`sirius-telemetry-store` and `sirius-telemetry-analyzer` have a default-on
`filesystem` feature for loading collector output; this crate disables it so
both compile for `wasm32-unknown-unknown`.
