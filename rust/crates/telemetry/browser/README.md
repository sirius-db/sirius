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
  `sirius-telemetry-analyzer::schema` as `SCHEMA_DIGEST` in `sha256:<hex>` form);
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

The converter refuses to overwrite an existing file unless you pass `--force`.
With Pixi, append `-- --force` to the command above. Conversion checks engine
identity. The analyzer validates the recorded execution when the viewer opens the bundle.

It prints the model name, schema digest, format version, Quent revision, engine
ID, and the number of contexts and events. Every context directory under the
input is included. `analyzer_revision` in the bundle metadata is the Sirius commit
this binary was built from, or `unknown+<crate version>` if the build had no
Git checkout to read it from.

## Build the analyzer

```bash
pixi run -e browser build-quent-browser build/quent-browser
```

The task builds the crate for `wasm32-unknown-unknown` and runs `wasm-bindgen`
([`scripts/build_quent_browser.sh`](../../../../scripts/build_quent_browser.sh)).
The `wasm-bindgen` CLI must match the `wasm-bindgen` crate version in
[`Cargo.lock`](../../../Cargo.lock). The script checks the active CLI version.
When the crate version changes, update the `wasm-bindgen-cli` pins in both the
`browser` and `dev-libs` features of [`pixi.toml`](../../../../pixi.toml).
The native server uses `dev-libs` to build the embedded UI's WASM schema inspector.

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

`sirius-telemetry-analyzer` has a default-on
`filesystem` feature for loading collector output; this crate disables it so
it compiles for `wasm32-unknown-unknown`.
