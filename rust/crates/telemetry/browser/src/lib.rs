// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Browser-hosted API facade for Sirius Quent traces.

#[cfg(feature = "generate")]
pub mod generate;

use quent_events::Event;
use quent_query_engine_browser::{BrowserError, BrowserService, BundleIdentity};
use sirius_telemetry_analyzer::SiriusUiAnalyzer;
use sirius_telemetry_store::{EngineEvent, SCHEMA_DIGEST, SiriusEvent};
use uuid::Uuid;

/// Browser-bundle model name shared by the producer and this analyzer.
pub const MODEL_NAME: &str = "sirius";

/// The model and schema this analyzer build can decode.
const IDENTITY: BundleIdentity<'static> = BundleIdentity::new(MODEL_NAME, SCHEMA_DIGEST);

fn quent_revision() -> String {
    let build = quent_events::build_info::quent();
    build.commit.unwrap_or(build.version)
}

pub(crate) fn engine_id(event: &Event<SiriusEvent>) -> Option<Uuid> {
    matches!(event.data, SiriusEvent::Engine(EngineEvent::Init { .. })).then_some(event.id)
}

fn load_browser_service(bytes: &[u8]) -> Result<BrowserService<SiriusUiAnalyzer>, BrowserError> {
    let bundle = quent_browser_bundle::decode(bytes)?;
    let expected_revision = quent_revision();
    if bundle.metadata.quent_revision != expected_revision {
        return Err(BrowserError::incompatible_bundle(format!(
            "browser bundle Quent revision mismatch: expected {expected_revision}, got {}",
            bundle.metadata.quent_revision
        )));
    }
    quent_query_engine_browser::load_browser_service(bytes, &IDENTITY, engine_id)
}

quent_query_engine_browser::export_wasm_browser_server!(SiriusUiAnalyzer, load_browser_service);

#[cfg(test)]
mod tests {
    use quent_browser_bundle::{Capabilities, FORMAT_VERSION, Metadata, POSTCARD_CODEC};

    use super::*;

    fn bundle(model_name: &str, schema_digest: &str, engine_id: Uuid, payload: &[u8]) -> Vec<u8> {
        bundle_with_quent_revision(
            model_name,
            schema_digest,
            engine_id,
            payload,
            &quent_revision(),
        )
    }

    fn bundle_with_quent_revision(
        model_name: &str,
        schema_digest: &str,
        engine_id: Uuid,
        payload: &[u8],
        quent_revision: &str,
    ) -> Vec<u8> {
        quent_browser_bundle::encode(
            &Metadata {
                format_version: FORMAT_VERSION,
                model_name: model_name.into(),
                schema_digest: schema_digest.into(),
                model_provenance: None,
                analyzer_revision: "test".into(),
                quent_revision: quent_revision.into(),
                codec: POSTCARD_CODEC.into(),
                engine_id,
                context_ids: vec![],
                capabilities: Capabilities::default(),
            },
            payload,
        )
        .unwrap()
    }

    fn engine_init(id: Uuid) -> Event<SiriusEvent> {
        Event::new(
            id,
            1,
            SiriusEvent::Engine(EngineEvent::Init { label: None }),
        )
    }

    // The generic loader is tested in Quent. These check that this crate binds its own identity.

    #[test]
    fn rejects_a_bundle_for_another_schema() {
        // Not a valid event list: identity mismatches must be reported before decoding.
        let error = load_browser_service(&bundle(
            MODEL_NAME,
            "sha256:other",
            Uuid::nil(),
            b"\xff\xff\xff",
        ))
        .err()
        .unwrap();
        assert_eq!(error.code(), "incompatible-bundle");
        assert!(error.to_string().contains("schema mismatch"), "{error}");
    }

    #[test]
    fn rejects_a_bundle_for_another_model() {
        let error = load_browser_service(&bundle(
            "other-model",
            SCHEMA_DIGEST,
            Uuid::nil(),
            b"\xff\xff\xff",
        ))
        .err()
        .unwrap();
        assert_eq!(error.code(), "incompatible-bundle");
        assert!(error.to_string().contains("model mismatch"), "{error}");
    }

    #[test]
    fn rejects_a_bundle_from_another_quent_revision_before_decoding() {
        let error = load_browser_service(&bundle_with_quent_revision(
            MODEL_NAME,
            SCHEMA_DIGEST,
            Uuid::nil(),
            b"\xff\xff\xff",
            "other-quent-revision",
        ))
        .err()
        .unwrap();
        assert_eq!(error.code(), "incompatible-bundle");
        assert!(
            error.to_string().contains("Quent revision mismatch"),
            "{error}"
        );
    }

    #[test]
    fn loads_a_bundle_with_one_engine() {
        let engine = Uuid::now_v7();
        let events = [engine_init(engine)];
        let bytes = bundle(
            MODEL_NAME,
            SCHEMA_DIGEST,
            engine,
            &postcard::to_allocvec(events.as_slice()).unwrap(),
        );
        load_browser_service(&bytes).expect("analyzer accepts a matching bundle");
    }
}
