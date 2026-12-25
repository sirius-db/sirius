// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use quent_analyzer::{
    context::ContextInventory,
    event::{CombinedEventLoader, EventLoader, filesystem::Loader},
};
use quent_query_engine_analyzer::ui::{QuentViewer, ViewerEventStream};
use rustc_hash::FxHashSet as HashSet;
use uuid::Uuid;

use crate::{
    SiriusUiAnalyzer,
    schema::{self, Sirius},
};

/// Renders [`schema::SiriusEvent`] streams with [`SiriusUiAnalyzer`].
///
/// `quent-open` uses the crate's top-level `Viewer` export to build the viewer.
pub struct Viewer;

impl QuentViewer for Viewer {
    type Analyzer = SiriusUiAnalyzer;

    fn context_inventory(dir: &std::path::Path) -> quent_io::ImporterResult<ContextInventory> {
        let (context_id, root) = context_location(dir)?;
        let store =
            Loader::<Sirius>::try_new(root, quent_analyzer::context::ContextSet::one(context_id))
                .map_err(quent_io::ImporterError::other)?;
        let engine_ids = EventLoader::<schema::Engine>::events(&store)
            .map_err(quent_io::ImporterError::other)?
            .map(|event| event.map(|event| event.id))
            .collect::<Result<HashSet<_>, _>>()
            .map_err(quent_io::ImporterError::other)?;
        let worker_analysis_target_ids = EventLoader::<schema::Worker>::events(&store)
            .map_err(quent_io::ImporterError::other)?
            .map(|event| {
                event.map(|event| {
                    let schema::WorkerEvent::Init {
                        parent_engine_id, ..
                    } = event.data;
                    parent_engine_id.target
                })
            })
            .collect::<Result<HashSet<_>, _>>()
            .map_err(quent_io::ImporterError::other)?;

        Ok(ContextInventory {
            analysis_target_ids: engine_ids
                .into_iter()
                .chain(worker_analysis_target_ids)
                .collect(),
        })
    }

    fn import_events(
        dir: &std::path::Path,
    ) -> quent_io::ImporterResult<ViewerEventStream<Self::Analyzer>> {
        let (context_id, root) = context_location(dir)?;
        let events =
            Loader::<Sirius>::try_new(root, quent_analyzer::context::ContextSet::one(context_id))
                .map_err(quent_io::ImporterError::other)?
                .combined_events()
                .map_err(quent_io::ImporterError::other)?
                .collect::<Result<Vec<_>, _>>()
                .map_err(quent_io::ImporterError::other)?;
        Ok(Box::new(events.into_iter()))
    }
}

fn context_location(dir: &std::path::Path) -> quent_io::ImporterResult<(Uuid, &std::path::Path)> {
    let invalid_path = || {
        quent_io::ImporterError::other(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("context directory must end in a UUID: {}", dir.display()),
        ))
    };
    let context_id = dir
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| Uuid::parse_str(name).ok())
        .ok_or_else(invalid_path)?;
    let root = dir.parent().ok_or_else(invalid_path)?;
    Ok((context_id, root))
}
