// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[derive(Default)]
pub(crate) struct EngineAccumulator {
    pub(crate) instance_name: Option<String>,
}

impl EntityEventAccumulator for EngineAccumulator {
    type Payload = schema::EngineEvent;

    fn push(&mut self, event: Self::Payload) {
        match event {
            schema::EngineEvent::Init { label } => self.instance_name = label,
            schema::EngineEvent::GatewayJoined { .. } => {}
        }
    }
}

#[derive(Debug)]
pub struct Engine {
    entity: AnalyzedEntity<EngineAccumulator>,
    capture_start: TimeUnixNanoSec,
    capture_end: TimeUnixNanoSec,
}

impl Engine {
    pub(crate) fn try_from_event(event: Event<schema::EngineEvent>) -> AnalyzerResult<Self> {
        let timestamp = event.timestamp;
        Ok(Self {
            entity: AnalyzedEntity::try_from_event(event)?,
            capture_start: timestamp,
            capture_end: timestamp,
        })
    }

    pub(crate) fn push(&mut self, event: Event<schema::EngineEvent>) -> AnalyzerResult<()> {
        let timestamp = event.timestamp;
        self.entity.push(event)?;
        self.include_time_range(timestamp, timestamp);
        Ok(())
    }

    pub(crate) fn include_time_range(&mut self, start: TimeUnixNanoSec, end: TimeUnixNanoSec) {
        self.capture_start = self.capture_start.min(start);
        self.capture_end = self.capture_end.max(end);
    }

    pub(crate) fn data(&self) -> &EngineAccumulator {
        self.entity.accumulator()
    }
}

impl Entity for Engine {
    fn id(&self) -> Uuid {
        self.entity.id()
    }

    fn type_name(&self) -> &str {
        self.entity.type_name()
    }

    fn earliest_timestamp(&self) -> TimeUnixNanoSec {
        self.capture_start
    }

    fn latest_timestamp(&self) -> TimeUnixNanoSec {
        self.capture_end
    }
}

impl RefTreeEntity for Engine {
    fn parent_id(&self) -> Option<Uuid> {
        None
    }
}

impl EngineEntity for Engine {
    fn to_ui(&self) -> AnalyzerResult<query_engine_ui::Engine> {
        let data = self.data();
        let start = self.earliest_timestamp();

        Ok(query_engine_ui::Engine {
            id: self.id(),
            start_time_unix_ns: Some(start),
            duration_s: None,
            instance_name: data.instance_name.clone(),
            implementation: None,
            custom_attributes: Vec::new(),
        })
    }
}
