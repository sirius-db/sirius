// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Temporary analyzer mappings for generated FSM events.

// TODO(johanpel): Generate this module from schema metadata. See
// https://github.com/rapidsai/quent/issues/288.

use quent_analyzer::{
    fsm::native::TransitionEvent,
    resource::{AnalyzedUsage, CapacityValue},
};
use smallvec::{SmallVec, smallvec};

use crate::{DataBatchEvent, QueryAttemptEvent, QueryEvent, TaskEvent, WorkerQueryEvent};

mod data_batch;
mod query;
mod query_attempt;
mod task;
mod worker_query;
