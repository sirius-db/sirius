// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use quent_analyzer::entity::Id;
use quent_query_engine_ui::OperatorFilter;
use rustc_hash::FxHashSet as HashSet;

mod activity;
mod data_flow;
mod domain;
mod quantity;
mod query_bundle;
mod resource_timeline;
#[cfg(test)]
mod tests;
mod ui;
#[cfg(feature = "filesystem")]
mod viewer;

pub mod model;
pub mod schema;
mod view;

pub use quent_query_engine_analyzer::QueryEngineModel;

pub use crate::ui::SiriusUiAnalyzer;
#[cfg(feature = "filesystem")]
pub use crate::viewer::Viewer;
use activity::{DataBatch, Task};

fn operator_ids(filter: OperatorFilter) -> HashSet<Id<schema::Operator>> {
    filter.operator_ids.into_iter().map(Id::from).collect()
}
