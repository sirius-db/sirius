// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Schema-generated Sirius stored-event types.

include!(concat!(env!("OUT_DIR"), "/sirius.rs"));

/// SHA-256 digest of the parsed schema serialized as JSON, not of the raw `model.yaml`.
/// The `sha256:<hex>` value identifies analyzers compiled from the same schema.
pub const SCHEMA_DIGEST: &str = env!("SIRIUS_SCHEMA_DIGEST");

mod boilerplate;
