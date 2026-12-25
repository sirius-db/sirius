// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Display quantities for Sirius statistics and timelines.

use std::collections::HashMap;

use quent_dynamic_attributes::{DynamicAttribute, DynamicValue};
use quent_query_engine_ui::OperatorStatistic;
use quent_ui::quantity::QuantitySpec;

pub(crate) const QUANTITY_BYTES: &str = "bytes";
const QUANTITY_SECONDS: &str = "seconds";
const BYTE_OPERATOR_STATISTICS: &[&str] = &[
    "average_partition_size_bytes",
    "avg_key_length_bytes",
    "bloom_filter_size_bytes",
    "build_side_bytes",
    "bytes_read",
    "bytes_written",
    "hash_table_size_bytes",
    "input_bytes",
    "network_bytes_sent",
    "output_bytes",
    "peak_memory_bytes",
    "per_file_bytes_read",
    "probe_side_bytes",
    "spill_bytes",
];
const SECOND_OPERATOR_STATISTICS: &[&str] = &[
    "build_time_ns",
    "cpu_time_ns",
    "decompress_time_ns",
    "flush_time_ns",
    "hash_time_ns",
    "io_wait_ns",
    "merge_time_ns",
    "network_time_ns",
    "partition_time_ns",
    "predicate_filter_time_ns",
    "probe_time_ns",
    "serialization_time_ns",
    "wall_time_ns",
];

pub(crate) fn specs() -> HashMap<String, QuantitySpec> {
    [
        (
            QUANTITY_BYTES.into(),
            QuantitySpec {
                occupancy_prefix: quent_ui::quantity::PrefixSystem::Si,
                ..QuantitySpec::bytes()
            },
        ),
        (QUANTITY_SECONDS.into(), QuantitySpec::seconds()),
        ("entries".into(), QuantitySpec::unit()),
        ("unit".into(), QuantitySpec::unit()),
    ]
    .into()
}

pub(crate) fn operator_statistic(attribute: &DynamicAttribute) -> OperatorStatistic {
    let mut value = attribute.clone();
    let quantity = if SECOND_OPERATOR_STATISTICS.contains(&value.key.as_str())
        && let Some(DynamicValue::U64(ns)) = value.value
    {
        value.value = Some(DynamicValue::F64(ns as f64 / 1e9));
        value.key.truncate(value.key.len() - 3);
        Some(QUANTITY_SECONDS.to_owned())
    } else {
        BYTE_OPERATOR_STATISTICS
            .contains(&value.key.as_str())
            .then(|| QUANTITY_BYTES.to_owned())
    };
    OperatorStatistic { value, quantity }
}
