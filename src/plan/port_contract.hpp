// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Compares the contracts that the two ends of an edge state.
 *
 * The sink and every source of an edge state one contract (sirius_port). The plan builder checks
 * each end alone, since the ends are in different plans; this compares a sink with a source.
 */
#pragma once

#include <sirius-c/plan/plan.h>

#include <optional>
#include <string>

namespace sirius::plan {

/// The first difference between what @p sink, an exchange sink, and @p source, an exchange
/// source of the same edge, state of that edge, as text a host can show; nothing where they
/// agree.
///
/// Compared, in this order: the number of columns that cross the edge and their types by
/// position (the schema of the sink's input against the schema the source declares), the
/// partition scheme, the hash function, the key columns, the partition count, the sender count
/// and the aggregate states.
///
/// Not compared: column names and nullability. The columns of an edge are matched by position,
/// and each end names them for its own plan. The partition a source reads is not part of the
/// contract either; the plan builder refuses one that is not less than the partition count.
[[nodiscard]] std::optional<std::string> port_difference(const sirius_plan_node& sink,
                                                         const sirius_plan_node& source);

}  // namespace sirius::plan
