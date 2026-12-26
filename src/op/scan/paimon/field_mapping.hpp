// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include "op/scan/paimon/paimon_split.hpp"

#include <algorithm>
#include <utility>

namespace sirius::op::scan::paimon_parquet {
// Select in footer order so readers preserving either file order or request
// order return the same array. Each element identifies its logical slot.
// An explicit different ID distinguishes a retired namesake from the
// NULL_VALUE target. Without IDs an ambiguous namesake must be refused.
inline std::vector<size_t> decode_order(file_mapping const& mapping,
                                        auto const& footer,
                                        bool require_ids)
{
  std::vector<size_t> order;
  std::vector<bool> found(mapping.size());
  for (auto const& c : footer) {
    if (c.field_id.has_value() != require_ids)
      throw std::invalid_argument("Incomplete Paimon footer IDs");
    for (size_t i = 0; i < mapping.size(); ++i) {
      auto writer = std::get_if<field>(&mapping[i].from);
      if (!writer) {
        if (std::holds_alternative<null_value>(mapping[i].from) &&
            (require_ids ? c.field_id == mapping[i].target.id : c.name == mapping[i].target.name))
          throw std::invalid_argument("Paimon NULL field present in footer");
        continue;
      }
      if (c.name != writer->name && c.field_id != writer->id) continue;
      if (found[i] || c.name != writer->name || (require_ids && c.field_id != writer->id))
        throw std::invalid_argument("Conflicting Paimon writer field");
      found[i] = true;
      order.push_back(i);
    }
  }
  for (size_t i = 0; i < mapping.size(); ++i)
    if (std::holds_alternative<field>(mapping[i].from) && !found[i])
      throw std::invalid_argument("Missing Paimon column");
  return order;
}

// Column ownership is moved, never copied. The caller supplies the verified
// row count independently of the physical projection, including width zero.
template <class Column>
void assemble_columns(file_mapping const& mapping,
                      std::span<size_t const> order,
                      std::vector<Column>& decoded,
                      std::vector<Column>& result,
                      int64_t rows,
                      auto make_constant,
                      auto check_stop)
{
  if (mapping.empty() || !result.empty() || rows < 0 || decoded.size() != order.size())
    throw std::invalid_argument("Invalid Paimon decoded shape");
  result.resize(mapping.size());
  for (size_t i = 0; i < order.size(); ++i) {
    check_stop();
    auto slot = order[i];
    if (slot >= mapping.size() || !std::holds_alternative<field>(mapping[slot].from) ||
        result[slot] || !decoded[i] || decoded[i]->size() != rows)
      throw std::invalid_argument("Invalid Paimon decoded column");
    result[slot] = std::move(decoded[i]);
  }
  for (size_t i = 0; i < mapping.size(); ++i) {
    check_stop();
    if (result[i]) continue;
    auto const& m = mapping[i];
    if (std::holds_alternative<field>(m.from))
      throw std::invalid_argument("Missing Paimon decoded field");
    auto part = std::get_if<partition_value>(&m.from);
    if ((!part && !std::holds_alternative<null_value>(m.from)) ||
        (part && (part->field_id != m.target.id || m.target.precision || m.target.signed_byte)) ||
        ((!part || !part->value) && !m.target.nullable))
      throw std::invalid_argument("Invalid Paimon constant");
    result[i] = make_constant(m.target, part ? part->value : std::nullopt, rows);
    if (!result[i] || result[i]->size() != rows)
      throw std::invalid_argument("Invalid Paimon constant shape");
  }
}
}  // namespace sirius::op::scan::paimon_parquet
