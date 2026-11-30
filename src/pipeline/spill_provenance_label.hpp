/*
 * Copyright 2025, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "data/spill_provenance.hpp"
#include "op/sirius_physical_operator.hpp"
#include "pipeline/sirius_pipeline.hpp"

#include <string>
#include <vector>

namespace sirius::spill_provenance {

/**
 * @brief Label a producer pipeline by how cheaply its output could be regenerated from a scan.
 *
 * - `scan_streaming`: GPU_SCAN followed only by FILTER/PROJECTION; each output batch is a pure
 *   function of one scan split.
 * - `scan_partitioned`: the same, ending in PARTITION; each output batch is one partition of one
 *   split, so regenerating one batch re-reads the whole split.
 * - `other`: anything else (aggregates, joins, concats, sorts, ...).
 */
inline std::string pipeline_label(pipeline::sirius_pipeline const& p)
{
  std::vector<op::sirius_physical_operator const*> chain;
  auto add = [&](op::sirius_physical_operator const* op) {
    if (op == nullptr) { return; }
    for (auto const* seen : chain) {
      if (seen == op) { return; }
    }
    chain.push_back(op);
  };
  add(p.get_source().get());
  for (auto const& op : p.get_operators()) {
    add(&op.get());
  }
  add(p.get_sink().get());

  std::string ops;
  for (auto const* op : chain) {
    if (!ops.empty()) { ops += ">"; }
    ops += op->get_name();
  }

  using T         = op::SiriusPhysicalOperatorType;
  auto streaming  = [](T t) { return t == T::FILTER || t == T::PROJECTION; };
  std::string cls = "other";
  if (!chain.empty() && chain.front()->type == T::GPU_SCAN) {
    bool all_streaming = true;
    for (std::size_t i = 1; i < chain.size(); ++i) {
      if (!streaming(chain[i]->type)) { all_streaming = false; }
    }
    if (all_streaming) {
      cls = "scan_streaming";
    } else {
      bool partitioned = chain.back()->type == T::PARTITION;
      for (std::size_t i = 1; i + 1 < chain.size(); ++i) {
        if (!streaming(chain[i]->type)) { partitioned = false; }
      }
      if (partitioned) { cls = "scan_partitioned"; }
    }
  }
  return cls + ": " + ops;
}

}  // namespace sirius::spill_provenance
