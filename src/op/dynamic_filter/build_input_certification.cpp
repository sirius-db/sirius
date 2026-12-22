/*
 * Copyright 2026, Sirius Contributors.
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

#include "op/dynamic_filter/build_input_certification.hpp"

#include "log/logging.hpp"
#include "op/dynamic_filter/dynamic_filter_publisher.hpp"
#include "pipeline/sirius_pipeline.hpp"  // IWYU pragma: keep

#include <cucascade/data/data_repository.hpp>

#include <stdexcept>
#include <utility>

namespace sirius::op {

void record_build_input_arrival(sirius_physical_operator const& op,
                                std::string_view port_id,
                                cucascade::data_batch& batch,
                                build_arrival_ledger& ledger)
{
  if (port_id != "default") { return; }
  auto const* port = op.try_get_port(port_id);
  if (port != nullptr && port->type == MemoryBarrierType::FULL) { ledger.record(batch); }
}

build_input_certification certify_build_input(sirius_physical_operator const& op,
                                              build_arrival_ledger& ledger)
{
  sirius_physical_operator::port const* single_port = nullptr;
  std::size_t data_port_count                       = 0;
  for (auto const& candidate : op.get_ports()) {
    if (candidate != nullptr && candidate->repo != nullptr) {
      ++data_port_count;
      single_port = candidate.get();
    }
  }

  build_input_port_facts facts{};
  facts.data_port_count = data_port_count;
  if (data_port_count == 1 && single_port != nullptr) {
    facts.single_port_is_default = (op.try_get_port("default") == single_port);
    facts.repository_partitions  = single_port->repo->num_partitions();
    facts.barrier                = single_port->type;
    facts.has_source_pipeline    = (single_port->src_pipeline != nullptr);
    facts.source_pipeline_finished =
      single_port->src_pipeline != nullptr && single_port->src_pipeline->is_pipeline_finished();
  }
  facts.has_port_directive = !op.port_directive().empty();

  auto const decision = evaluate_build_input_ports(facts);
  if (decision.is_pending()) { return build_input_certification::pending(); }
  if (!decision.is_ready_to_certify()) {
    return build_input_certification::declined(decision.decline_reason());
  }

  // Sample the final repository batch count only after observing source pipeline completion.
  auto const repository_batches = single_port->repo->size(0);
  return ledger.certify({.repository_batches = repository_batches});
}

build_input_decision decide_build_input_accumulation(sirius_physical_operator const& op,
                                                     build_arrival_ledger& ledger,
                                                     dynamic_filter_publication_session& session,
                                                     std::string_view site_label,
                                                     std::string_view decline_label)
{
  auto outcome = certify_build_input(op, ledger);
  if (outcome.is_pending()) { return build_input_decision::PENDING; }
  if (outcome.is_already_certified()) {
    throw std::logic_error(
      "[decide_build_input_accumulation] build arrival ledger was already certified");
  }
  if (outcome.is_certified()) {
    if (session.try_begin_accumulation(std::move(outcome).take_inventory())) {
      return build_input_decision::ACCUMULATING;
    }
    return build_input_decision::DECLINED;
  }
  auto const reason = outcome.decline_reason();
  session.record_certification_decline(reason);
  sirius::log::log_noexcept([&] {
    SIRIUS_LOG_INFO(
      "{} (id={}) {}: {}.",
      site_label,
      op.has_operator_id() ? op.get_operator_id() : sirius_physical_operator::invalid_operator_id,
      decline_label,
      describe_build_input_decline(reason));
  });
  return build_input_decision::DECLINED;
}

}  // namespace sirius::op
