// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/sirius_physical_operator.hpp"
#include "output/host_arrow_export.hpp"

#include <functional>
#include <memory>
#include <stop_token>

namespace cucascade {
class read_only_data_batch;
}

namespace sirius::output {
struct arrow_result_state;
}

namespace sirius::op {

/// Borrows the batch and stream for the duration of the call on the producing GPU.
using arrow_batch_observer =
  std::function<void(const cucascade::read_only_data_batch&, ::cuda::stream_ref, std::stop_token)>;

class sirius_physical_arrow_result_collector final : public sirius_physical_operator {
 public:
  sirius_physical_arrow_result_collector(duckdb::unique_ptr<sirius_physical_operator> input,
                                         std::shared_ptr<output::arrow_result_state> result,
                                         arrow_batch_observer observe,
                                         output::host_buffer_allocator allocate);

  void set_stop_token(std::stop_token stop) noexcept { stop_ = std::move(stop); }

  bool is_sink() const override { return true; }
  OrderPreservationType output_order_preservation() const override
  {
    return OrderPreservationType::NO_ORDER;
  }

  void build_pipelines(pipeline::sirius_pipeline& current,
                       pipeline::sirius_meta_pipeline& meta_pipeline) override;
  std::unique_ptr<operator_data> execute(const operator_data& data, ::cuda::stream_ref) override;
  void sink(const operator_data& data, ::cuda::stream_ref stream) override;

 private:
  std::shared_ptr<output::arrow_result_state> result_;
  arrow_batch_observer observe_;
  output::host_buffer_allocator allocate_;
  std::stop_token stop_;
};

}  // namespace sirius::op
