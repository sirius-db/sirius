// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/lake/lake_position_deletes.hpp"
#include "utils/cuda_status_fault.hpp"
#include "utils/lake_position_fixture.hpp"

#include <cuda_runtime_api.h>

#include <optional>
#include <thread>
#include <vector>

namespace {

struct hook_observation {
  std::thread::id tid{};
  std::uint64_t hits              = 0;
  bool arm_error                  = false;
  std::uint64_t validated         = 0;
  std::uint64_t decode_starts     = 0;
  std::uint64_t chunks_decoded    = 0;
  std::uint64_t peak_host_bytes   = 0;
  std::uint64_t live_work_bytes   = 0;
  std::uint64_t live_host_bytes   = 0;
  std::uint64_t live_device_bytes = 0;
  std::uint64_t installs          = 0;
  std::uint64_t first_claims      = 0;
  std::uint64_t fences_released   = 0;
};

void snapshot_observer(lake::preparation_observer const& seen, hook_observation& out) noexcept
{
  out.tid               = std::this_thread::get_id();
  out.validated         = seen.sidecars_validated.load();
  out.decode_starts     = seen.decode_starts.load();
  out.chunks_decoded    = seen.chunks_decoded.load();
  out.peak_host_bytes   = seen.peak_host_bytes.load();
  out.live_work_bytes   = seen.live_work_bytes.load();
  out.live_host_bytes   = seen.live_host_bytes.load();
  out.live_device_bytes = seen.live_device_bytes.load();
  out.installs          = seen.installs.load();
  out.first_claims      = seen.first_claims.load();
  out.fences_released   = seen.fences_released.load();
  ++out.hits;
}

struct isolated_fixture : sirius::test::scoped_sirius_disable, fixture {};

TEST_CASE_METHOD(
  isolated_fixture,
  "Position delete final publication wait and cleanup faults preserve terminal state",
  "[cuda_status_fault][lake_deletes][lake_final_wait]")
{
  using fault            = sirius::test::scoped_cuda_status_fault;
  auto const caller_tid  = std::this_thread::get_id();
  auto const small_data  = data("ten", 100, 10);
  auto const small_side  = side("positions", {{small_data, 0}, {small_data, 7}, {small_data, 9}});
  target const small_tgt = {small_data, "", {0}, {}};

  for (auto const op : {std::optional<fault::operation>{fault::synchronize_stream},
                        std::optional<fault::operation>{fault::synchronize_stream_unjoined},
                        std::optional<fault::operation>{std::nullopt}}) {
    auto seen = std::make_shared<lake::preparation_observer>();
    auto f    = built({small_tgt}, {small_side});
    ffi::testing::set_lake_preparation_observer(*f, seen);
    hook_observation obs;
    std::optional<fault> injected;
    seen->before_final_wait = [&]() noexcept {
      snapshot_observer(*seen, obs);
      if (!op) return;
      try {
        injected.emplace(*op, cudaErrorUnknown);
      } catch (...) {
        obs.arm_error = true;
      }
    };

    if (op) {
      refuses([&](auto& s) { f->prepare(s); }, C::failed, "lake_internal", P::preparation);
      CHECK(obs.tid == caller_tid);
      CHECK(obs.hits == 1);
      CHECK_FALSE(obs.arm_error);
      CHECK(obs.validated == 1);
      CHECK(obs.decode_starts == 1);
      CHECK(obs.chunks_decoded == 1);
      CHECK(obs.peak_host_bytes == 24);
      CHECK(obs.live_work_bytes > 0);
      CHECK(obs.live_host_bytes > 0);
      CHECK(obs.live_device_bytes > 0);
      CHECK(obs.installs == 0);
      CHECK(obs.first_claims == 0);
      CHECK(obs.fences_released == 0);
      REQUIRE(injected.has_value());
      CHECK(injected->consumed());
      CHECK_FALSE(injected->invalid_join());
      if (*op == fault::synchronize_stream_unjoined) {
        CHECK(injected->observed_stream_count() == 1);
        CHECK(injected->all_submitted_streams_joined());
      }
      // Disarm on the preparing thread before replay or unrelated teardown.
      injected.reset();

      CHECK(seen->installs.load() == 0);
      CHECK(seen->first_claims.load() == 0);
      CHECK(seen->fences_released.load() == 1);
      CHECK(seen->live_work_bytes.load() == 0);
      CHECK(seen->live_host_bytes.load() == 0);
      CHECK(seen->live_device_bytes.load() == 0);
      CHECK(seen->peak_work_bytes.load() > 0);
      CHECK(seen->peak_work_bytes.load() <= lake::position_limits{}.host_work_bytes);
      CHECK(seen->peak_host_bytes.load() == 24);
      CHECK(seen->peak_device_bytes.load() > 0);
      CHECK(seen->peak_device_bytes.load() <= lake::position_limits{}.device_work_bytes);
      CHECK(seen->reader_starts.load() == 1);

      refuses([&](auto& s) { f->prepare(s); }, C::failed, "lake_internal", P::preparation);
      refuses([&](auto& s) { f->run(s); }, C::failed, "lake_internal", P::preparation);
      owner<ArrowArrayStream> output;
      refuses(
        [&](auto& s) { f->result_to_arrow(reinterpret_cast<std::uintptr_t>(&output.value), s); },
        C::failed,
        "lake_internal",
        P::preparation);
      CHECK(seen->reader_starts.load() == 1);
      CHECK(seen->installs.load() == 0);
      CHECK(seen->first_claims.load() == 0);
      CHECK(obs.hits == 1);
    } else {
      success("prepare", [&](auto& s) { f->prepare(s); });
      CHECK(obs.tid == caller_tid);
      CHECK(obs.hits == 1);
      CHECK(obs.validated == 1);
      CHECK(obs.decode_starts == 1);
      CHECK(obs.chunks_decoded == 1);
      CHECK(obs.peak_host_bytes == 24);
      CHECK(obs.live_work_bytes > 0);
      CHECK(obs.live_host_bytes > 0);
      CHECK(obs.live_device_bytes > 0);
      CHECK(obs.installs == 0);
      CHECK(obs.first_claims == 0);
      CHECK(obs.fences_released == 0);
      CHECK(seen->installs.load() == 1);
      CHECK(seen->fences_released.load() == 1);
      CHECK(seen->live_work_bytes.load() == 0);
      CHECK(seen->live_device_bytes.load() == 0);
      CHECK(seen->live_host_bytes.load() > 0);
      success("run", [&](auto& s) { f->run(s); });
      CHECK(seen->first_claims.load() == 1);
      CHECK(exported(*f, false) == ids{113, 126, 139, 152, 165, 178, 204});
    }
    CHECK(cudaGetLastError() == cudaSuccess);
  }

  {
    auto const big_data = data("big", 0, 7000);
    std::vector<side_row> pairs;
    pairs.reserve(6200);
    for (int i = 0; i < 6200; ++i)
      pairs.emplace_back(big_data, i);
    auto const many_side = side("many", pairs);
    REQUIRE(groups(many_side.path).size() >= 3);
    target const big_tgt{big_data, "", {0}, {}};

    auto seen = std::make_shared<lake::preparation_observer>();
    auto f    = built({big_tgt}, {many_side});
    ffi::testing::set_lake_preparation_observer(*f, seen);
    ffi::testing::fail_lake_sidecar_read_at(*f, 1);

    hook_observation chunk_obs;
    std::uint64_t final_hook_hits = 0;
    std::optional<fault> injected;
    seen->before_final_wait = [&]() noexcept { ++final_hook_hits; };
    seen->after_chunk       = [&](std::uint64_t chunk) noexcept {
      if (chunk != 0) return;
      snapshot_observer(*seen, chunk_obs);
      try {
        injected.emplace(fault::synchronize_stream_unjoined, cudaErrorUnknown);
      } catch (...) {
        chunk_obs.arm_error = true;
      }
    };

    refuses([&](auto& s) { f->prepare(s); }, C::failed, "lake_io", P::preparation);
    CHECK(chunk_obs.tid == caller_tid);
    CHECK(chunk_obs.hits == 1);
    CHECK_FALSE(chunk_obs.arm_error);
    CHECK(chunk_obs.validated == 1);
    CHECK(chunk_obs.decode_starts == 1);
    CHECK(chunk_obs.chunks_decoded == 1);
    CHECK(chunk_obs.live_work_bytes > 0);
    CHECK(chunk_obs.live_host_bytes > 0);
    CHECK(chunk_obs.live_device_bytes > 0);
    CHECK(final_hook_hits == 0);
    CHECK(seen->sidecars_validated.load() == 1);
    CHECK(seen->footer_reads.load() == 1);
    CHECK(seen->payload_reads.load() == 2);
    CHECK(seen->decode_starts.load() == 2);
    CHECK(seen->chunks_decoded.load() == 1);
    REQUIRE(injected.has_value());
    CHECK(injected->consumed());
    CHECK(injected->observed_stream_count() == 1);
    CHECK(injected->all_submitted_streams_joined());
    CHECK_FALSE(injected->invalid_join());
    injected.reset();

    CHECK(seen->installs.load() == 0);
    CHECK(seen->first_claims.load() == 0);
    CHECK(seen->fences_released.load() == 1);
    CHECK(seen->live_work_bytes.load() == 0);
    CHECK(seen->live_host_bytes.load() == 0);
    CHECK(seen->live_device_bytes.load() == 0);
    CHECK(seen->peak_work_bytes.load() > 0);
    CHECK(seen->peak_work_bytes.load() <= lake::position_limits{}.host_work_bytes);
    CHECK(seen->peak_host_bytes.load() == 0);
    CHECK(seen->peak_device_bytes.load() > 0);
    CHECK(seen->peak_device_bytes.load() <= lake::position_limits{}.device_work_bytes);
    CHECK(seen->reader_starts.load() == 1);

    refuses([&](auto& s) { f->prepare(s); }, C::failed, "lake_io", P::preparation);
    refuses([&](auto& s) { f->run(s); }, C::failed, "lake_io", P::preparation);
    owner<ArrowArrayStream> output;
    refuses(
      [&](auto& s) { f->result_to_arrow(reinterpret_cast<std::uintptr_t>(&output.value), s); },
      C::failed,
      "lake_io",
      P::preparation);
    CHECK(seen->reader_starts.load() == 1);
    CHECK(seen->installs.load() == 0);
    CHECK(seen->first_claims.load() == 0);
    CHECK(final_hook_hits == 0);
    CHECK(cudaGetLastError() == cudaSuccess);
  }
}

}  // namespace
