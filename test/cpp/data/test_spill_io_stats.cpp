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

#include "catch.hpp"
#include "data/spill_io_stats.hpp"

#include <atomic>
#include <cstdint>
#include <format>
#include <string>
#include <thread>
#include <vector>

using sirius::spill::encode_outcome;
using sirius::spill::io_stats;
using sirius::spill::io_totals;
using Tier = cucascade::memory::Tier;

// The counters are process-wide, so every check is on the difference a call makes.
TEST_CASE("spill io stats count stores by target tier in stored bytes", "[spill_io_stats]")
{
  auto& stats       = io_stats::get();
  auto const before = stats.snapshot();
  stats.record_store(Tier::HOST, 1000, 250, true, 40);
  stats.record_store(Tier::DISK, 250, 300, false, 7);  // a compressed host batch written out
  stats.record_store(Tier::DISK, 4000, 4000, false, 5);
  stats.record_store(Tier::GPU, 77, 77, true, 9);  // not a spill: ignored
  auto const after = stats.snapshot();

  CHECK(after.to_host_batches - before.to_host_batches == 1);
  CHECK(after.to_host_source_bytes - before.to_host_source_bytes == 1000);
  CHECK(after.to_host_stored_bytes - before.to_host_stored_bytes == 250);
  CHECK(after.to_disk_batches - before.to_disk_batches == 2);
  CHECK(after.to_disk_source_bytes - before.to_disk_source_bytes == 4250);
  CHECK(after.to_disk_stored_bytes - before.to_disk_stored_bytes == 4300);
  CHECK(after.compressed_batches - before.compressed_batches == 1);
  CHECK(after.compressed_input_bytes - before.compressed_input_bytes == 1000);
  CHECK(after.compressed_output_bytes - before.compressed_output_bytes == 250);
  // Every store is timed; only the compressed one is in compress_micros as well.
  CHECK(after.to_host_micros - before.to_host_micros == 40);
  CHECK(after.to_disk_micros - before.to_disk_micros == 12);
  CHECK(after.compress_micros - before.compress_micros == 40);
}

TEST_CASE("spill io stats count encodes, fallbacks, reloads and payload copies", "[spill_io_stats]")
{
  auto& stats       = io_stats::get();
  auto const before = stats.snapshot();
  stats.record_uncompressed_fallback(encode_outcome::no_headroom, 10);
  stats.record_uncompressed_fallback(encode_outcome::no_headroom, 20);
  stats.record_uncompressed_fallback(encode_outcome::tracker_busy, 50);
  stats.record_uncompressed_fallback(encode_outcome::small_saving, 30);
  // A failed attempt: the failure is counted where it happened, the fallback by its catcher.
  stats.record_encode_failure();
  stats.record_uncompressed_fallback(40);
  stats.record_compressed_store_failure();
  stats.record_compressed_store_failure();
  stats.record_uncompressed_fallback(60, 9);
  stats.record_uncompressed_fallback(70);
  stats.record_encode(100, 60);
  stats.record_encode(100, 130);
  stats.record_exchange_landing(21);
  stats.record_exchange_landing(4);
  stats.record_reload(Tier::HOST, 5, 50);
  stats.record_reload(Tier::DISK, 7, 70);
  stats.record_reload(Tier::DISK, 9, 90, 300, true);
  stats.record_reload(Tier::GPU, 1, 1);  // a move between GPUs reads nothing back
  stats.record_payload_load(Tier::HOST, 11);
  stats.record_payload_load(Tier::DISK, 13);
  auto const after = stats.snapshot();

  CHECK(after.declined_no_headroom - before.declined_no_headroom == 2);
  CHECK(after.declined_tracker_busy - before.declined_tracker_busy == 1);
  CHECK(after.declined_small_saving - before.declined_small_saving == 1);
  CHECK(after.encode_failed - before.encode_failed == 1);
  CHECK(after.compressed_store_failed - before.compressed_store_failed == 2);
  CHECK(after.uncompressed_fallback_bytes - before.uncompressed_fallback_bytes == 280);
  CHECK(after.fallback_micros - before.fallback_micros == 9);
  CHECK(after.encodes - before.encodes == 2);
  CHECK(after.encode_reserved_bytes - before.encode_reserved_bytes == 200);
  CHECK(after.encode_peak_demand_bytes - before.encode_peak_demand_bytes == 190);
  CHECK(after.encodes_over_reservation - before.encodes_over_reservation == 1);
  CHECK(after.exchange_to_host_batches - before.exchange_to_host_batches == 2);
  CHECK(after.exchange_to_host_stored_bytes - before.exchange_to_host_stored_bytes == 25);
  // A landing is not a downgrade's store.
  CHECK(after.to_host_batches == before.to_host_batches);
  CHECK(after.from_host_batches - before.from_host_batches == 1);
  CHECK(after.from_host_stored_bytes - before.from_host_stored_bytes == 5);
  CHECK(after.from_host_device_bytes - before.from_host_device_bytes == 50);
  CHECK(after.from_disk_batches - before.from_disk_batches == 2);
  CHECK(after.from_disk_stored_bytes - before.from_disk_stored_bytes == 16);
  CHECK(after.from_disk_device_bytes - before.from_disk_device_bytes == 160);
  CHECK(after.from_disk_micros - before.from_disk_micros == 300);
  CHECK(after.from_disk_compressed_batches - before.from_disk_compressed_batches == 1);
  CHECK(after.from_disk_compressed_stored_bytes - before.from_disk_compressed_stored_bytes == 9);
  CHECK(after.from_disk_compressed_micros - before.from_disk_compressed_micros == 300);
  CHECK(after.from_host_compressed_batches == before.from_host_compressed_batches);
  CHECK(after.payload_host_loads - before.payload_host_loads == 1);
  CHECK(after.payload_host_bytes - before.payload_host_bytes == 11);
  CHECK(after.payload_disk_loads - before.payload_disk_loads == 1);
  CHECK(after.payload_disk_bytes - before.payload_disk_bytes == 13);
}

TEST_CASE("spill io stats include peak demand from failed encodes", "[spill_io_stats]")
{
  auto& stats = io_stats::get();
  stats.take();
  stats.record_encode(1024, 1024);  // Fits exactly.
  // With 512 bytes live, a rejected 2048-byte request brings peak demand to 2560.
  stats.record_encode(1024, 2560);
  stats.record_encode_failure();
  auto const totals = stats.take();

  CHECK(totals.encodes == 2);
  CHECK(totals.encode_failed == 1);
  CHECK(totals.encode_reserved_bytes == 2048);
  CHECK(totals.encode_peak_demand_bytes == 3584);
  CHECK(totals.encodes_over_reservation == 1);
  CHECK(
    std::format("{}", totals).find("encode_peak_demand_bytes=3584 encodes_over_reservation=1 ") !=
    std::string::npos);
}

TEST_CASE("spill io stats take returns the counters and leaves them at zero", "[spill_io_stats]")
{
  auto& stats = io_stats::get();
  stats.take();  // whatever earlier cases recorded
  stats.record_store(Tier::HOST, 1000, 250, true, 40);
  stats.record_store(Tier::DISK, 600, 600, false, 8);
  stats.record_uncompressed_fallback(encode_outcome::small_saving, 600, 3);
  stats.record_encode_failure();
  stats.record_compressed_store_failure();
  stats.record_uncompressed_fallback(50, 4);
  stats.record_encode(100, 130);
  stats.record_exchange_landing(21);
  stats.record_reload(Tier::HOST, 250, 1000, 12, true);
  stats.record_reload(Tier::DISK, 600, 600, 5);
  stats.record_payload_load(Tier::HOST, 11);
  stats.record_payload_load(Tier::DISK, 13);

  io_totals expected;
  expected.to_host_batches                   = 1;
  expected.to_host_source_bytes              = 1000;
  expected.to_host_stored_bytes              = 250;
  expected.to_host_micros                    = 40;
  expected.to_disk_batches                   = 1;
  expected.to_disk_source_bytes              = 600;
  expected.to_disk_stored_bytes              = 600;
  expected.to_disk_micros                    = 8;
  expected.compressed_batches                = 1;
  expected.compressed_input_bytes            = 1000;
  expected.compressed_output_bytes           = 250;
  expected.compress_micros                   = 40;
  expected.declined_small_saving             = 1;
  expected.encode_failed                     = 1;
  expected.compressed_store_failed           = 1;
  expected.uncompressed_fallback_bytes       = 650;
  expected.fallback_micros                   = 7;
  expected.encodes                           = 1;
  expected.encode_reserved_bytes             = 100;
  expected.encode_peak_demand_bytes          = 130;
  expected.encodes_over_reservation          = 1;
  expected.exchange_to_host_batches          = 1;
  expected.exchange_to_host_stored_bytes     = 21;
  expected.from_host_batches                 = 1;
  expected.from_host_stored_bytes            = 250;
  expected.from_host_device_bytes            = 1000;
  expected.from_host_micros                  = 12;
  expected.from_host_compressed_batches      = 1;
  expected.from_host_compressed_stored_bytes = 250;
  expected.from_host_compressed_micros       = 12;
  expected.from_disk_batches                 = 1;
  expected.from_disk_stored_bytes            = 600;
  expected.from_disk_device_bytes            = 600;
  expected.from_disk_micros                  = 5;
  expected.payload_host_loads                = 1;
  expected.payload_host_bytes                = 11;
  expected.payload_disk_loads                = 1;
  expected.payload_disk_bytes                = 13;

  CHECK(stats.take() == expected);
  CHECK(stats.snapshot() == io_totals{});
  CHECK(stats.take() == io_totals{});
}

TEST_CASE("spill io stats lose nothing between concurrent recorders and take", "[spill_io_stats]")
{
  constexpr std::uint64_t recorders = 4;
  constexpr std::uint64_t rounds    = 20'000;
  auto& stats                       = io_stats::get();
  stats.take();

  // One take is not a consistent cut, so a batch and its bytes can land in two takes. Their
  // sums over all takes are exact.
  io_totals sum;
  auto const add = [&sum](io_totals const& t) {
    sum.to_host_batches += t.to_host_batches;
    sum.to_host_source_bytes += t.to_host_source_bytes;
    sum.to_host_stored_bytes += t.to_host_stored_bytes;
    sum.to_host_micros += t.to_host_micros;
    sum.to_disk_batches += t.to_disk_batches;
    sum.to_disk_stored_bytes += t.to_disk_stored_bytes;
    sum.from_disk_batches += t.from_disk_batches;
    sum.from_disk_stored_bytes += t.from_disk_stored_bytes;
    sum.from_disk_device_bytes += t.from_disk_device_bytes;
  };

  std::atomic<std::uint64_t> running{recorders};
  std::vector<std::thread> threads;
  for (std::uint64_t r = 0; r < recorders; ++r) {
    threads.emplace_back([&stats, &running] {
      for (std::uint64_t i = 0; i < rounds; ++i) {
        stats.record_store(Tier::HOST, 8, 3, false, 2);
        stats.record_store(Tier::DISK, 3, 5, false);
        stats.record_reload(Tier::DISK, 5, 8);
      }
      running.fetch_sub(1);
    });
  }
  while (running.load() != 0) {
    add(stats.take());
  }
  for (auto& thread : threads) {
    thread.join();
  }
  add(stats.take());

  auto const events = recorders * rounds;
  CHECK(sum.to_host_batches == events);
  CHECK(sum.to_host_source_bytes == 8 * events);
  CHECK(sum.to_host_stored_bytes == 3 * events);
  CHECK(sum.to_host_micros == 2 * events);
  CHECK(sum.to_disk_batches == events);
  CHECK(sum.to_disk_stored_bytes == 5 * events);
  CHECK(sum.from_disk_batches == events);
  CHECK(sum.from_disk_stored_bytes == 5 * events);
  CHECK(sum.from_disk_device_bytes == 8 * events);
  CHECK(stats.snapshot() == io_totals{});
}

TEST_CASE("spill io stats format every counter as key=value", "[spill_io_stats]")
{
  sirius::spill::io_totals totals;
  totals.to_disk_stored_bytes          = 123456;
  totals.to_disk_micros                = 31;
  totals.compressed_store_failed       = 2;
  totals.exchange_to_host_stored_bytes = 4096;
  totals.from_disk_batches             = 7;
  totals.from_disk_compressed_micros   = 99;
  totals.payload_disk_bytes            = 17;
  auto const line                      = std::format("{}", totals);
  CHECK(line.find("to_disk_stored_bytes=123456 ") != std::string::npos);
  CHECK(line.find("to_host_micros=0 ") != std::string::npos);
  CHECK(line.find("to_disk_micros=31 ") != std::string::npos);
  CHECK(line.find("encode_failed=0 compressed_store_failed=2 ") != std::string::npos);
  CHECK(line.find("exchange_to_host_batches=0 ") != std::string::npos);
  CHECK(line.find("exchange_to_host_stored_bytes=4096 ") != std::string::npos);
  CHECK(line.find("from_disk_batches=7 ") != std::string::npos);
  CHECK(line.find("to_host_batches=0 ") == 0);
  CHECK(line.find("from_disk_compressed_micros=99 payload_host_loads=0 ") != std::string::npos);
  CHECK(line.ends_with("payload_disk_bytes=17"));
}
