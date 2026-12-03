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

// The exchange transport over NIXL: two workers in one process, and (hidden, launched by
// scripts/distributed_test_nixl.sh) one worker per process and GPU.

#include "catch.hpp"
#include "exchange/exchange_runtime.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/nixl_fabric.hpp"
#include "exchange/transport_test_utils.hpp"
#include "sirius/exception.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace sirius::test::exchange_utils;
using sirius::exchange::frame_ring;
using sirius::exchange::nixl_fabric;

/// One worker: its rings, NIXL fabric, transport and what it received.
struct nixl_worker {
  frame_ring send;
  frame_ring recv;
  std::unique_ptr<nixl_fabric> fab;
  received got;
  std::unique_ptr<transport> t;

  nixl_worker(nixl_fabric::config cfg, std::size_t frame_bytes)
    : send(4, frame_bytes), recv(4 * static_cast<std::uint32_t>(cfg.peers.size() - 1), frame_bytes)
  {
    fab = std::make_unique<nixl_fabric>(std::move(cfg), send, recv);
  }

  void start()
  {
    t = std::make_unique<transport>(*fab, send, recv, *env().gpu, env().host, recording(got));
  }

  ~nixl_worker() { t.reset(); }
};

/// Closes stream @p barrier to every worker and waits for every worker's: past it, no worker still
/// needs anything from another.
void barrier(nixl_worker& r, stream_id barrier)
{
  for (worker_t to = 0; to < r.t->world_size(); ++to) {
    r.t->close(barrier, to);
  }
  REQUIRE(r.got.wait_for([&] {
    if (r.got.error) { return true; }
    for (worker_t from = 0; from < r.t->world_size(); ++from) {
      if (!r.got.ended.contains({from, barrier})) { return false; }
    }
    return true;
  }));
  REQUIRE_FALSE(r.got.error);
}

/// A free port below the ephemeral range: an ephemeral one could be taken as the source port of
/// a peer's outgoing connection before NIXL's listener binds it.
int free_port()
{
  static std::mt19937 rng{std::random_device{}()};
  for (int attempt = 0; attempt < 100; ++attempt) {
    int const port = 20000 + static_cast<int>(rng() % 10000);
    int const fd   = ::socket(AF_INET, SOCK_STREAM, 0);
    REQUIRE(fd >= 0);
    sockaddr_in at{};
    at.sin_family      = AF_INET;
    at.sin_addr.s_addr = htonl(INADDR_ANY);
    at.sin_port        = htons(static_cast<std::uint16_t>(port));
    bool const bound   = ::bind(fd, reinterpret_cast<sockaddr*>(&at), sizeof(at)) == 0;
    ::close(fd);
    if (bound) { return port; }
  }
  FAIL("no free port in [20000, 30000)");
  return 0;
}

/// Two distinct free_port()s as 127.0.0.1 addresses: the second is redrawn while it matches.
std::vector<std::string> two_free_peers()
{
  int const first = free_port();
  int second      = free_port();
  while (second == first) {
    second = free_port();
  }
  return {"127.0.0.1:" + std::to_string(first), "127.0.0.1:" + std::to_string(second)};
}

/// SIRIUS_EXCHANGE_HOST_STAGING for the hidden one-worker-per-process tests (default auto).
nixl_fabric::host_staging staging_from_env()
{
  auto const* value = std::getenv("SIRIUS_EXCHANGE_HOST_STAGING");
  return sirius::exchange::parse_host_staging(value != nullptr ? value : "auto");
}

/// Records what one stream's receiver is handed into @p got.
struct recording_inbound : sirius::exchange::inbound {
  recording_inbound(received& got, stream_id stream) : got(got), stream(stream) {}
  void on_batch(worker_t from, std::uint64_t, std::shared_ptr<cucascade::data_batch> data) override
  {
    auto d = digest(data);
    std::lock_guard lock{got.mutex};
    got.batches[{from, stream}].push_back(std::move(d));
    got.changed.notify_all();
  }
  void on_end(worker_t from) override
  {
    std::lock_guard lock{got.mutex};
    got.ended.insert({from, stream});
    got.changed.notify_all();
  }
  void on_error(std::exception_ptr error) override
  {
    std::lock_guard lock{got.mutex};
    got.error = error;
    got.changed.notify_all();
  }
  received& got;
  stream_id stream;
};

/// Two workers in this process, both on its GPU, connected with @p staging.
std::pair<std::unique_ptr<nixl_worker>, std::unique_ptr<nixl_worker>> two_workers(
  nixl_fabric::host_staging staging)
{
  auto const peers = two_free_peers();
  auto config      = [&](worker_t worker) {
    nixl_fabric::config cfg{worker, peers};
    cfg.staging = staging;
    return cfg;
  };
  // Each constructor waits for the other's hello.
  std::unique_ptr<nixl_worker> r0;
  std::exception_ptr r0_error;
  std::thread other([&] {
    try {
      r0 = std::make_unique<nixl_worker>(config(0), 64 * KiB);
    } catch (...) {
      r0_error = std::current_exception();
    }
  });
  std::unique_ptr<nixl_worker> r1;
  try {
    r1 = std::make_unique<nixl_worker>(config(1), 64 * KiB);
  } catch (...) {
    other.join();
    throw;
  }
  other.join();
  if (r0_error) { std::rethrow_exception(r0_error); }
  return {std::move(r0), std::move(r1)};
}

/// UCX as a launcher gives it to a worker (scripts/launcher_env.sh), on the loopback interface the
/// workers of one process listen on, for as long as this lives. Left to itself UCX opens every NIC
/// of the host for each backend, and on a multi-rail host the workers may then not connect. A
/// value that is already exported stays.
class launcher_ucx_env {
 public:
  launcher_ucx_env()
  {
    set("UCX_TLS", "cuda_copy,cuda_ipc,tcp,self");
    set("UCX_NET_DEVICES", "lo");
  }
  ~launcher_ucx_env()
  {
    for (auto const* name : _set) {
      ::unsetenv(name);
    }
  }
  launcher_ucx_env(launcher_ucx_env const&)            = delete;
  launcher_ucx_env& operator=(launcher_ucx_env const&) = delete;

 private:
  void set(char const* name, char const* value)
  {
    if (std::getenv(name) != nullptr) { return; }
    ::setenv(name, value, 1);
    _set.push_back(name);
  }
  std::vector<char const*> _set;
};

}  // namespace

TEST_CASE("two workers in one process exchange batches over NIXL or through host staging",
          "[exchange][nixl]")
{
  launcher_ucx_env const ucx;
  // Host staging: frames go device to host into the peer's shared-memory mirror, then host to
  // device.
  auto const staging =
    GENERATE(nixl_fabric::host_staging::never, nixl_fabric::host_staging::always);
  auto [r0, r1]     = two_workers(staging);
  bool const staged = staging == nixl_fabric::host_staging::always;
  REQUIRE(r0->fab->host_staged(1) == staged);
  REQUIRE(r1->fab->host_staged(0) == staged);
  r0->start();
  r1->start();

  send_all(*r0->t, {1, 2}, 2, 20'000);
  send_all(*r1->t, {1, 2}, 2, 20'000);
  check_all(r0->got, 0, 2, {1, 2}, 2, 20'000);
  check_all(r1->got, 1, 2, {1, 2}, 2, 20'000);
}

TEST_CASE("a fabric that cannot reach its peer leaves nothing in /dev/shm", "[exchange][nixl]")
{
  launcher_ucx_env const ucx;
  nixl_fabric::config cfg{0, two_free_peers()};
  cfg.connect_timeout = std::chrono::milliseconds{500};
  cfg.staging         = nixl_fabric::host_staging::always;
  frame_ring send(4, 64 * KiB);
  frame_ring recv(4, 64 * KiB);
  auto const mirror = "/dev/shm/sirius-exchange-" + std::to_string(::getpid()) + "-0";
  CHECK_THROWS_AS(nixl_fabric(cfg, send, recv), sirius::internal_exception);
  CHECK_FALSE(std::filesystem::exists(mirror));
}

TEST_CASE(
  "a NIXL fabric refuses an address that is not host:port, a worker out of range, and a "
  "listen port in use",
  "[exchange][nixl]")
{
  // Each is refused before any connection, so no peer is needed; the timeout bounds a miss.
  frame_ring send(4, 64 * KiB);
  frame_ring recv(4, 64 * KiB);
  auto const mine   = "127.0.0.1:" + std::to_string(free_port());
  auto const config = [](worker_t worker, std::vector<std::string> peers) {
    nixl_fabric::config cfg{worker, std::move(peers)};
    cfg.connect_timeout = std::chrono::milliseconds{500};
    return cfg;
  };
  for (std::string const bad :
       {"127.0.0.1", "127.0.0.1:", "127.0.0.1:27000x", "127.0.0.1:0", "127.0.0.1:70000"}) {
    CHECK_THROWS_AS(nixl_fabric(config(0, {mine, bad}), send, recv),
                    sirius::invalid_input_exception);
  }
  CHECK_THROWS_AS(nixl_fabric(config(2, {mine, mine}), send, recv),
                  sirius::invalid_input_exception);
  CHECK_THROWS_AS(nixl_fabric(config(0, {}), send, recv), sirius::invalid_input_exception);

  int const port = free_port();
  int const fd   = ::socket(AF_INET, SOCK_STREAM, 0);
  REQUIRE(fd >= 0);
  sockaddr_in at{};
  at.sin_family      = AF_INET;
  at.sin_addr.s_addr = htonl(INADDR_ANY);
  at.sin_port        = htons(static_cast<std::uint16_t>(port));
  REQUIRE(::bind(fd, reinterpret_cast<sockaddr*>(&at), sizeof(at)) == 0);
  REQUIRE(::listen(fd, 1) == 0);
  auto const taken = config(0, {"127.0.0.1:" + std::to_string(port), mine});
  CHECK_THROWS_AS(nixl_fabric(taken, send, recv), sirius::invalid_input_exception);
  CHECK_THROWS_WITH(nixl_fabric(taken, send, recv), Catch::Matchers::ContainsSubstring("in use"));
  ::close(fd);
}

TEST_CASE("two workers connect through make_nixl_exchange and exchange a batch", "[exchange][nixl]")
{
  launcher_ucx_env const ucx;
  using sirius::exchange::exchange_service;
  auto const peers = two_free_peers();
  sirius::exchange::nixl_exchange_options const opts{
    .frame_bytes = 64 * KiB, .send_frames = 4, .recv_frames_per_peer = 4};
  // Each waits for the other's hello.
  std::shared_ptr<exchange_service> s0;
  std::exception_ptr s0_error;
  std::thread other([&] {
    try {
      s0 = sirius::exchange::make_nixl_exchange(0, peers, *env().gpu, env().host, opts);
    } catch (...) {
      s0_error = std::current_exception();
    }
  });
  std::shared_ptr<exchange_service> s1;
  try {
    s1 = sirius::exchange::make_nixl_exchange(1, peers, *env().gpu, env().host, opts);
  } catch (...) {
    other.join();
    throw;
  }
  other.join();
  if (s0_error) { std::rethrow_exception(s0_error); }

  stream_id const stream = sirius::exchange::make_stream_id(1, 1);
  std::vector<std::shared_ptr<exchange_service>> services{s0, s1};
  std::vector<received> got(2);
  for (worker_t r = 0; r < 2; ++r) {
    services[r]->attach(stream, std::make_shared<recording_inbound>(got[r], stream));
  }
  for (worker_t r = 0; r < 2; ++r) {
    services[r]->send(stream, 1 - r, exchange_batch(r, 1 - r, stream, 0, 20'000));
    services[r]->close(stream, 1 - r);
  }
  for (worker_t r = 0; r < 2; ++r) {
    auto& g = got[r];
    REQUIRE(g.wait_for([&] { return g.error != nullptr || !g.ended.empty(); }));
    std::lock_guard lock{g.mutex};
    REQUIRE_FALSE(g.error);
    CHECK(g.batches[{1 - r, stream}] ==
          std::vector<table_digest>{digest(exchange_batch(1 - r, r, stream, 0, 20'000))});
  }
  // The last reference tears down the service, then the fabric and the rings.
  services.clear();
  s0.reset();
  s1.reset();
}

TEST_CASE("one worker per process exchanges batches over NIXL", "[.][nixl_multiprocess]")
{
  auto const* worker = std::getenv("SIRIUS_EXCHANGE_WORKER");
  auto const* peers  = std::getenv("SIRIUS_EXCHANGE_PEERS");
  REQUIRE(worker != nullptr);
  REQUIRE(peers != nullptr);
  nixl_fabric::config cfg;
  cfg.worker = static_cast<worker_t>(std::stoul(worker));
  std::stringstream list{peers};
  for (std::string peer; std::getline(list, peer, ',');) {
    cfg.peers.push_back(peer);
  }
  auto const world = static_cast<worker_t>(cfg.peers.size());
  cfg.staging      = staging_from_env();

  // 1 MiB frames; batches of about 7 MiB take several.
  nixl_worker r(cfg, MiB);
  r.start();
  send_all(*r.t, {1, 2}, 3, 200'000);
  check_all(r.got, cfg.worker, world, {1, 2}, 3, 200'000);
  barrier(r, 99);
}

TEST_CASE("one worker per process measures exchange bandwidth", "[.][nixl_bandwidth]")
{
  // Every worker sends the same number of large batches to every other worker at once, as a shuffle
  // does, through the transport with the runtime's ring sizes, and reports what it received per
  // second. SIRIUS_EXCHANGE_HOST_STAGING picks the path.
  auto const* worker = std::getenv("SIRIUS_EXCHANGE_WORKER");
  auto const* peers  = std::getenv("SIRIUS_EXCHANGE_PEERS");
  REQUIRE(worker != nullptr);
  REQUIRE(peers != nullptr);
  nixl_fabric::config cfg;
  cfg.worker = static_cast<worker_t>(std::stoul(worker));
  std::stringstream list{peers};
  for (std::string peer; std::getline(list, peer, ',');) {
    cfg.peers.push_back(peer);
  }
  cfg.staging      = staging_from_env();
  auto const world = static_cast<worker_t>(cfg.peers.size());
  sirius::exchange::nixl_exchange_options const ring_opts{};
  frame_ring send(ring_opts.send_frames, ring_opts.frame_bytes);
  frame_ring recv(ring_opts.recv_frames_per_peer * (world - 1), ring_opts.frame_bytes);
  nixl_fabric fab(cfg, send, recv);

  std::mutex mutex;
  std::condition_variable changed;
  std::size_t batches = 0;
  // Ends per stream: a fast peer's barrier end (stream 99) can arrive before a slow peer's data
  // end.
  std::map<stream_id, std::size_t> ended;
  std::exception_ptr error;
  transport t(fab,
              send,
              recv,
              *env().gpu,
              env().host,
              {[&](stream_id, worker_t, std::uint64_t, std::shared_ptr<cucascade::data_batch>) {
                 std::lock_guard lock{mutex};
                 ++batches;
                 changed.notify_all();
               },
               [&](stream_id stream, worker_t) {
                 std::lock_guard lock{mutex};
                 ++ended[stream];
                 changed.notify_all();
               },
               [&](std::exception_ptr e) {
                 std::lock_guard lock{mutex};
                 error = e;
                 changed.notify_all();
               },
               [&](std::uint64_t, worker_t, std::string what) {
                 std::lock_guard lock{mutex};
                 error = std::make_exception_ptr(std::runtime_error(what));
                 changed.notify_all();
               }},
              // The test GPU space holds 1 GiB: keep queued batches well inside it.
              transport::options{.max_queued_bytes = 256 * MiB});

  // About 38 MB per batch (the test GPU space is small); 96 batches to each peer.
  auto table          = sample_table(1'000'000);
  std::size_t batch_b = 0;
  for (cudf::size_type c = 0; c < table->num_columns(); ++c) {
    batch_b += table->get_column(c).alloc_size();
  }
  // Sent to every peer, every time: the transport only reads it, and the timing then leaves out
  // building batches.
  auto const batch   = gpu_batch(std::move(table));
  int const per_peer = 96;
  auto const start   = std::chrono::steady_clock::now();
  for (int i = 0; i < per_peer; ++i) {
    for (worker_t to = 0; to < world; ++to) {
      if (to == cfg.worker) { continue; }
      t.send(1, to, batch);
    }
  }
  for (worker_t to = 0; to < world; ++to) {
    if (to != cfg.worker) { t.close(1, to); }
  }
  {
    std::unique_lock lock{mutex};
    REQUIRE(changed.wait_for(
      lock, std::chrono::minutes{10}, [&] { return error != nullptr || ended[1] == world - 1; }));
    REQUIRE_FALSE(error);
    REQUIRE(batches == static_cast<std::size_t>(per_peer) * (world - 1));
  }
  auto const seconds =
    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  double const gb = static_cast<double>(batch_b) * per_peer * (world - 1) / 1e9;
  std::printf("BANDWIDTH worker %u: received %.2f GB from %u peers in %.2f s: %.2f GB/s (%s)\n",
              cfg.worker,
              gb,
              world - 1,
              seconds,
              gb / seconds,
              fab.host_staged((cfg.worker + 1) % world) ? "host-staged" : "NIXL");
  // Every worker must have taken its batches before any tears down its fabric.
  for (worker_t to = 0; to < world; ++to) {
    t.close(99, to);
  }
  std::unique_lock lock{mutex};
  REQUIRE(changed.wait_for(
    lock, std::chrono::minutes{2}, [&] { return error != nullptr || ended[99] == world; }));
  REQUIRE_FALSE(error);
}
