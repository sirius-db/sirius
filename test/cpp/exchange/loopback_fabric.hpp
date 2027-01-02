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

#pragma once

#include "exchange/fabric.hpp"
#include "sirius/exception.hpp"

#include <rmm/cuda_stream.hpp>
#include <rmm/detail/error.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace sirius::test::exchange_utils {

using sirius::exchange::fabric;
using sirius::exchange::fabric_notification;
using sirius::exchange::frame_ring;
using sirius::exchange::worker_t;

/**
 * @brief The workers of an exchange in one process: a write is a device-to-device copy between
 * their rings, and a notification goes in the peer's inbox once the copy is done.
 */
class loopback_hub {
 public:
  enum class write_completion { normal, on_sender_shutdown, on_both_shutdown };

  struct options {
    /// Deliver each poll's notifications in a random order.
    bool shuffle = false;
    /// Deliver notifications only every this many polls, so several arrive together.
    unsigned deliver_every = 1;
    /// Fail every write after this many succeeded.
    std::optional<std::uint64_t> fail_after_writes;
    /// The most bytes one write may carry, as fabric::max_write_bytes() reports it.
    std::optional<std::size_t> max_write_bytes;
    /// Hold even failed writes pending until the sender, or both endpoints, poll during shutdown.
    write_completion complete_writes = write_completion::normal;
    std::size_t notification_bytes   = UINT32_MAX;
  };

  loopback_hub(worker_t world, options opts)
    : _opts(opts), _inboxes(world), _recv(world, nullptr), _shutdown_polled(world)
  {
  }
  explicit loopback_hub(worker_t world) : loopback_hub(world, options{}) {}

  /// The most bytes one write has carried.
  [[nodiscard]] std::size_t largest_write() const noexcept { return _largest_write.load(); }

  [[nodiscard]] std::size_t completed_writes() const noexcept { return _completed_writes.load(); }

  std::unique_ptr<fabric> attach(worker_t worker, frame_ring& send, frame_ring& recv)
  {
    std::lock_guard lock{_mutex};
    _recv[worker] = &recv;
    return std::make_unique<endpoint>(*this, worker, send);
  }

  /// Inject a notification, including a forged sender for malformed-input tests.
  void deliver(worker_t to, fabric_notification n)
  {
    std::lock_guard lock{_mutex};
    _inboxes.at(to).push_back(std::move(n));
  }

 private:
  class endpoint : public fabric {
   public:
    endpoint(loopback_hub& hub, worker_t worker, frame_ring& send)
      : _hub(hub), _worker(worker), _send(send), _rng(worker)
    {
    }
    ~endpoint() override
    {
      _stream.synchronize_no_throw();
      for (auto& [id, w] : _writes) {
        // A failed write has no event: destroying null would leave an error for the next check.
        if (w.done != nullptr) { static_cast<void>(cudaEventDestroy(w.done)); }
      }
    }

    worker_t worker() const noexcept override { return _worker; }
    worker_t world_size() const noexcept override
    {
      return static_cast<worker_t>(_hub._inboxes.size());
    }

    std::uint64_t write(worker_t peer,
                        std::size_t src,
                        std::size_t dst,
                        std::size_t bytes,
                        std::string notification) override
    {
      frame_ring* recv = nullptr;
      {
        std::lock_guard lock{_hub._mutex};
        recv = _hub._recv.at(peer);
      }
      if (src + bytes > _send.bytes() || dst + bytes > recv->bytes() ||
          bytes > max_write_bytes(peer)) {
        throw sirius::invalid_input_exception(
          "loopback: a {}-byte write from {} to {} of worker {} is out of bounds",
          bytes,
          src,
          dst,
          peer);
      }
      pending w{peer, std::move(notification), nullptr, false};
      if (_hub._opts.fail_after_writes && _posted >= *_hub._opts.fail_after_writes) {
        w.failed = true;
      } else {
        RMM_CUDA_TRY(cudaMemcpyAsync(recv->base() + dst,
                                     _send.base() + src,
                                     bytes,
                                     cudaMemcpyDeviceToDevice,
                                     _stream.value()));
        RMM_CUDA_TRY(cudaEventCreateWithFlags(&w.done, cudaEventDisableTiming));
        RMM_CUDA_TRY(cudaEventRecord(w.done, _stream.value()));
      }
      ++_posted;
      for (auto seen = _hub._largest_write.load();
           bytes > seen && !_hub._largest_write.compare_exchange_weak(seen, bytes);) {}
      _writes.emplace(_next, std::move(w));
      return _next++;
    }

    std::size_t notification_limit(worker_t) const override
    {
      return _hub._opts.notification_bytes;
    }
    std::size_t max_write_bytes(worker_t peer) const override
    {
      return _hub._opts.max_write_bytes.value_or(fabric::max_write_bytes(peer));
    }

    write_status status(std::uint64_t id) override
    {
      auto it = _writes.find(id);
      if (it == _writes.end()) {
        throw sirius::invalid_input_exception("loopback: unknown write {}", id);
      }
      auto const when = _hub._opts.complete_writes;
      if (when != write_completion::normal && !_hub._shutdown_polled[_worker].load()) {
        return write_status::pending;
      }
      if (when == write_completion::on_both_shutdown &&
          !_hub._shutdown_polled[it->second.peer].load()) {
        return write_status::pending;
      }
      if (it->second.failed) {
        _writes.erase(it);
        return write_status::failed;
      }
      if (cudaEventQuery(it->second.done) == cudaErrorNotReady) { return write_status::pending; }
      RMM_CUDA_TRY(cudaEventDestroy(it->second.done));
      _hub.deliver(it->second.peer, {_worker, std::move(it->second.notification)});
      _writes.erase(it);
      ++_hub._completed_writes;
      return write_status::done;
    }

    void notify(worker_t peer, std::string notification) override
    {
      _hub.deliver(peer, {_worker, std::move(notification)});
    }

    void poll(std::vector<fabric_notification>& out) override
    {
      if (++_polls % _hub._opts.deliver_every != 0) { return; }
      std::vector<fabric_notification> taken;
      {
        std::lock_guard lock{_hub._mutex};
        taken.swap(_hub._inboxes[_worker]);
      }
      if (_hub._opts.shuffle) { std::shuffle(taken.begin(), taken.end(), _rng); }
      std::move(taken.begin(), taken.end(), std::back_inserter(out));
    }

    void progress_shutdown() override { _hub._shutdown_polled[_worker].store(true); }

   private:
    struct pending {
      worker_t peer;
      std::string notification;
      cudaEvent_t done;
      bool failed;
    };

    loopback_hub& _hub;
    worker_t _worker;
    frame_ring& _send;
    rmm::cuda_stream _stream;
    std::mt19937 _rng;
    std::map<std::uint64_t, pending> _writes;
    std::uint64_t _next{1};
    std::uint64_t _posted{0};
    std::uint64_t _polls{0};
  };

  options _opts;
  std::atomic<std::size_t> _largest_write{0};
  std::mutex _mutex;
  std::vector<std::vector<fabric_notification>> _inboxes;
  std::vector<frame_ring*> _recv;
  std::vector<std::atomic<bool>> _shutdown_polled;
  std::atomic<std::size_t> _completed_writes{0};
};

}  // namespace sirius::test::exchange_utils
