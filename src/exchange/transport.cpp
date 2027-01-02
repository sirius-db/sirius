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

#include "exchange/transport.hpp"

#include "data/batch_positions.hpp"
#include "data/data_batch_utils.hpp"
#include "exchange/batch_io.hpp"
#include "exchange/messages.hpp"
#include "exchange/protocol.hpp"
#include "exchange/stream_progress.hpp"
#include "exchange/stream_schema.hpp"
#include "log/logging.hpp"
#include "sirius/exception.hpp"

#include <rmm/cuda_device.hpp>
#include <rmm/detail/error.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <atomic>
#include <deque>
#include <limits>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

namespace sirius::exchange {
namespace {

using clock                                = std::chrono::steady_clock;
constexpr std::size_t max_tracking_records = 1u << 20;
constexpr std::size_t max_streams_per_peer = 1u << 16;

/// Where sender @p from's frames sit in receiver @p to's ring: one slot per peer, in worker order.
std::uint32_t slot_of(worker_t from, worker_t to) { return from < to ? from : from - 1; }

std::uint32_t frames_for(std::uint64_t stream_bytes, std::size_t frame_bytes)
{
  if (!stream_bytes ||
      (stream_bytes - 1) / frame_bytes >= std::numeric_limits<std::uint32_t>::max()) {
    throw sirius::invalid_input_exception("exchange: batch frame count out of range");
  }
  return static_cast<std::uint32_t>(1 + (stream_bytes - 1) / frame_bytes);
}

/// Consecutive frame numbers [first, first + length).
struct frame_run {
  std::uint32_t first{0};
  std::uint32_t length{0};
};

/// The longest run of consecutive frame numbers in @p pool (the first of equals), which it
/// sorts; empty for an empty pool.
frame_run longest_run(std::vector<std::uint32_t>& pool)
{
  std::sort(pool.begin(), pool.end());
  frame_run best{};
  std::size_t start = 0;
  for (std::size_t i = 1; i <= pool.size(); ++i) {
    if (i < pool.size() && pool[i] == pool[i - 1] + 1) { continue; }
    auto const length = static_cast<std::uint32_t>(i - start);
    if (length > best.length) { best = {pool[start], length}; }
    start = i;
  }
  return best;
}

/// Removes the frames of @p run, which a sorted @p pool holds, from it.
void take(std::vector<std::uint32_t>& pool, frame_run run)
{
  auto const at = std::lower_bound(pool.begin(), pool.end(), run.first);
  pool.erase(at, at + run.length);
}

/// cudaEvent_t, created once and reused. Destroys every event it created, checked out or not, so
/// its owner must first synchronize the streams they were recorded on.
class event_pool {
 public:
  ~event_pool()
  {
    for (auto e : _all) {
      static_cast<void>(cudaEventDestroy(e));
    }
  }
  cudaEvent_t record(::cuda::stream_ref stream)
  {
    cudaEvent_t e{};
    if (_free.empty()) {
      _all.reserve(_all.size() + 1);  // so the push below cannot throw and orphan the event
      RMM_CUDA_TRY(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
      _all.push_back(e);
    } else {
      e = _free.back();
      _free.pop_back();
    }
    RMM_CUDA_TRY(cudaEventRecord(e, stream.get()));
    return e;
  }
  /// Whether @p e has completed; a completed event goes back to the pool.
  bool done(cudaEvent_t e)
  {
    auto const status = cudaEventQuery(e);
    if (status == cudaErrorNotReady) { return false; }
    RMM_CUDA_TRY(status);
    _free.push_back(e);
    return true;
  }

 private:
  std::vector<cudaEvent_t> _free;
  std::vector<cudaEvent_t> _all;
};

}  // namespace

struct transport::engine {
  fabric& fab;
  frame_ring& send_ring;
  frame_ring& recv_ring;
  cucascade::memory::memory_space& gpu;
  cucascade::memory::memory_space* host;
  callbacks cb;
  options opts;
  stream_schemas schemas;
  std::vector<std::size_t> limits;
  std::atomic<bool> recheck{false};

  struct metadata_usage {
    std::vector<std::size_t> peers;
    std::size_t total{};
    void reserve(worker_t peer, std::size_t bytes, options const& opts)
    {
      if (bytes > opts.peer_metadata_bytes - peers[peer] || bytes > opts.metadata_bytes - total) {
        throw invalid_input_exception("exchange: metadata budget exceeded for worker {}", peer);
      }
      peers[peer] += bytes;
      total += bytes;
    }
    void release(worker_t peer, std::size_t bytes)
    {
      peers[peer] -= bytes;
      total -= bytes;
    }
  };
  metadata_usage queued_metadata;
  metadata_usage received_metadata;
  std::size_t tracking_records{};
  std::vector<std::size_t> peer_streams;

  std::string failure(worker_t peer, distributed_query_id query, std::string const& what) const
  {
    return protocol::encode(protocol::abort{execution_of(query), 0, 0, 0, what}, limits.at(peer));
  }
  int device{0};
  std::uint32_t credits_per_peer{0};
  /// The most frames one write covers: half of the smaller of a peer's credits and the send
  /// frames, so that two writes to a peer can be in flight while the receiver copies the first
  /// out.
  std::uint32_t max_write_frames{1};
  rmm::cuda_stream send_stream;
  rmm::cuda_stream recv_stream;
  event_pool events;

  // ---- shared with senders, under transport::_mutex -----------------------------------------

  /// A batch to send under the number `batch`, or (no batch) the end of its stream after `batch`
  /// batches.
  struct queued {
    stream_id stream;
    std::uint64_t batch;
    std::shared_ptr<outgoing_batch> out;
    input_estimate input{};
    std::optional<std::uint64_t> position{};
    std::vector<std::uint8_t> header{};
    stream_binding binding{};
    [[nodiscard]] std::size_t charge() const { return sizeof(queued) + header.size(); }
  };
  std::vector<std::deque<queued>> queues;
  // A disengaged entry marks a closed planned route until forget(). Release
  // the positions on close, just as for a reusable low-level round.
  std::vector<std::map<stream_id, std::optional<batch_positions>>> sent;

  batch_positions* find_sender(worker_t to, stream_id stream)
  {
    auto it = sent[to].find(stream);
    if (it == sent[to].end()) { return nullptr; }
    if (!it->second) {
      throw invalid_input_exception("exchange: stream {} to worker {} already closed", stream, to);
    }
    return &*it->second;
  }

  batch_positions& sender(worker_t to, stream_id stream)
  {
    if (auto* state = find_sender(to, stream)) { return *state; }
    return sent[to][stream].emplace();
  }
  std::size_t queued_bytes{0};

  // ---- engine thread only --------------------------------------------------------------------

  struct peer_out {
    std::vector<std::uint32_t> credits;
    // Indexed relative to this peer's slice. Only posted writes can return credits.
    std::vector<bool> outstanding;
    std::optional<queued> current;
    std::uint32_t next_k{0};
    std::uint32_t frames{0};
    /// Frames staged for this peer and not yet written: at most its credits.
    std::uint32_t unwritten{0};
  };
  std::vector<peer_out> out;
  /// stage() starts at this peer, one further each pass, so low workers get no head start on the
  /// shared send frames.
  worker_t first_peer{0};
  std::vector<std::uint32_t> free_send;

  struct staged_frame {
    cudaEvent_t copied;
    worker_t peer;
    /// The first of message.frames send frames not yet written.
    std::uint32_t send_frame;
    /// The frames not yet written; its recv_frame is chosen per write.
    protocol::frame message;
    /// The batch, held until its last frame is staged.
    std::shared_ptr<outgoing_batch> batch;
    bool copy_done{false};
  };
  std::deque<staged_frame> staged;  // in send-stream order

  struct posted_write {
    std::uint64_t id;
    frame_run send_frames;
  };
  std::vector<posted_write> writes;

  using landing_key = std::tuple<worker_t, stream_id, std::uint64_t>;
  /// A batch being received. Frames that arrive before its header (frame 0) or before a tier has
  /// room wait, holding their receive frames; seen and copied count frames by index.
  struct landing {
    std::optional<batch_header> header;
    std::unique_ptr<incoming_batch> in;
    std::vector<bool> seen;
    std::uint32_t copied{0};
    std::vector<protocol::frame> waiting;
    std::optional<std::uint64_t> position;
    std::uint64_t bytes{};
    std::size_t charge    = 0;
    std::uint32_t copying = 0;
    bool discard          = false;
    bool asked_for_room{false};
  };
  std::map<landing_key, landing> landings;
  /// Landings that found no room are retried no sooner than this.
  clock::time_point next_land_try{};

  struct copy_out {
    cudaEvent_t copied;
    landing_key key;
    frame_run recv_frames;
  };
  std::deque<copy_out> copies;  // in receive-stream order

  struct stream_end {
    stream_progress progress{max_tracking_records};
    std::optional<std::uint64_t> expected;
    input_estimate input{};
  };
  std::map<std::pair<worker_t, stream_id>, stream_end> ends;
  /// Ends in `ends` that promised more batches than were delivered so far: work a peer owes.
  std::size_t owed_ends{0};
  std::vector<bool> recv_in_use;
  std::vector<std::vector<std::uint32_t>> credits_back;

  engine(fabric& f,
         frame_ring& s,
         frame_ring& r,
         cucascade::memory::memory_space& g,
         cucascade::memory::memory_space* h,
         callbacks c,
         options o)
    : fab(f), send_ring(s), recv_ring(r), gpu(g), host(h), cb(std::move(c)), opts(std::move(o))
  {
    if (!cb.on_batch || !cb.on_end || !cb.on_error || !cb.on_abort) {
      throw sirius::invalid_input_exception("exchange: every transport callback must be set");
    }
    RMM_CUDA_TRY(cudaGetDevice(&device));
    auto const world = fab.world_size();
    auto const peers = world - 1;
    if (peers > 0) {
      credits_per_peer = recv_ring.frames() / peers;
      if (credits_per_peer == 0) {
        throw sirius::invalid_input_exception(
          "exchange: {} receive frames for {} peers", recv_ring.frames(), peers);
      }
      max_write_frames =
        std::max<std::uint32_t>(1, std::min(credits_per_peer, send_ring.frames()) / 2);
    }
    if (send_ring.frame_bytes() != recv_ring.frame_bytes()) {
      throw sirius::invalid_input_exception("exchange: send and receive frames differ in size");
    }
    queued_metadata.peers.resize(world);
    received_metadata.peers.resize(world);
    peer_streams.resize(world);
    limits.resize(world);
    queues.resize(world);
    sent.resize(world);
    out.resize(world);
    credits_back.resize(world);
    recv_in_use.assign(recv_ring.frames(), false);
    for (worker_t peer = 0; peer < world; ++peer) {
      if (peer == fab.worker()) { continue; }
      auto const first = slot_of(fab.worker(), peer) * credits_per_peer;
      limits[peer]     = std::min<std::size_t>(UINT32_MAX, fab.notification_limit(peer));
      if (limits[peer] < 101) {
        throw invalid_input_exception(
          "exchange: notification budget cannot carry control messages");
      }
      out[peer].outstanding.resize(credits_per_peer);
      for (std::uint32_t i = 0; i < credits_per_peer; ++i) {
        out[peer].credits.push_back(first + i);
      }
    }
    for (std::uint32_t i = send_ring.frames(); i > 0; --i) {
      free_send.push_back(i - 1);
    }
  }

  ~engine()
  {
    // Staged and landing copies must not outlive the memory they touch.
    send_stream.synchronize_no_throw();
    recv_stream.synchronize_no_throw();
  }

  [[nodiscard]] std::size_t frame_bytes() const noexcept { return send_ring.frame_bytes(); }

  [[nodiscard]] bool busy() const
  {
    if (!landings.empty() || !copies.empty() || !staged.empty() || !writes.empty()) { return true; }
    for (auto const& p : out) {
      if (p.current) { return true; }
    }
    // A peer that ended a stream sends its batches before the end, so they are in flight or lost.
    return owed_ends > 0;
  }

  // ---- receiving -----------------------------------------------------------------------------

  stream_end& round(worker_t from, stream_id id)
  {
    auto [it, added] = ends.try_emplace({from, id});
    if (added) {
      if (++peer_streams[from] > max_streams_per_peer || ends.size() > max_tracking_records) {
        throw invalid_input_exception("exchange: too many incoming streams");
      }
    }
    return it->second;
  }

  void release_round(worker_t from, stream_end const& end)
  {
    --peer_streams[from];
    tracking_records -= end.progress.records();
    if (end.expected && !end.progress.complete()) { --owed_ends; }
  }

  void return_frames(worker_t from, frame_run frames)
  {
    for (auto f = frames.first; f < frames.first + frames.length; ++f) {
      recv_in_use[f] = false;
      credits_back[from].push_back(f);
    }
  }

  bool discarded(stream_id stream) const { return opts.discard && opts.discard(stream); }

  // Never free a destination still touched by a pending copy. Frames whose
  // copies have not started can go back immediately under the same grant.
  void discard_streams()
  {
    schemas.reap(opts.discard);
    std::erase_if(ends, [&](auto const& item) {
      auto const [from, id] = item.first;
      if (!discarded(id)) { return false; }
      release_round(from, item.second);
      return true;
    });
    for (auto it = landings.begin(); it != landings.end();) {
      auto const [from, id, seq] = it->first;
      auto& l                    = it->second;
      if (discarded(id)) {
        l.discard = true;
        for (auto const& m : l.waiting) {
          return_frames(from, {m.recv_frame, m.frames});
        }
        l.waiting.clear();
        if (!l.copying) {
          received_metadata.release(from, l.charge);
          it = landings.erase(it);
          continue;
        }
      }
      ++it;
    }
  }

  void on_frame(worker_t from, protocol::frame m)
  {
    auto const first = slot_of(from, fab.worker()) * credits_per_peer;
    if (m.frames == 0 || m.recv_frame < first || m.frames > credits_per_peer ||
        m.recv_frame - first > credits_per_peer - m.frames) {
      throw sirius::invalid_input_exception(
        "exchange: worker {} wrote receive frames [{}, +{}), which it does not hold",
        from,
        m.recv_frame,
        m.frames);
    }
    for (std::uint32_t f = m.recv_frame; f < m.recv_frame + m.frames; ++f) {
      if (recv_in_use[f]) {
        throw sirius::invalid_input_exception(
          "exchange: worker {} wrote receive frame {}, which it does not hold", from, f);
      }
      recv_in_use[f] = true;
    }
    auto const stream = protocol::static_stream(m.key, from, fab.worker());
    auto const drop   = [&] { return_frames(from, {m.recv_frame, m.frames}); };
    if (discarded(stream)) {
      drop();
      return;
    }
    auto const frames = frames_for(m.stream_bytes, frame_bytes());
    if (m.k >= frames || m.frames > frames - m.k ||
        m.bytes != std::min<std::uint64_t>(std::uint64_t{m.frames} * frame_bytes(),
                                           m.stream_bytes - std::uint64_t{m.k} * frame_bytes()) ||
        frames_for(m.bytes, frame_bytes()) != m.frames) {
      throw invalid_input_exception("exchange: write does not fit a batch");
    }
    std::optional<batch_header> header;
    if (m.k == 0) {
      header = decode_compact_header(m.header,
                                     protocol::header_budget(limits[from], m.position.has_value()));
      if (header->stream_bytes != m.stream_bytes) {
        throw invalid_input_exception("exchange: inconsistent payload length");
      }
    }
    try {
      schemas.observe(
        stream, from, fab.worker(), m.binding, header ? &*header : nullptr, m.position.has_value());
    } catch (invalid_input_exception const&) {
      drop();
      fail_query(stream, std::current_exception());
      return;
    }
    landing_key const key{from, stream, m.sequence};
    auto [it, fresh] = landings.try_emplace(key);
    auto& l          = it->second;
    if (fresh) {
      auto& state       = round(from, stream).progress;
      auto const before = state.records();
      state.start(m.sequence, m.position, m.binding);
      tracking_records = tracking_records - before + state.records();
      if (tracking_records > max_tracking_records) {
        throw invalid_input_exception("exchange: receive tracking budget exceeded");
      }
      l.position = m.position;
      l.bytes    = m.stream_bytes;
      l.charge   = sizeof(landing);
      received_metadata.reserve(from, l.charge, opts);
    }
    if (l.bytes != m.stream_bytes || l.position != m.position) {
      throw invalid_input_exception("exchange: inconsistent batch");
    }
    if (header) {
      if (l.header) {
        throw invalid_input_exception(
          "exchange: worker {} sent batch {} of stream {} twice", from, m.sequence, stream);
      }
      auto const cost = (std::size_t{frames} + 7) / 8 +
                        2 * header->columns.size() * sizeof(header->columns.front());
      received_metadata.reserve(from, cost, opts);
      l.charge += cost;
      l.header = std::move(header);
      l.seen.assign(frames, false);
      std::vector<std::uint8_t>{}.swap(m.header);
    }
    l.waiting.push_back(std::move(m));
    try_land(key, l);
  }

  /// Lands @p l if its header has arrived and a tier has room, then copies its waiting frames.
  bool try_land(landing_key const& key, landing& l)
  {
    if (!l.header || l.waiting.empty()) { return false; }
    if (!l.in) {
      l.in = incoming_batch::land(*l.header, gpu, host, ::cuda::stream_ref{recv_stream.value()});
      if (!l.in) {
        if (!l.asked_for_room && opts.request_room) { opts.request_room(l.header->stream_bytes); }
        l.asked_for_room = true;
        return false;
      }
    }
    for (auto const& m : l.waiting) {
      auto const at = static_cast<std::uint64_t>(m.k) * frame_bytes();
      bool const fits =
        m.k < l.seen.size() && m.frames <= l.seen.size() - m.k &&
        m.bytes == std::min<std::uint64_t>(std::uint64_t{m.frames} * frame_bytes(),
                                           l.header->stream_bytes - at) &&
        frames_for(m.bytes, frame_bytes()) == m.frames &&
        std::none_of(
          l.seen.begin() + m.k, l.seen.begin() + m.k + m.frames, [](bool seen) { return seen; });
      if (!fits) {
        throw sirius::invalid_input_exception(
          "exchange: a write of frames [{}, +{}) and {} bytes does not fit a {}-byte batch, or "
          "came twice",
          m.k,
          m.frames,
          m.bytes,
          l.header->stream_bytes);
      }
      std::fill(l.seen.begin() + m.k, l.seen.begin() + m.k + m.frames, true);
      l.in->copy_in(
        at, recv_ring.frame(m.recv_frame), m.bytes, ::cuda::stream_ref{recv_stream.value()});
      l.copying += m.frames;
      copies.push_back(
        {events.record(::cuda::stream_ref{recv_stream.value()}), key, {m.recv_frame, m.frames}});
    }
    l.waiting.clear();
    return true;
  }

  void check_end(worker_t from, stream_id stream)
  {
    auto const it = ends.find({from, stream});
    if (it == ends.end() || !it->second.expected || !it->second.progress.complete()) { return; }
    // EOS can arrive before any data. Seal only after all promised batches
    // have been delivered, even if the local plan has not yet been attached.
    schemas.completed(stream, from);
    auto const input = it->second.input;
    release_round(from, it->second);
    ends.erase(it);
    try {
      cb.on_end(stream, from, input);
    } catch (...) {
      fail_query(stream, std::current_exception());
    }
  }

  /// A receiver of @p stream threw: fails its query here and on every peer, not the transport.
  void fail_query(stream_id stream, std::exception_ptr error)
  {
    auto const query = query_of(stream);
    std::string what = "unknown error";
    try {
      std::rethrow_exception(error);
    } catch (std::exception const& ex) {
      what = ex.what();
    } catch (...) {
    }
    cb.on_abort(query, fab.worker(), what);
    for (worker_t peer = 0; peer < fab.world_size(); ++peer) {
      if (peer != fab.worker()) { fab.notify(peer, failure(peer, query, what)); }
    }
  }

  bool receive()
  {
    bool progress = false;
    if (recheck.exchange(false)) { discard_streams(); }
    if (auto const now = clock::now(); now >= next_land_try) {
      bool no_room = false;
      for (auto& [key, l] : landings) {
        if (l.in || !l.header || l.waiting.empty()) { continue; }
        if (try_land(key, l)) {
          progress = true;
        } else {
          no_room = true;
        }
      }
      // Room appears as other work frees memory, not within microseconds.
      if (no_room) { next_land_try = now + std::chrono::milliseconds{1}; }
    }
    while (!copies.empty() && events.done(copies.front().copied)) {
      auto const c = copies.front();
      copies.pop_front();
      progress                         = true;
      auto const [from, stream, batch] = c.key;
      return_frames(from, c.recv_frames);
      auto it = landings.find(c.key);
      auto& l = it->second;
      l.copying -= c.recv_frames.length;
      if (l.discard) {
        if (!l.copying) {
          received_metadata.release(from, l.charge);
          landings.erase(it);
        }
        continue;
      }
      l.copied += c.recv_frames.length;
      if (l.copied < l.seen.size()) { continue; }
      auto received     = l.in->seal(::cuda::stream_ref{recv_stream.value()});
      auto const number = l.position.value_or(batch);
      received_metadata.release(from, l.charge);
      landings.erase(it);
      try {
        cb.on_batch(stream, from, number, std::move(received));
      } catch (...) {
        fail_query(stream, std::current_exception());
      }
      auto& end = ends.at({from, stream});
      end.progress.delivered();
      if (end.expected && end.progress.complete()) { --owed_ends; }
      check_end(from, stream);
    }
    for (worker_t peer = 0; peer < credits_back.size(); ++peer) {
      if (credits_back[peer].empty()) { continue; }
      auto& credits    = credits_back[peer];
      auto const limit = (limits[peer] - 8) / 4;
      while (credits.size() > limit) {
        credit_message chunk{{credits.end() - limit, credits.end()}};
        credits.resize(credits.size() - limit);
        fab.notify(peer, protocol::encode(std::move(chunk), limits[peer]));
      }
      fab.notify(peer, protocol::encode(credit_message{std::move(credits)}, limits[peer]));
      credits.clear();
    }
    return progress;
  }

  // ---- sending -------------------------------------------------------------------------------

  /// Stages the next frames of each peer's current batch into the send ring, while send frames
  /// last and the peer has less than a window (its credits) staged and not yet written. Staging
  /// does not wait for credits, so a returned credit finds the next frames already copied. Ahead
  /// of its credits a peer stages only while over half the send ring, rounded up, is free: the
  /// rest stays for peers that can write, so one peer that returns no credits cannot hold every
  /// send frame.
  bool stage(std::mutex& mutex)
  {
    bool progress    = false;
    auto const peers = static_cast<worker_t>(out.size());
    first_peer       = (first_peer + 1) % peers;
    for (worker_t i = 0; i < peers; ++i) {
      auto const peer = (first_peer + i) % peers;
      auto& p         = out[peer];
      if (!p.current) {
        std::lock_guard lock{mutex};
        if (queues[peer].empty()) { continue; }
        queued_metadata.release(peer, queues[peer].front().charge());
        p.current = std::move(queues[peer].front());
        queues[peer].pop_front();
        p.next_k = 0;
        p.frames = p.current->out ? frames_for(p.current->out->stream_bytes(), frame_bytes()) : 0;
      }
      if (!p.current->out) {
        fab.notify(
          peer,
          protocol::encode(protocol::end{stream_key_of(p.current->stream, fab.worker(), peer),
                                         p.current->batch,
                                         p.current->binding,
                                         p.current->input},
                           limits[peer]));
        p.current.reset();
        progress = true;
        continue;
      }
      // Each staged run is up to max_write_frames consecutive send frames, and no more than the
      // fabric writes to this peer at once (a TCP lane carries one frame); post() writes it in as
      // few writes as the peer's consecutive credits allow.
      auto const run_frames = static_cast<std::uint32_t>(
        std::clamp<std::size_t>(fab.max_write_bytes(peer) / frame_bytes(), 1, max_write_frames));
      // Rounded up, so that one send frame is never staged ahead of a credit.
      auto const reserve = (send_ring.frames() + 1) / 2;
      while (p.next_k < p.frames && !free_send.empty() && p.unwritten < credits_per_peer &&
             (p.unwritten < p.credits.size() || free_send.size() > reserve)) {
        auto const sends = longest_run(free_send);
        auto const n =
          std::min({p.frames - p.next_k, run_frames, sends.length, credits_per_peer - p.unwritten});
        take(free_send, {sends.first, n});
        auto const& batch = p.current->out;
        auto const at     = static_cast<std::size_t>(p.next_k) * frame_bytes();
        auto const bytes =
          std::min<std::size_t>(std::size_t{n} * frame_bytes(), batch->stream_bytes() - at);
        batch->copy_range(
          at, at + bytes, send_ring.frame(sends.first), ::cuda::stream_ref{send_stream.value()});
        // The receive frames are chosen when the run is written.
        protocol::frame m{stream_key_of(p.current->stream, fab.worker(), peer),
                          p.current->batch,
                          p.next_k,
                          0,
                          bytes,
                          n,
                          batch->stream_bytes(),
                          p.current->binding,
                          p.current->position,
                          {}};
        p.unwritten += n;
        if (p.next_k == 0) { m.header = std::move(p.current->header); }
        staged.push_back({events.record(::cuda::stream_ref{send_stream.value()}),
                          peer,
                          sends.first,
                          std::move(m),
                          batch});
        p.next_k += n;
        progress = true;
      }
      if (p.next_k == p.frames) { p.current.reset(); }
    }
    return progress;
  }

  /// Posts the writes of staged frames whose copies are done; frees send frames written.
  /// @return the bytes of batches whose last frame was posted.
  std::size_t post(bool& progress)
  {
    std::size_t released = 0;
    // Copies finish in send-stream order: past the first one still running, none is done.
    for (auto it = staged.begin(); it != staged.end();) {
      auto& f = *it;
      if (!f.copy_done) {
        if (!events.done(f.copied)) { break; }
        f.copy_done = true;
      }
      auto& p = out[f.peer];
      // Write the run's frames into the peer's longest runs of consecutive credits.
      while (f.message.frames > 0 && !p.credits.empty()) {
        auto const credits = longest_run(p.credits);
        auto const n       = std::min(credits.length, f.message.frames);
        take(p.credits, {credits.first, n});
        protocol::frame w = std::move(f.message);
        f.message         = {
          w.key, w.sequence, w.k, 0, w.bytes, w.frames, w.stream_bytes, w.binding, w.position, {}};
        w.recv_frame   = credits.first;
        w.frames       = n;
        w.bytes        = std::min<std::uint64_t>(std::uint64_t{n} * frame_bytes(), f.message.bytes);
        auto const src = static_cast<std::size_t>(f.send_frame) * frame_bytes();
        auto const dst = static_cast<std::size_t>(credits.first) * frame_bytes();
        auto const last =
          static_cast<std::uint64_t>(w.k) * frame_bytes() + w.bytes == f.batch->stream_bytes();
        auto const bytes = w.bytes;
        writes.push_back(
          {fab.write(f.peer, src, dst, bytes, protocol::encode(std::move(w), limits[f.peer])),
           {f.send_frame, n}});
        auto const offset = credits.first - slot_of(fab.worker(), f.peer) * credits_per_peer;
        std::fill_n(p.outstanding.begin() + offset, n, true);
        f.send_frame += n;
        f.message.k += n;
        f.message.frames -= n;
        f.message.bytes -= bytes;
        f.message.header.clear();  // only the write of frame 0 carries it
        p.unwritten -= n;
        progress = true;
        if (last) { released += f.batch->stream_bytes(); }
      }
      it = f.message.frames == 0 ? staged.erase(it) : std::next(it);
    }
    progress |= finish_writes();
    return released;
  }

  /// Forgets the posted writes that have ended and frees their send frames.
  /// @return whether one ended.
  /// @throws sirius::internal_exception when one failed.
  bool finish_writes()
  {
    bool progress = false;
    for (auto it = writes.begin(); it != writes.end();) {
      switch (fab.status(it->id)) {
        case fabric::write_status::pending: ++it; break;
        case fabric::write_status::done:
          for (auto f = it->send_frames.first; f < it->send_frames.first + it->send_frames.length;
               ++f) {
            free_send.push_back(f);
          }
          it       = writes.erase(it);
          progress = true;
          break;
        case fabric::write_status::failed:
          throw sirius::internal_exception("exchange: a write to a peer failed");
      }
    }
    return progress;
  }

  // ---- both ----------------------------------------------------------------------------------

  /// Tries to notify every peer of the failure and logs any error reported by the fabric.
  void notify_failure(std::string const& what)
  {
    for (worker_t peer = 0; peer < fab.world_size(); ++peer) {
      if (peer == fab.worker()) { continue; }
      try {
        fab.notify(peer, protocol::encode(error_message{what}, limits[peer]));
      } catch (std::exception const& ex) {
        SIRIUS_LOG_WARN("exchange: could not tell worker {} of the failure: {}", peer, ex.what());
      } catch (...) {
        SIRIUS_LOG_WARN("exchange: could not tell worker {} of the failure", peer);
      }
    }
  }

  void handle(worker_t from, protocol::notification m)
  {
    if (auto* f = std::get_if<protocol::frame>(&m)) {
      on_frame(from, std::move(*f));
    } else if (auto* c = std::get_if<credit_message>(&m)) {
      auto const first = slot_of(fab.worker(), from) * credits_per_peer;
      for (auto const frame : c->frames) {
        if (frame < first || frame >= first + credits_per_peer) {
          throw sirius::invalid_input_exception(
            "exchange: worker {} returned frame {}, not one of ours", from, frame);
        }
        auto& outstanding = out[from].outstanding;
        if (!outstanding[frame - first]) {
          throw sirius::invalid_input_exception("exchange: worker {} credit was not outstanding",
                                                from);
        }
        outstanding[frame - first] = false;
      }
      auto& pool = out[from].credits;
      pool.insert(pool.end(), c->frames.begin(), c->frames.end());
    } else if (auto* e = std::get_if<protocol::end>(&m)) {
      auto const stream = protocol::static_stream(e->key, from, fab.worker());
      if (discarded(stream)) { return; }
      try {
        schemas.observe(stream, from, fab.worker(), e->binding, nullptr);
      } catch (invalid_input_exception const&) {
        fail_query(stream, std::current_exception());
        return;
      }
      auto& end = round(from, stream);
      if (end.expected) {
        throw invalid_input_exception("exchange: worker {} ended stream {} twice", from, stream);
      }
      end.progress.end(e->batches, e->binding);
      end.expected = e->batches;
      end.input    = e->input;
      if (!end.progress.complete()) { ++owed_ends; }
      check_end(from, stream);
    } else if (auto* a = std::get_if<protocol::abort>(&m)) {
      cb.on_abort(distributed_query_of(a->execution), from, std::move(a->what));
    } else {
      throw sirius::internal_exception(
        "exchange: worker {} failed: {}", from, std::get<error_message>(m).what);
    }
  }
};

transport::transport(fabric& fabric,
                     frame_ring& send,
                     frame_ring& recv,
                     cucascade::memory::memory_space& gpu,
                     cucascade::memory::memory_space* host,
                     callbacks callbacks,
                     options opts)
  : _engine(std::make_unique<engine>(fabric, send, recv, gpu, host, std::move(callbacks), opts))
{
  _thread = std::thread([this] { run(); });
}

transport::~transport()
{
  stop();
  // The engine still holds unsent batches, whose deleters use the members declared after it.
  _engine.reset();
}

void transport::stop()
{
  {
    std::lock_guard lock{_mutex};
    _stop = true;
  }
  _room.notify_all();
  _released.notify_all();
  if (_thread.joinable()) { _thread.join(); }
}

worker_t transport::worker() const noexcept { return _engine->fab.worker(); }
worker_t transport::world_size() const noexcept { return _engine->fab.world_size(); }

void transport::declare_stream(stream_id stream, stream_schema schema)
{
  if ((schema.target && *schema.target >= world_size()) ||
      schema.binding.partitions != (schema.target ? 1u : world_size())) {
    throw invalid_input_exception("exchange: stream {} does not fit the static world", stream);
  }
  auto& e = *_engine;
  for (worker_t peer = 0; peer < world_size(); ++peer) {
    if (peer == worker()) { continue; }
    // A gather target also checks each possible inbound route.
    if (schema.target && *schema.target != peer && *schema.target != worker()) { continue; }
    if (schema.max_header_bytes > protocol::header_budget(e.limits[peer], schema.ordered)) {
      throw invalid_input_exception(
        "exchange: declared stream {} exceeds worker {} notification budget", stream, peer);
    }
  }
  e.schemas.declare(stream, worker(), std::move(schema));
}

void transport::detached(stream_id stream, bool retired)
{
  if (retired) { _engine->schemas.retire(query_of(stream), query_of(stream)); }
  _engine->recheck = true;
}

void transport::send(stream_id stream,
                     worker_t to,
                     std::shared_ptr<cucascade::data_batch> batch,
                     bool wait_for_room,
                     std::optional<std::uint64_t> number)
{
  auto& e = *_engine;
  if (to >= world_size()) {
    throw sirius::invalid_input_exception("exchange: no worker {} of {}", to, world_size());
  }
  {
    std::lock_guard lock{_mutex};
    if (_error) { std::rethrow_exception(_error); }
    // A remote empty batch skips preparation, but still cannot reopen the route.
    (void)e.find_sender(to, stream);
  }
  if (!batch) { throw invalid_input_exception("exchange: null batch"); }
  if (to == worker()) {
    auto const binding = e.schemas.outgoing(stream, to, world_size(), nullptr, number.has_value());
    if (has_plan(binding)) {
      // The view reads only types. Drop the lock before calling the receiver.
      auto held = batch->to_read_only();
      if (held.get_current_tier() != cucascade::memory::Tier::GPU) {
        throw invalid_input_exception("exchange: the batch to send is not on the GPU");
      }
      e.schemas.check_local(stream, get_cudf_table_view(held));
    }
    std::uint64_t index = 0;
    {
      std::lock_guard lock{_mutex};
      index = e.sender(to, stream).record(number);
    }
    e.cb.on_batch(stream, to, index, std::move(batch));
    return;
  }
  // Not on send_stream: planning reads string sizes back, which there would wait behind every
  // frame the engine has staged. The event orders staging after the producer's writes even
  // when planning an unsliced fixed-width batch returns without waiting.
  ::cuda::stream_ref const plan_stream{e.gpu.acquire_stream()};
  auto const query = query_of(stream);
  auto out         = outgoing_batch::make(std::move(batch), plan_stream, [&] {
    std::lock_guard lock{_mutex};
    if (_error) { std::rethrow_exception(_error); }
    if (_stop || _cancelled.contains(query)) { return false; }
    if (auto* state = e.find_sender(to, stream)) { state->check(number); }
    return true;
  });
  if (!out) { return; }
  cudaEvent_t planned{};
  RMM_CUDA_TRY(cudaEventCreateWithFlags(&planned, cudaEventDisableTiming));
  RMM_CUDA_TRY(cudaEventRecord(planned, plan_stream.get()));
  RMM_CUDA_TRY(cudaStreamWaitEvent(e.send_stream.value(), planned, 0));
  RMM_CUDA_TRY(cudaEventDestroy(planned));
  auto const bytes = out->stream_bytes();
  (void)frames_for(bytes, e.frame_bytes());
  auto const binding =
    e.schemas.outgoing(stream, to, world_size(), &out->header(), number.has_value());
  auto header =
    encode_compact_header(out->header(), protocol::header_budget(e.limits[to], number.has_value()));
  auto owned = std::make_unique<outgoing_batch>(std::move(*out));
  // Counted before the deleter can run, on any path that drops the batch.
  {
    std::lock_guard lock{_mutex};
    ++_held[query];
  }
  std::shared_ptr<outgoing_batch> held(owned.release(), [this, query](outgoing_batch* b) {
    delete b;
    released(query);
  });
  std::unique_lock lock{_mutex};
  _room.wait(lock, [&] {
    // A batch larger than the cap goes alone, else it would never fit.
    return !wait_for_room || _error || _stop || _cancelled.contains(query) || e.queued_bytes == 0 ||
           e.queued_bytes + bytes <= e.opts.max_queued_bytes;
  });
  if (_error) { std::rethrow_exception(_error); }
  // Nothing more is queued for a cancelled query, so its senders do not wait for room that only
  // its own cleanup frees; nor once stopped, when nothing drains the queues. `held` is dropped
  // after `lock`, as below.
  if (_stop || _cancelled.contains(query)) { return; }
  auto& positions = e.sender(to, stream);
  auto& queue     = e.queues[to];
  // Another sender may have claimed the number during preparation or the wait for room.
  // Recheck and consume it only after reserving the slot, while the queue is still locked.
  // Keep a copy of held until then, since its deleter also takes _mutex.
  auto& slot = queue.emplace_back(stream, 0, held);
  try {
    slot.binding = binding;
    slot.batch   = positions.count();
    if (slot.batch == UINT64_MAX) {
      throw sirius::invalid_input_exception("exchange: too many batches");
    }
    slot.position = number;
    slot.header   = std::move(header);
    e.queued_metadata.reserve(to, slot.charge(), e.opts);
    try {
      (void)positions.record(number);
    } catch (...) {
      e.queued_metadata.release(to, slot.charge());
      throw;
    }
  } catch (...) {
    queue.pop_back();
    throw;
  }
  e.queued_bytes += bytes;
}

void transport::released(distributed_query_id query)
{
  {
    std::lock_guard lock{_mutex};
    if (auto it = _held.find(query); it != _held.end() && --it->second == 0) { _held.erase(it); }
  }
  _released.notify_all();
}

bool transport::wait_sent(distributed_query_id query, std::chrono::milliseconds timeout)
{
  std::unique_lock lock{_mutex};
  _released.wait_for(lock, timeout, [&] { return _stop || !_held.contains(query); });
  return !_held.contains(query);
}

void transport::close(stream_id stream, worker_t to, input_estimate input)
{
  auto& e = *_engine;
  if (to >= world_size()) {
    throw sirius::invalid_input_exception("exchange: no worker {} of {}", to, world_size());
  }
  {
    std::lock_guard lock{_mutex};
    if (_error) { std::rethrow_exception(_error); }
    auto const binding = e.schemas.outgoing(stream, to, world_size());
    // The count goes with the stream's end: nothing is sent on it after close().
    auto& streams      = e.sent[to];
    auto const batches = e.sender(to, stream).count();
    if (to != worker()) {
      auto& end   = e.queues[to].emplace_back(stream, batches, nullptr, input);
      end.binding = binding;
      try {
        e.queued_metadata.reserve(to, end.charge(), e.opts);
      } catch (...) {
        e.queues[to].pop_back();
        throw;
      }
    }
    if (has_plan(binding)) {
      streams.at(stream).reset();
    } else {
      streams.erase(stream);
    }
  }
  if (to == worker()) { e.cb.on_end(stream, to, input); }
}

void transport::abort(distributed_query_id query, std::string what)
{
  std::lock_guard lock{_mutex};
  if (_error) { return; }
  _aborts.push_back({query, std::move(what)});
}

void transport::cancel(distributed_query_id query)
{
  {
    std::lock_guard lock{_mutex};
    _cancelled.insert(query);
    _engine->recheck = true;
  }
  _room.notify_all();
}

void transport::forget(distributed_query_id first, distributed_query_id last)
{
  std::lock_guard lock{_mutex};
  _cancelled.erase(_cancelled.lower_bound(first), _cancelled.upper_bound(last));
  // A failed query can retire without its sinks having closed every stream.
  if (first >= distributed_query_limit) { return; }
  _engine->schemas.retire(first, last);
  _engine->recheck        = true;
  auto const first_stream = make_stream_id(first, 0);
  for (auto& streams : _engine->sent) {
    auto it = streams.lower_bound(first_stream);
    while (it != streams.end() && query_of(it->first) <= last) {
      it = streams.erase(it);
    }
  }
}

void transport::run()
{
  auto& e = *_engine;
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{e.device}};
  std::vector<fabric_notification> notes;
  auto last_progress = clock::now();
  auto last_tick     = last_progress;
  try {
    while (true) {
      {
        std::lock_guard lock{_mutex};
        if (_stop) { break; }
      }
      bool progress = false;
      std::vector<abort_message> aborts;
      {
        std::lock_guard lock{_mutex};
        aborts.swap(_aborts);
      }
      for (auto const& a : aborts) {
        for (worker_t peer = 0; peer < e.fab.world_size(); ++peer) {
          if (peer != e.fab.worker()) { e.fab.notify(peer, e.failure(peer, a.query, a.what)); }
        }
        progress = true;
      }
      notes.clear();
      e.fab.poll(notes);
      for (auto& n : notes) {
        if (n.from >= e.fab.world_size() || n.from == e.fab.worker()) {
          throw invalid_input_exception("exchange: invalid notification sender");
        }
        e.handle(n.from, protocol::decode(n.body, e.limits[n.from]));
        progress = true;
      }
      progress |= e.receive();
      progress |= e.stage(_mutex);
      if (auto const released = e.post(progress); released > 0) {
        {
          std::lock_guard lock{_mutex};
          e.queued_bytes -= released;
        }
        _room.notify_all();
      }
      auto const now = clock::now();
      if (e.opts.on_tick && now - last_tick >= e.opts.tick_interval) {
        last_tick = now;
        e.opts.on_tick(now);
      }
      if (progress) {
        last_progress = now;
        continue;
      }
      if (e.busy() && now - last_progress > e.opts.stall_timeout) {
        throw sirius::internal_exception("exchange: no progress for {} ms",
                                         e.opts.stall_timeout.count());
      }
      // The fabric has no blocking wait. Right after progress, frames move every few
      // microseconds (a 64 MiB write over NVLink takes about 90): spin, as a sleep alone would
      // cost tens of microseconds each time. Then poll often while frames are in flight, less
      // when idle.
      constexpr std::chrono::microseconds spin_after_progress{500};
      constexpr std::chrono::microseconds busy_poll_interval{20};
      constexpr std::chrono::microseconds idle_poll_interval{200};
      if (e.busy() && now - last_progress < spin_after_progress) {
        std::this_thread::yield();
      } else {
        std::this_thread::sleep_for(e.busy() ? busy_poll_interval : idle_poll_interval);
      }
    }
  } catch (...) {
    auto const error = std::current_exception();
    std::string what = "unknown error";
    try {
      std::rethrow_exception(error);
    } catch (std::exception const& ex) {
      what = ex.what();
    } catch (...) {
    }
    e.notify_failure(what);
    // Freed now, not at ~transport: wait_sent() lets their query release its memory once they
    // are gone, and a failed transport is kept until the context ends. send() and close() queue
    // nothing once _error is set.
    std::vector<std::deque<engine::queued>> queued(e.queues.size());
    {
      std::lock_guard lock{_mutex};
      _error = error;
      for (std::size_t peer = 0; peer < queued.size(); ++peer) {
        queued[peer].swap(e.queues[peer]);
      }
    }
    e.send_stream.synchronize_no_throw();
    queued.clear();
    for (auto& p : e.out) {
      p.current.reset();
    }
    e.staged.clear();
    // A landing owns its whole batch from its first frame, and nothing completes one now. The
    // copies into it may still run on the receive stream.
    e.recv_stream.synchronize_no_throw();
    e.copies.clear();
    e.landings.clear();
    _room.notify_all();
    _released.notify_all();
    e.cb.on_error(error);
    return;
  }
  // Stopping. Ends and aborts already asked for need no credits, so they still go: a peer waits
  // for an end, and the worker closing it may tear down at once, as a barrier's last worker does.
  // Queued batches stay in the engine and are dropped with it.
  std::vector<std::pair<worker_t, std::string>> notes_out;
  {
    std::lock_guard lock{_mutex};
    for (auto const& a : _aborts) {
      for (worker_t peer = 0; peer < e.fab.world_size(); ++peer) {
        if (peer != e.fab.worker()) {
          notes_out.emplace_back(peer, e.failure(peer, a.query, a.what));
        }
      }
    }
    _aborts.clear();
    for (worker_t peer = 0; peer < e.queues.size(); ++peer) {
      for (auto const& q : e.queues[peer]) {
        if (!q.out) {
          notes_out.emplace_back(
            peer,
            protocol::encode(
              protocol::end{
                stream_key_of(q.stream, e.fab.worker(), peer), q.batch, q.binding, q.input},
              e.limits[peer]));
        }
      }
    }
  }
  for (auto& [peer, note] : notes_out) {
    try {
      e.fab.notify(peer, std::move(note));
    } catch (std::exception const& ex) {
      SIRIUS_LOG_WARN(
        "exchange: could not send worker {} an end or abort at shutdown: {}", peer, ex.what());
    } catch (...) {
      SIRIUS_LOG_WARN("exchange: could not send worker {} an end or abort at shutdown", peer);
    }
  }
  // wait_sent() can return before the final same-host copy completes. Polling its status
  // sends the notification that tells the peer to read its mirror.
  constexpr std::chrono::microseconds poll_interval{20};
  auto const deadline = clock::now() + e.opts.stop_timeout;
  std::string what    = "unknown error";
  try {
    while (!e.writes.empty()) {
      // Read before the poll, so a write that ended in time is never counted as late.
      auto const late = clock::now() >= deadline;
      e.fab.progress_shutdown();
      if (e.finish_writes()) { continue; }
      if (late) {
        throw sirius::internal_exception(
          "exchange: {} writes to peers had not ended {} ms after the stop",
          e.writes.size(),
          e.opts.stop_timeout.count());
      }
      std::this_thread::sleep_for(poll_interval);
    }
    return;
  } catch (std::exception const& ex) {
    what = ex.what();
  } catch (...) {
  }
  // A peer may already have an end promising the missing batch. If the error reaches it,
  // it can fail before its stall timeout.
  SIRIUS_LOG_WARN("exchange: writes to peers did not end at shutdown: {}", what);
  e.notify_failure(what);
}

}  // namespace sirius::exchange
