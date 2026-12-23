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

#include "exchange/local_channel.hpp"

#include "exchange/local_channel_state.hpp"
#include "sirius/exception.hpp"

#include <absl/cleanup/cleanup.h>

#include <exception>
#include <mutex>
#include <utility>

namespace sirius::exchange {
namespace {

struct sequence_reservation {
  std::uint64_t seq{0};
  bool is_explicit{false};
};

void check_sequence_locked(local_channel::state const& st, std::optional<std::uint64_t> sequence)
{
  if (sequence.has_value()) {
    if (st.mode == local_channel::state::sequence_mode::auto_seq) {
      throw sirius::invalid_input_exception(
        "local exchange: cannot mix explicit sequence numbers with implicit send-order numbering");
    }
  } else if (st.mode == local_channel::state::sequence_mode::explicit_seq) {
    throw sirius::invalid_input_exception(
      "local exchange: cannot mix implicit send-order numbering with explicit sequence numbers");
  }
}

[[nodiscard]] sequence_reservation reserve_sequence(local_channel::state& st,
                                                    std::optional<std::uint64_t> sequence)
{
  std::lock_guard lock{st.mutex};
  check_sequence_locked(st, sequence);
  ++st.in_flight_sends;
  if (sequence.has_value()) {
    st.mode = local_channel::state::sequence_mode::explicit_seq;
    return {*sequence, true};
  }
  st.mode = local_channel::state::sequence_mode::auto_seq;
  return {st.next_auto_seq++, false};
}

[[nodiscard]] bool finalize_sequence(local_channel::state& st,
                                     sequence_reservation const& res,
                                     ingress_result result) noexcept
{
  std::lock_guard<std::mutex> lock{st.mutex};
  --st.in_flight_sends;
  if (result == ingress_result::dropped_detached) { return false; }
  if (result == ingress_result::accepted) {
    st.had_committed_send = true;
    return false;
  }
  if (!res.is_explicit) {
    if (st.next_auto_seq != res.seq + 1) { return true; }
    --st.next_auto_seq;
  }
  if (!st.had_committed_send && st.in_flight_sends == 0 && st.next_auto_seq == 0) {
    st.mode = local_channel::state::sequence_mode::unset;
  }
  return false;
}

void handle_send_outcome(detail::ingress_outcome const& outcome)
{
  switch (outcome.result) {
    case ingress_result::would_block:
      throw sirius::internal_exception("local exchange: unexpected refusal after admission");
    case ingress_result::accepted:
    case ingress_result::dropped_detached: return;
    case ingress_result::failed: std::rethrow_exception(outcome.error);
    case ingress_result::dropped_ended:
      throw sirius::invalid_input_exception("local exchange: attempt has already ended");
  }
}

// A reservation ends exactly once, including exception unwinding. A later
// publication makes an implicit gap irreparable, so stop the whole attempt.
detail::ingress_outcome send_validated(local_channel& channel,
                                       local_channel::state& st,
                                       std::shared_ptr<cucascade::data_batch>& owner,
                                       gpu_handoff::batch_footprint footprint,
                                       std::optional<std::uint64_t> sequence,
                                       local_channel::state::admission& slot)
{
  auto submit = [&](std::uint64_t position) {
    return st.submit(slot, owner, footprint, position, sequence.has_value());
  };
  if (!slot.guard.attempt() || slot.guard.attempt()->forgotten()) return submit(0);
  auto reserved = reserve_sequence(st, sequence);
  detail::ingress_outcome result;
  absl::Cleanup finish = [&] {
    if (finalize_sequence(st, reserved, result.result) && result.error) {
      try {
        channel.fail(result.error);
      } catch (...) {
      }
    }
  };
  try {
    result = submit(reserved.seq);
  } catch (...) {
    result = {ingress_result::failed, std::current_exception()};
    throw;
  }
  // The cleanup needs the cause even without named return value optimization.
  return detail::ingress_outcome{result};
}

// Only a refusal by this reservation is retryable. A callback or a stored
// failure can carry the same exception, including before preparation starts.
template <class Prepare>
void send_owned(local_channel& channel,
                local_channel::state& st,
                std::shared_ptr<cucascade::data_batch>* raw,
                std::optional<std::uint64_t> sequence,
                Prepare prepare)
{
  try {
    auto slot = st.reserve_for_send(raw);
    if (slot) {
      auto payload = prepare();
      handle_send_outcome(
        send_validated(channel, st, payload.batch, payload.footprint(), sequence, *slot));
      return;
    }
  } catch (exchange_would_block const&) {
    std::throw_with_nested(
      sirius::internal_exception("local exchange: nested capacity error during send"));
  }
  throw exchange_would_block{};
}

}  // namespace

local_channel::local_channel(std::unique_ptr<state> st) : _state(std::move(st)) {}

local_channel::~local_channel() = default;

stream_key const& local_channel::key() const noexcept { return _state->key; }

ingress_result local_channel::try_send(std::shared_ptr<cucascade::data_batch>& batch,
                                       std::optional<std::uint64_t> sequence,
                                       capacity_waiter* waiter)
{
  if (!batch) throw sirius::invalid_input_exception("GPU handoff: null batch");
  auto slot = _state->reserve(waiter);
  if (slot.blocked()) return ingress_result::would_block;
  auto const footprint = gpu_handoff::inspect_owned_batch(*batch);
  return send_validated(*this, *_state, batch, footprint, sequence, slot).result;
}

ingress_result local_channel::try_send_from(
  absl::FunctionRef<gpu_handoff::validated_local_batch()> produce,
  std::optional<std::uint64_t> sequence,
  capacity_waiter* waiter)
{
  auto slot = _state->reserve(waiter);
  if (slot.blocked()) return ingress_result::would_block;
  {
    std::lock_guard lock{_state->mutex};
    check_sequence_locked(*_state, sequence);
  }
  auto const ready = _state->preflight(slot, sequence);
  if (ready != ingress_result::accepted) return ready;

  // Declare cleanup before the payload. A rejected owner must finish
  // destruction before another producer may use this slot.
  absl::Cleanup release = [&] { slot.finish_production(); };
  auto payload          = produce().take();
  auto const current    = _state->recheck(slot);
  if (current != ingress_result::accepted) return current;
  return send_validated(*this, *_state, payload.batch, payload.footprint(), sequence, slot).result;
}

void local_channel::send(std::shared_ptr<cucascade::data_batch>&& batch,
                         std::optional<std::uint64_t> sequence)
{
  send_owned(*this, *_state, &batch, sequence, [&] {
    return prepare_local_handoff(std::move(batch)).take();
  });
}

void local_channel::send_prepared(gpu_handoff::validated_local_batch&& prepared,
                                  std::optional<std::uint64_t> sequence)
{
  send_owned(*this, *_state, nullptr, sequence, [&] { return std::move(prepared).take(); });
}

void local_channel::send_prepared(prepared_local_batch&& prepared,
                                  std::optional<std::uint64_t> sequence)
{
  send_owned(*this, *_state, &prepared.batch, sequence, [&] {
    return gpu_handoff::validated_local_batch::validate(std::move(prepared)).take();
  });
}

}  // namespace sirius::exchange
