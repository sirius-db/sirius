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

#include "exchange/protocol.hpp"

#include "sirius/message_exception.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <type_traits>
#include <utility>

namespace sirius::exchange::protocol {
namespace {

static_assert(std::endian::native == std::endian::little);
enum class kind : std::uint8_t { frame = 0x21, credit, end, error, abort };
constexpr std::uint16_t positioned   = 1;
constexpr std::uint16_t estimated    = 2;
constexpr std::size_t max_diagnostic = 512;

void require(bool ok, std::string_view reason)
{
  if (!ok) { throw invalid_input_exception("exchange notification: {}", reason); }
}

template <typename T>
void put(std::string& out, T value)
{
  static_assert(std::is_integral_v<T> || std::is_enum_v<T>);
  out.append(reinterpret_cast<char const*>(&value), sizeof(value));
}

template <typename T>
T take(std::string_view& in)
{
  static_assert(std::is_integral_v<T> || std::is_enum_v<T>);
  require(in.size() >= sizeof(T), "truncated");
  T value;
  std::memcpy(&value, in.data(), sizeof(T));
  in.remove_prefix(sizeof(T));
  return value;
}

void put_key(std::string& out, stream_key key)
{
  put(out, key.execution.hi);
  put(out, key.execution.lo);
  put(out, key.edge);
  put(out, key.sender);
  put(out, key.receiver);
}

stream_key take_key(std::string_view& in)
{
  return {{take<std::uint64_t>(in), take<std::uint64_t>(in)},
          take<std::uint32_t>(in),
          take<std::uint32_t>(in),
          take<std::uint32_t>(in)};
}

void put_binding(std::string& out, stream_binding const& binding)
{
  require(binding.partitions != 0, "empty partition layout");
  put(out, binding.partitions);
  out.append(reinterpret_cast<char const*>(binding.schema.data()), binding.schema.size());
}

stream_binding take_binding(std::string_view& in)
{
  stream_binding binding;
  binding.partitions = take<std::uint32_t>(in);
  require(binding.partitions && in.size() >= binding.schema.size(), "invalid binding");
  std::memcpy(binding.schema.data(), in.data(), binding.schema.size());
  in.remove_prefix(binding.schema.size());
  return binding;
}

void check_frame(frame const& f, std::size_t header)
{
  require(f.frames && f.frames <= f.bytes && f.bytes <= f.stream_bytes &&
            f.k <= UINT32_MAX - f.frames && f.recv_frame <= UINT32_MAX - f.frames &&
            f.sequence != UINT64_MAX,
          "invalid write range");
  auto const outside    = f.stream_bytes - f.bytes;
  auto const full_width = f.bytes / f.frames;
  if (f.bytes % f.frames == 0 && (f.stream_bytes - 1) / UINT32_MAX < full_width) {
    // The whole batch fits in UINT32_MAX frames at this width. A larger
    // width can only increase the space needed by the preceding frames.
    require(!f.k || f.k <= outside / full_width, "invalid write range");
  } else {
    // Full frames cannot work. Even a divisible byte count could be a short
    // tail at a larger width. All other bytes must precede this run.
    auto const width = f.k ? outside / f.k : 1 + (f.bytes - 1) / f.frames;
    require(
      width && (f.k ? outside % f.k == 0 : outside == 0) && (f.bytes - 1) / width == f.frames - 1,
      "invalid partial write range");
  }
  require((f.k == 0) == (header != 0), "only frame zero carries a header");
}

frame take_frame(std::string_view& in, std::uint16_t flags)
{
  frame f{};
  f.key          = take_key(in);
  f.sequence     = take<std::uint64_t>(in);
  f.k            = take<std::uint32_t>(in);
  f.recv_frame   = take<std::uint32_t>(in);
  f.bytes        = take<std::uint64_t>(in);
  f.frames       = take<std::uint32_t>(in);
  auto const n   = take<std::uint32_t>(in);
  f.stream_bytes = take<std::uint64_t>(in);
  f.binding      = take_binding(in);
  if (flags & positioned) { f.position = take<std::uint64_t>(in); }
  require(n == in.size(), "invalid header length");
  check_frame(f, n);
  return f;
}

void put_diagnostic(std::string& out, std::string_view what, std::size_t budget)
{
  require(out.size() + 2 <= budget, "diagnostic budget exceeded");
  auto length = std::min({what.size(), max_diagnostic, budget - out.size() - 2});
  // Never split a multibyte character in a valid UTF-8 exception message.
  while (length && length < what.size() && (what[length] & 0xc0) == 0x80) {
    --length;
  }
  put(out, static_cast<std::uint16_t>(length));
  out.append(what.substr(0, length));
}

std::string take_diagnostic(std::string_view& in)
{
  auto const n = take<std::uint16_t>(in);
  require(n <= max_diagnostic && n == in.size(), "invalid diagnostic length");
  return std::string{in};
}

}  // namespace

stream_id static_stream(stream_key key, worker_t from, worker_t self)
{
  require(key.sender == from && key.receiver == self && from != self, "wrong static route");
  return stream_id_of(key.execution, key.edge);
}

std::size_t notification_budget(std::size_t local, std::size_t peer, bool staged)
{
  auto const limit   = std::min({local, peer, std::size_t{UINT32_MAX}});
  auto const wrapper = staged ? staged_overhead : 0;
  require(limit > wrapper, "no room for notification");
  return limit - wrapper;
}

std::size_t header_budget(std::size_t budget, bool has_position)
{
  auto const fixed = std::size_t{92} + (has_position ? 8 : 0);
  require(budget >= fixed, "frame envelope exceeds budget");
  return std::min<std::size_t>(budget, UINT32_MAX) - fixed;
}

std::string encode(notification const& value, std::size_t budget)
{
  budget = std::min<std::size_t>(budget, UINT32_MAX);
  std::string out;
  auto prefix = [&](kind type, std::uint16_t flags, std::size_t size) {
    require(size <= budget, "notification budget exceeded");
    out.reserve(size);
    put(out, type);
    put(out, version);
    put(out, flags);
  };
  if (auto const* f = std::get_if<frame>(&value)) {
    check_frame(*f, f->header.size());
    auto const space = header_budget(budget, f->position.has_value());
    require(f->header.size() <= space, "header exceeds budget");
    prefix(kind::frame, f->position ? positioned : 0, budget - space + f->header.size());
    put_key(out, f->key);
    put(out, f->sequence);
    put(out, f->k);
    put(out, f->recv_frame);
    put(out, f->bytes);
    put(out, f->frames);
    put(out, static_cast<std::uint32_t>(f->header.size()));
    put(out, f->stream_bytes);
    put_binding(out, f->binding);
    if (f->position) { put(out, *f->position); }
    if (!f->header.empty()) {
      out.append(reinterpret_cast<char const*>(f->header.data()), f->header.size());
    }
  } else if (auto const* c = std::get_if<credit_message>(&value)) {
    require(budget >= 8 && c->frames.size() <= (budget - 8) / 4, "credit list exceeds budget");
    prefix(kind::credit, 0, 8 + c->frames.size() * 4);
    put(out, static_cast<std::uint32_t>(c->frames.size()));
    for (auto number : c->frames) {
      put(out, number);
    }
  } else if (auto const* e = std::get_if<end>(&value)) {
    auto const& input    = e->input;
    auto const has_input = input != input_estimate{};
    prefix(kind::end, has_input ? estimated : 0, has_input ? (input.observed_rows ? 101 : 93) : 60);
    put_key(out, e->key);
    put(out, e->batches);
    put_binding(out, e->binding);
    if (has_input) {
      put(out, input.local.bytes);
      put(out, input.local.rows);
      put(out, input.planner.bytes);
      put(out, input.planner.rows);
      put(out, static_cast<std::uint8_t>(input.observed_rows.has_value()));
      if (input.observed_rows) { put(out, *input.observed_rows); }
    }
  } else if (auto const* a = std::get_if<abort>(&value)) {
    prefix(kind::abort, 0, 28);
    put(out, a->execution.hi);
    put(out, a->execution.lo);
    put(out, a->category);
    put(out, a->reason);
    put(out, a->phase);
    put_diagnostic(out, a->what, budget);
  } else {
    prefix(kind::error, 0, 6);
    put_diagnostic(out, std::get<error_message>(value).what, budget);
  }
  return out;
}

bool is_frame(std::string_view body)
{
  return !body.empty() && body.front() == static_cast<char>(kind::frame);
}

void check_staged(std::string_view body,
                  std::size_t budget,
                  worker_t from,
                  worker_t self,
                  std::uint32_t first,
                  std::uint32_t count,
                  std::size_t frame_size,
                  std::uint64_t offset,
                  std::uint64_t bytes)
{
  require(
    body.size() <= budget && take<kind>(body) == kind::frame && take<std::uint8_t>(body) == version,
    "invalid staged envelope");
  auto const flags = take<std::uint16_t>(body);
  require(flags == 0 || flags == positioned, "invalid staged flags");
  auto const f = take_frame(body, flags);
  (void)static_stream(f.key, from, self);
  // take_frame already bounds the sum. Check the byte extent before multiplying.
  require(frame_size && f.recv_frame + f.frames <= UINT64_MAX / frame_size,
          "invalid staged ring extent");
  require((f.stream_bytes - 1) / frame_size < UINT32_MAX, "batch frame count out of range");
  require(
    f.recv_frame >= first && f.frames <= count && f.recv_frame - first <= count - f.frames &&
      f.recv_frame * frame_size == offset && f.bytes == bytes &&
      (bytes - 1) / frame_size + 1 == f.frames && f.k <= (f.stream_bytes - 1) / frame_size &&
      bytes == std::min<std::uint64_t>(frame_size * f.frames, f.stream_bytes - frame_size * f.k),
    "staged write does not match its frames");
}

notification decode(std::string_view in, std::size_t budget)
{
  require(in.size() <= budget && in.size() <= UINT32_MAX, "notification exceeds budget");
  auto const type = take<kind>(in);
  require(type >= kind::frame && type <= kind::abort, "unknown kind");
  require(take<std::uint8_t>(in) == version, "unsupported version");
  auto const flags = take<std::uint16_t>(in);
  require(!flags || (type == kind::frame && flags == positioned) ||
            (type == kind::end && flags == estimated),
          "unknown flags");
  switch (type) {
    case kind::frame: {
      auto f = take_frame(in, flags);
      f.header.assign(in.begin(), in.end());
      return f;
    }
    case kind::credit: {
      auto const n = take<std::uint32_t>(in);
      require(in.size() == std::size_t{n} * 4, "invalid credit count");
      credit_message c;
      c.frames.resize(n);
      if (n) { std::memcpy(c.frames.data(), in.data(), in.size()); }
      return c;
    }
    case kind::end: {
      end e{take_key(in), take<std::uint64_t>(in), take_binding(in)};
      if (flags & estimated) {
        e.input.local       = {take<std::uint64_t>(in), take<std::uint64_t>(in)};
        e.input.planner     = {take<std::uint64_t>(in), take<std::uint64_t>(in)};
        auto const observed = take<std::uint8_t>(in);
        require(observed <= 1, "invalid estimate flag");
        if (observed) { e.input.observed_rows = take<std::uint64_t>(in); }
      }
      require(in.empty(), "trailing bytes");
      return e;
    }
    case kind::error: return error_message{take_diagnostic(in)};
    case kind::abort: {
      return abort{{take<std::uint64_t>(in), take<std::uint64_t>(in)},
                   take<std::uint16_t>(in),
                   take<std::uint16_t>(in),
                   take<std::uint16_t>(in),
                   take_diagnostic(in)};
    }
  }
  throw invalid_input_exception("exchange notification: unknown kind");
}

}  // namespace sirius::exchange::protocol
