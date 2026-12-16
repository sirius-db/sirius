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

#include "exchange/messages.hpp"

#include "sirius/exception.hpp"

#include <bit>
#include <cstring>

namespace sirius::exchange {
namespace {

static_assert(std::endian::native == std::endian::little, "exchange messages are little-endian");

// u8 kind | body, as native integers:
//   frame:  u64 stream | u64 batch | u32 k | u32 recv frame | u64 bytes | u32 frames | u32 n |
//           n header bytes
//   credit: u32 n | n x u32 frame
//   end:    u64 stream | u64 batches
//   end_with_estimate: end body | u64 local bytes, local rows, planner bytes, planner rows |
//           u8 1 if observed rows follow, else 0 | u64 observed rows
//   error:  utf-8 text to the end
//   abort:  u64 query | utf-8 text to the end
enum class kind : std::uint8_t {
  frame             = 1,
  credit            = 2,
  end               = 3,
  error             = 4,
  abort             = 5,
  end_with_estimate = 6
};

template <typename T>
void put(std::string& out, T value)
{
  out.append(reinterpret_cast<char const*>(&value), sizeof(T));
}

template <typename T>
T take(std::string_view& in)
{
  if (in.size() < sizeof(T)) {
    throw sirius::invalid_input_exception("exchange message: truncated");
  }
  T value;
  std::memcpy(&value, in.data(), sizeof(T));
  in.remove_prefix(sizeof(T));
  return value;
}

template <typename... F>
struct overloaded : F... {
  using F::operator()...;
};

void require_end(std::string_view in)
{
  if (!in.empty()) { throw sirius::invalid_input_exception("exchange message: trailing bytes"); }
}

}  // namespace

std::string encode(message const& m)
{
  std::string out;
  std::visit(overloaded{[&](frame_message const& f) {
                          put(out, kind::frame);
                          put(out, f.stream);
                          put(out, f.batch);
                          put(out, f.k);
                          put(out, f.recv_frame);
                          put(out, f.bytes);
                          put(out, f.frames);
                          put(out, static_cast<std::uint32_t>(f.header.size()));
                          out.append(reinterpret_cast<char const*>(f.header.data()),
                                     f.header.size());
                        },
                        [&](credit_message const& c) {
                          put(out, kind::credit);
                          put(out, static_cast<std::uint32_t>(c.frames.size()));
                          for (auto const frame : c.frames) {
                            put(out, frame);
                          }
                        },
                        [&](end_message const& e) {
                          bool const estimated = e.input != input_estimate{};
                          put(out, estimated ? kind::end_with_estimate : kind::end);
                          put(out, e.stream);
                          put(out, e.batches);
                          if (estimated) {
                            put(out, e.input.local.bytes);
                            put(out, e.input.local.rows);
                            put(out, e.input.planner.bytes);
                            put(out, e.input.planner.rows);
                            put(out, static_cast<std::uint8_t>(e.input.observed_rows.has_value()));
                            if (e.input.observed_rows) { put(out, *e.input.observed_rows); }
                          }
                        },
                        [&](abort_message const& a) {
                          put(out, kind::abort);
                          put(out, a.query);
                          out.append(a.what);
                        },
                        [&](error_message const& e) {
                          put(out, kind::error);
                          out.append(e.what);
                        }},
             m);
  return out;
}

message decode(std::string_view in)
{
  auto const type = take<kind>(in);
  switch (type) {
    case kind::frame: {
      frame_message f;
      f.stream     = take<std::uint64_t>(in);
      f.batch      = take<std::uint64_t>(in);
      f.k          = take<std::uint32_t>(in);
      f.recv_frame = take<std::uint32_t>(in);
      f.bytes      = take<std::uint64_t>(in);
      f.frames     = take<std::uint32_t>(in);
      if (f.frames == 0) {
        throw sirius::invalid_input_exception("exchange message: a write of no frames");
      }
      auto const n = take<std::uint32_t>(in);
      if (n != in.size()) {
        throw sirius::invalid_input_exception(
          "exchange message: a header of {} bytes in {} left", n, in.size());
      }
      if ((n == 0) != (f.k != 0)) {
        throw sirius::invalid_input_exception(
          "exchange message: frame {} with a {}-byte header; only frame 0 has one", f.k, n);
      }
      f.header.assign(in.begin(), in.end());
      return f;
    }
    case kind::credit: {
      credit_message c;
      auto const n = take<std::uint32_t>(in);
      if (n != in.size() / sizeof(std::uint32_t)) {
        throw sirius::invalid_input_exception("exchange message: credit count out of range");
      }
      c.frames.reserve(n);
      for (std::uint32_t i = 0; i < n; ++i) {
        c.frames.push_back(take<std::uint32_t>(in));
      }
      require_end(in);
      return c;
    }
    case kind::end:
    case kind::end_with_estimate: {
      end_message e;
      e.stream  = take<std::uint64_t>(in);
      e.batches = take<std::uint64_t>(in);
      if (type == kind::end_with_estimate) {
        e.input.local.bytes   = take<std::uint64_t>(in);
        e.input.local.rows    = take<std::uint64_t>(in);
        e.input.planner.bytes = take<std::uint64_t>(in);
        e.input.planner.rows  = take<std::uint64_t>(in);
        auto const observed   = take<std::uint8_t>(in);
        if (observed > 1) {
          throw sirius::invalid_input_exception("exchange message: unknown estimate field");
        }
        if (observed == 1) { e.input.observed_rows = take<std::uint64_t>(in); }
      }
      require_end(in);
      return e;
    }
    case kind::error: return error_message{std::string{in}};
    case kind::abort: {
      abort_message a;
      a.query = take<std::uint64_t>(in);
      a.what  = std::string{in};
      return a;
    }
  }
  throw sirius::invalid_input_exception("exchange message: unknown kind");
}

}  // namespace sirius::exchange
