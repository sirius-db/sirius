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

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

/**
 * @file
 * @brief The notifications exchange transports send each other, as binary strings.
 *
 * None depends on arriving in order: a frame may arrive before its batch's first frame, and an
 * end of stream before the frames it counts.
 */
namespace sirius::exchange {

/// Rides with the write of @p frames consecutive frames: receive frames [recv_frame, +frames)
/// hold bytes [k * frame size, + bytes) of batch @p batch of @p stream, which are its frames
/// [k, k + frames). Frame 0 carries the batch's encoded header.
struct frame_message {
  std::uint64_t stream{0};
  std::uint64_t batch{0};
  std::uint32_t k{0};
  std::uint32_t recv_frame{0};
  std::uint64_t bytes{0};
  std::vector<std::uint8_t> header;
  /// One write covers several frames when the sender holds consecutive credits: fewer, larger
  /// writes reach far more of NVLink's bandwidth.
  std::uint32_t frames{1};

  bool operator==(frame_message const&) const = default;
};

/// The receiver copied these frames out: the sender may write them again.
struct credit_message {
  std::vector<std::uint32_t> frames;

  bool operator==(credit_message const&) const = default;
};

/// Size of the input represented by a collective contribution.
struct input_size {
  std::uint64_t bytes                      = 0;
  std::uint64_t rows                       = 0;
  bool operator==(input_size const&) const = default;
};

/// What a sender knew of its input when it sent its estimate.
enum class input_source : std::uint8_t {
  measured,   ///< It had read all of its input, which local holds.
  projected,  ///< It projected local from its own run and had read observed_rows of its rows.
  planner     ///< It had read local, and planner is the planner's estimate for every worker.
};

/// local covers one sender. planner is a query-wide fallback and may be repeated on peers.
struct input_estimate {
  input_size local{};
  input_size planner{};
  /// For a local runtime projection, how many of local.rows the sender actually read.
  /// Otherwise local already contains the observed counts.
  std::optional<std::uint64_t> observed_rows{};

  /// Which of the three this estimate is: the one place that tells them apart.
  [[nodiscard]] input_source source() const noexcept
  {
    if (planner.rows > 0 || planner.bytes > 0) { return input_source::planner; }
    return observed_rows ? input_source::projected : input_source::measured;
  }
  /// Whether the sender had not read all of its input.
  [[nodiscard]] bool still_reading() const noexcept { return source() != input_source::measured; }

  bool operator==(input_estimate const&) const = default;
};

/// The sender sent @p batches batches of @p stream in all, and will send no more.
struct end_message {
  std::uint64_t stream{0};
  std::uint64_t batches{0};
  input_estimate input{};

  bool operator==(end_message const&) const = default;
};

/// The sender failed; every exchange with it is over.
struct error_message {
  std::string what;

  bool operator==(error_message const&) const = default;
};

/// The sender's run of query @p query failed: every stream of that query is over, on every worker.
struct abort_message {
  std::uint64_t query{0};
  std::string what;

  bool operator==(abort_message const&) const = default;
};

using message =
  std::variant<frame_message, credit_message, end_message, error_message, abort_message>;

[[nodiscard]] std::string encode(message const& m);

/// @throws sirius::invalid_input_exception on a truncated or malformed message.
[[nodiscard]] message decode(std::string_view bytes);

}  // namespace sirius::exchange
