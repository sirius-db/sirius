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

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>

namespace sirius::op {

/**
 * @brief Which hash joins may use Early Probe Activation (see `early_probe_activation.hpp`)
 *
 * An internal ablation control: `operator_params::early_probe` carries it into planning, and only
 * the test-only setting `sirius_test_early_probe_activation` can change it.
 */
enum class early_probe_mode : std::uint8_t {
  off,           ///< No join; every join uses Ordinary Probe Activation only
  filter_joins,  ///< Joins whose Publication Plan is enabled
  all_joins      ///< Every eligible join, with or without a Publication Plan
};

/**
 * @brief The spelling of @p mode in the test-only setting and in logs
 */
[[nodiscard]] constexpr std::string_view to_string(early_probe_mode mode) noexcept
{
  switch (mode) {
    case early_probe_mode::off: return "off";
    case early_probe_mode::filter_joins: return "filter_joins";
    case early_probe_mode::all_joins: return "all_joins";
  }
  return "invalid";
}

/**
 * @brief Parses a spelling produced by `to_string(early_probe_mode)`
 *
 * @return The mode, or nullopt when @p text names none
 */
[[nodiscard]] constexpr std::optional<early_probe_mode> parse_early_probe_mode(
  std::string_view text) noexcept
{
  for (auto const mode : std::array{
         early_probe_mode::off, early_probe_mode::filter_joins, early_probe_mode::all_joins}) {
    if (text == to_string(mode)) { return mode; }
  }
  return std::nullopt;
}

}  // namespace sirius::op
