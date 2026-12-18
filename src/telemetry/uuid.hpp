/*
 * Copyright 2025, Sirius Contributors.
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

#include "telemetry-bridge/gen/quent.hpp"

#include <optional>
#include <string_view>

namespace sirius::telemetry {

/// Parses a UUID sent as text, e.g. "01a25f68-abd9-7075-b3fe-3b99361ff238", into a Quent UUID.
/// std::nullopt when the text is not a UUID.
[[nodiscard]] std::optional<quent::Uuid> parse_uuid(std::string_view text);

}  // namespace sirius::telemetry
