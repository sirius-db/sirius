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

namespace sirius::meld {

/**
 * @brief An operator a Meld unit computes, which the meld_units pass put in place of the Sirius
 * operator of its kind.
 *
 * Each derives from the operator it stands in for as well, so that it is of that kind to the rest
 * of Sirius.
 */
class meld_operator {
 public:
  meld_operator()                                = default;
  meld_operator(meld_operator const&)            = delete;
  meld_operator& operator=(meld_operator const&) = delete;
  virtual ~meld_operator()                       = default;
};

}  // namespace sirius::meld
