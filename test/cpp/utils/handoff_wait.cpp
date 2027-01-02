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

#include <cuda_runtime_api.h>

#include <atomic>

// Observe only the scoped worker. Never inject a status or change the real wait.
namespace sirius::test {
thread_local std::atomic<bool>* pending_handoff_wait = nullptr;
}

extern "C" cudaError_t __real_cudaEventSynchronize(cudaEvent_t);
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);

extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t event)
{
  if (auto* flag = sirius::test::pending_handoff_wait;
      flag && cudaEventQuery(event) == cudaErrorNotReady) {
    flag->store(true);
  }
  return __real_cudaEventSynchronize(event);
}

extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream)
{
  if (auto* flag = sirius::test::pending_handoff_wait;
      flag && cudaStreamQuery(stream) == cudaErrorNotReady) {
    flag->store(true);
  }
  return __real_cudaStreamSynchronize(stream);
}
