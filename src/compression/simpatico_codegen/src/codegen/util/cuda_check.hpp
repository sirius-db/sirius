// SPDX-License-Identifier: Apache-2.0
// Shared CUDA runtime and driver error checks: throw an exception tagged with `context` when a
// CUDA call fails, so callers can propagate cleanly instead of open-coding the same if/throw.
// The device being out of memory is an rmm::out_of_memory, as it is when RMM meets it: a caller
// that retries allocation failures retries this one too. A kernel launch can report it, since
// the CUDA runtime allocates device memory of its own. Every other failure is a
// std::runtime_error. nvcomp-status checks stay local to the nvcomp layer.
#pragma once

#include <rmm/error.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace simpatico {

inline void throw_if_cuda_error(cudaError_t err, const char* context)
{
  if (err == cudaSuccess) return;
  auto message = std::string(context) + ": " + cudaGetErrorString(err);
  if (err == cudaErrorMemoryAllocation) {
    // The caller retries: a status that a runtime call returned stays the thread's last error
    // and would fail the next launch check.
    (void)cudaGetLastError();
    throw rmm::out_of_memory(message);
  }
  throw std::runtime_error(message);
}

inline void throw_if_cu_error(CUresult result, const char* context)
{
  if (result == CUDA_SUCCESS) return;
  const char* name        = nullptr;
  const char* description = nullptr;
  cuGetErrorName(result, &name);
  cuGetErrorString(result, &description);
  auto message = std::string(context) + ": " + (name ? name : "<unknown>") + " (" +
                 (description ? description : "?") + ")";
  if (result == CUDA_ERROR_OUT_OF_MEMORY) { throw rmm::out_of_memory(message); }
  throw std::runtime_error(message);
}

}  // namespace simpatico
