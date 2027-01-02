// Test-only seams of the FFI layer. Not part of the public FFI (include/sirius/ffi.hpp); the
// unit tests include this header directly to make otherwise racy interleavings deterministic.
#pragma once

#include <functional>

namespace duckdb {
class ClientContext;
}
namespace sirius::ffi {
class Fragment;
}
namespace sirius::ffi::testing {

/// Use only while the owner holds an idle connection. The worker borrows it until join.
struct context_access {
  static duckdb::ClientContext& client(Fragment& fragment);
};

/// Install a hook that runs once per execution right after the execution captured its
/// object-store snapshot (publication lock already released) and before the pre-bind guard
/// consumes that capture. An empty hook removes it. Default: no hook. Thread-safe to install;
/// the hook runs on the executing thread and must not call back into the Context that is
/// executing except through thread-safe members (`object_store_config_for`, `put_object_store`,
/// `drop_object_store`).
void set_capture_pause_hook(std::function<void()> hook);

/// Install a process-wide hook before each synchronous transaction. execute_substrait and
/// Fragment::build call it before acquiring conn_mutex. Fragment::run uses its existing capture
/// and private connection. The capture-pause hook's installation and callback rules apply.
/// An empty hook clears the installed slot.
void set_transaction_entry_hook(std::function<void()> hook);

}  // namespace sirius::ffi::testing
