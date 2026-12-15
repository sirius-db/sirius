// Test-only seams of the FFI layer. Not part of the public FFI (include/sirius/ffi.hpp); the
// unit tests include this header directly to make otherwise racy interleavings deterministic.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stop_token>
#include <string>

namespace duckdb {
class Connection;
}  // namespace duckdb

namespace sirius::op::scan::lake {
struct scan_observer;
struct lake_limits;
struct position_limits;
struct preparation_observer;
}  // namespace sirius::op::scan::lake

namespace sirius::scan_manager {
struct reservation_provider;
}  // namespace sirius::scan_manager

namespace sirius::ffi {
class Context;
class Fragment;
}  // namespace sirius::ffi

namespace sirius::ffi::testing {

/// Install a hook that runs once per execution right after the execution captured its
/// object-store snapshot (publication lock already released) and before the pre-bind guard
/// consumes that capture. An empty hook removes it. Default: no hook. Thread-safe to install;
/// the hook runs on the executing thread and must not call back into the Context that is
/// executing except through thread-safe members (`object_store_config_for`, `put_object_store`,
/// `drop_object_store`).
void set_capture_pause_hook(std::function<void()> hook);

/// Install a process-wide hook invoked before each in_transaction attempt, before conn_mutex is
/// acquired. This includes execute_substrait, Fragment::build and Fragment::run; run uses its
/// existing capture. The same installation and callback restrictions as the capture-pause hook
/// apply. An empty hook clears the installed slot.
void set_transaction_entry_hook(std::function<void()> hook);

/// Runs `body` with the Context's connection, serialized with the Context's calls. No
/// transaction is open.
void with_connection(Context& context, std::function<void(duckdb::Connection&)> body);

/// The provider key the plan of a built fragment registered for its scan `scan_id`.
/// @throws std::out_of_range when the fragment is not built or does not declare the scan
[[nodiscard]] std::string lake_provider_key(const Fragment& fragment, std::uint64_t scan_id);

// The six hooks below are reached by the tests of the Rust wrapper and of its users as well,
// which link the library: they are exported from it.
/// The commit of the next build() on `context` fails.
__attribute__((visibility("default"))) void fail_next_build_commit(Context& context);
/// Takes fail_next_build_commit() back when no build() has reached its commit since.
__attribute__((visibility("default"))) void clear_build_commit_fault(Context& context);
/// The next run() of `fragment` executes, and its commit fails.
__attribute__((visibility("default"))) void fail_next_run_commit(Fragment& fragment);
/// The next export of `fragment` fails, after a successful run and commit.
__attribute__((visibility("default"))) void fail_next_export(Fragment& fragment);
/// The next lake outcome `fragment` fails with has no detail, as when the detail cannot be
/// allocated.
__attribute__((visibility("default"))) void fail_next_detail_allocation(Fragment& fragment);
/// A declaring call of `fragment` fails to allocate at the buffer of its own that it would
/// grow after `allocations` others: an injected std::bad_alloc at the bridge's own copies.
__attribute__((visibility("default"))) void fail_declaring_allocation_after(
  Fragment& fragment, std::size_t allocations);
/// The next build() of `fragment` replaces the source of its scan `scan_id` by a source of the
/// same types without rows, before the finished plan is checked.
void substitute_lake_source_once(Fragment& fragment, std::uint64_t scan_id);

/// The observer of the scans `fragment` declares. Set before build().
void set_lake_observer(Fragment& fragment, std::shared_ptr<op::scan::lake::scan_observer> observer);
/// Counts, in `factory_requests` of the observer, every request for an I/O context that a scan
/// of `context` makes which is not a declared scan: the reads of Context::execute_substrait()
/// and of a fragment's ordinary inputs. Null removes it.
void set_context_lake_observer(Context& context,
                               std::shared_ptr<op::scan::lake::scan_observer> observer);

/// The bytes the declaring calls of `fragment` copied into buffers of their own.
[[nodiscard]] std::uint64_t declared_bytes_copied(const Fragment& fragment);

/// Position limits apply at prepare(), declaration limits at build().
void set_lake_position_limits(Fragment& fragment, op::scan::lake::position_limits const& limits);
void set_lake_limits(Fragment& fragment, op::scan::lake::lake_limits const& limits);
void set_lake_preparation_observer(Fragment& fragment,
                                   std::shared_ptr<op::scan::lake::preparation_observer> observer);
/// Cancels preparation only, up to the final stop check.
void set_lake_stop_token(Fragment& fragment, std::stop_token stop);
/// Overrides retained positions only. The reader still uses the engine's host space.
void set_lake_reservation_provider(Fragment& fragment,
                                   std::shared_ptr<scan_manager::reservation_provider> provider);
/// Row groups are numbered from zero across sidecars in first-declaration order.
void fail_lake_sidecar_read_at(Fragment& fragment, std::uint64_t chunk_index);
/// Holds the last-use fence, delaying both publication and failure cleanup.
[[nodiscard]] std::shared_ptr<void> hold_lake_last_use(Fragment& fragment);

}  // namespace sirius::ffi::testing
