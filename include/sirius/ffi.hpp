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

/*
 * Public C++ surface for embedding Sirius (`Context` and `Fragment`).
 * The embedder is the process that links it: Rust `sirius-ffi` or C++ tests.
 *
 * Intentionally lightweight — a small RAII wrapper that
 * forward-declares the heavy internal type — so consumers bind it without
 * pulling in sirius_context.hpp (and its cudf/rmm/duckdb includes).
 *
 * Symbols are exported with default visibility for both libsirius and the
 * loadable extension. This header is the public C++ API installed by libsirius.
 */

#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#ifndef SIRIUS_FFI_EXPORT
#define SIRIUS_FFI_EXPORT __attribute__((visibility("default")))
#endif

namespace sirius::ffi {

class Fragment;
class FragmentFactory;
class SharedAttempt;
namespace detail {
struct attempt_state;
struct execution_state;
}  // namespace detail
namespace testing {
struct context_access;
}

/// Wire transport of an object-store snapshot. `kRdma` requires a build that registers an
/// S3-over-RDMA backend and is refused otherwise.
enum class Transport : std::uint8_t { kAuto, kHttp, kRdma };
/// Where SigV4 authentication travels: in the URL query (works everywhere AWS does) or in the
/// `Authorization` header (for gateways that prefer header auth).
enum class SigningMode : std::uint8_t { kPresigned, kHeader };

/// Immutable object-store (S3 API) settings of a `Context`: the origin, region, static
/// credentials, transport, signing form and trust anchor used by every remote read of an
/// execution that captured this snapshot. Aggregate — construct with designated initializers,
/// share by pointer, derive a snapshot with new credentials through `with_credentials()`.
///
/// Supported: path-style `s3://` URIs only (`s3a://` and other schemes are refused); static
/// credentials (IAM roles and instance profiles are resolved by the caller); TLS peer
/// verification is always on; no proxy, no client certificates, no virtual-hosted addressing,
/// no automatic refresh. Members are appended only once the type ships; before the first
/// release the `transport` / `signing_mode` enums replaced string fields (rebuild embedders).
struct SIRIUS_FFI_EXPORT ObjectStoreConfig {
  /// Required. `"https://host[:port]"` or `"http://host[:port]"`; no path, query or fragment.
  const std::string endpoint;
  /// Required. SigV4 signing region.
  const std::string region;
  /// Required.
  const std::string access_key;
  /// Required. Never logged and never echoed in error texts.
  const std::string secret_key;
  /// STS temporary-credential session token; empty for long-lived keys.
  const std::string session_token;
  /// Wire transport; `Transport::kRdma` is refused unless the build registers that backend.
  const Transport transport{Transport::kAuto};
  /// SigV4 placement; see `SigningMode`.
  const SigningMode signing_mode{SigningMode::kPresigned};
  /// PEM CA bundle used to verify the endpoint's TLS certificate; empty uses the system trust
  /// store.
  const std::string ca_bundle_path;
  /// Namespace this snapshot may read: empty = the default scope, serving any `s3://` object at
  /// the endpoint that no published prefix claims; `"s3://bucket/"` or `"s3://bucket/prefix/"`
  /// limits reads to that prefix. A nonempty prefix is written with the lowercase `s3://` scheme,
  /// and its bucket consists of ASCII letters, digits, `.`, `_` or `-` and is not `.` or `..`.
  /// Whenever at least one snapshot is published, a key that cannot be matched byte-for-byte — an
  /// empty object key, an empty, `.` or `..` segment, or a raw `%` byte — is refused before
  /// binding (`object_store_scope`) regardless of which scope would serve it: the store or
  /// transport may normalize such a key into a published prefix's namespace, so even the default
  /// scope does not serve it. The gate classifies the raw key suffix when a scheme and bucket/key
  /// separator are present; scope resolution is not full URI validation. URI key spellings
  /// containing `%` are unsupported by this resolver. Key bytes are never rewritten, and only the
  /// scheme is case-folded for matching.
  const std::string uri_prefix;

  /// A new snapshot with these credentials and every other field copied from `*this`, which is
  /// left unchanged. No validation, no I/O. Use an empty token for long-lived keys.
  [[nodiscard]] std::shared_ptr<ObjectStoreConfig> with_credentials(
    const std::string& new_access_key,
    const std::string& new_secret_key,
    const std::string& new_session_token) const;
};

/// RAII handle to a Sirius engine context.
///
/// Constructing a `Context` brings up an initialized engine (a
/// `duckdb::SiriusContext`) and an embedded in-process DuckDB whose connection
/// has that engine registered as the `sirius_state` so the GPU executor can find
/// it. DuckDB is used only to lower a Substrait plan to a DuckDB
/// `LogicalOperator` (the translation step) and to own the catalog. Execution
/// runs directly on the Sirius engine, not through DuckDB's query pipeline.
///
/// Only one active engine context per process is supported. This restriction is
/// not enforced; callers must ensure context lifetimes do not overlap.
///
/// Held from Rust via `cxx::UniquePtr`; created by `make_context()` /
/// `make_context_from_config()` and freed when the `UniquePtr` drops. The
/// constructors can throw (bad config, GPU bring-up failure); the `make_*`
/// factories are bound as fallible so failures surface as errors.
class SIRIUS_FFI_EXPORT Context {
 public:
  Context();
  explicit Context(const std::string& config_path);
  ~Context();

  /// Create once before lending the primary connection to a potentially blocking query.
  /// As for make_fragment(), this Context must outlive the factory, attempts and fragments.
  std::unique_ptr<FragmentFactory> fragment_factory() const;

  Context(const Context&)            = delete;
  Context& operator=(const Context&) = delete;

  /// Executes a serialized Substrait plan on the GPU, writing the results to the
  /// Arrow C Data Interface stream at `out_stream_addr` (one schema, a sequence
  /// of record batches). `out_stream_addr` is the address of a caller-owned
  /// `ArrowArrayStream` that the caller releases per the Arrow ABI. Throws on
  /// translation or execution failure. The stream keeps the database context alive until
  /// released; its last release can tear down the engine on the releasing thread.
  void execute_substrait(const std::string& plan, std::uintptr_t out_stream_addr);

  /// The published snapshot that would serve `uri`: after the key gate below, the one with the
  /// longest `uri_prefix` the URI starts with (scheme compared case-insensitively, the rest
  /// byte-exact). After the raw-key check, the default scope matches only URIs beginning with
  /// `s3://` in either ASCII case. A lookup with no matching scope returns a null snapshot, as
  /// does a lookup when nothing is published.
  /// Administrative observation only: executions resolve against the set they captured when
  /// their binding began. Thread-safe.
  /// @throws std::runtime_error (`object_store_scope:`) when at least one snapshot is published
  /// and the key cannot be matched byte-for-byte (an empty key, an empty, `.` or `..` segment, or
  /// a raw `%` byte) — checked before any scope is selected, default scope included.
  [[nodiscard]] std::shared_ptr<ObjectStoreConfig> object_store_config_for(
    std::string_view uri) const;

  /// Publish `cfg` for the scope named by its `uri_prefix` (exact bytes; empty = the default
  /// scope), atomically replacing a snapshot already published for that key and leaving other
  /// keys unchanged. Checks `cfg` (required fields non-empty, endpoint shape, `ca_bundle_path` a
  /// readable regular file, `uri_prefix` shape) and that the configured IO backend honors every
  /// option — an option the backend would ignore is refused, nothing is silently dropped. No
  /// network access and no IO resources are created here. `execute_substrait()` and
  /// `Fragment::build()` capture the set current when their binding begins and keep it for that
  /// execution; a replacement affects later executions only. Thread-safe; may be called while
  /// queries run (logically const: the context identity is unchanged).
  /// @throws std::invalid_argument for a null `cfg` or an offending field (never a value).
  void put_object_store(std::shared_ptr<ObjectStoreConfig> cfg) const;

  /// Remove the snapshot published for `uri_prefix` (exact bytes; empty = the default scope);
  /// no-op when none is published for it. Thread-safe.
  /// @throws std::invalid_argument for a malformed prefix (never a value); the set is unchanged.
  void drop_object_store(std::string_view uri_prefix) const;

 private:
  struct Impl;
  explicit Context(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend class Fragment;
  friend class FragmentFactory;
  friend class SharedAttempt;
  friend SIRIUS_FFI_EXPORT std::unique_ptr<Fragment> make_fragment(Context& context);
  friend SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_from_config(
    const std::string& config_path, std::shared_ptr<ObjectStoreConfig> cfg);
};

/// Independent, thread-safe stop signal for one accepted submission. Safe to keep after
/// wait() or fragment destruction. Dropping the signal alone does not request cancellation.
class SIRIUS_FFI_EXPORT Cancellation {
 public:
  ~Cancellation();
  void cancel() const noexcept;

 private:
  friend class Fragment;
  Cancellation();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct AttemptKey {
  std::uint64_t query_hi, query_lo, attempt;
  bool operator==(const AttemptKey&) const = default;
};

enum class BuildState : std::uint8_t { kBuilt, kPendingMaintenance };
enum class ActivateState : std::uint8_t {
  kPendingAdmission,
  kPendingRoute,
  kActivated,
  kAlreadyActivated,
  kStopped,
  kCompleted
};

/// Thread-safe factory. Uses only immutable runtime and database references.
class SIRIUS_FFI_EXPORT FragmentFactory {
 public:
  std::unique_ptr<SharedAttempt> shared_attempt(
    AttemptKey key,
    std::chrono::steady_clock::time_point deadline =
      std::chrono::steady_clock::time_point::max()) const;

 private:
  friend class Context;
  explicit FragmentFactory(Context::Impl& context) : context_(context) {}
  Context::Impl& context_;
};

/// One host-owned logical admission. All methods may run concurrently. Dropping
/// the owner stops unfinished work. Do not destroy it during a method call.
class SIRIUS_FFI_EXPORT SharedAttempt {
 public:
  ~SharedAttempt();
  SharedAttempt(const SharedAttempt&)            = delete;
  SharedAttempt& operator=(const SharedAttempt&) = delete;
  /// Blocking, once, on a separate thread. Failure wakes all parked submissions.
  void admit() const;
  /// Apply an earlier absolute deadline to this attempt. Never waits for admission or join.
  void tighten_deadline(std::chrono::steady_clock::time_point end) const noexcept;
  std::unique_ptr<Fragment> fragment(std::uint32_t worker) const;
  void cancel() const noexcept;
  /// Seal after all preparations and submissions are dropped or joined.
  void finish() const;

 private:
  friend class FragmentFactory;
  SharedAttempt(Context::Impl& context, std::shared_ptr<detail::attempt_state> state);
  Context::Impl& context_;
  std::shared_ptr<detail::attempt_state> state_;
};

/// Thread-safe signal for a single fragment. Does not borrow the fragment or engine.
class SIRIUS_FFI_EXPORT ExecutionControl {
 public:
  void cancel() const noexcept;
  /// Requires an accepted submission. Only the first successful activation releases the worker.
  ActivateState try_activate() const;
  /// Read before checking readiness. Wait only on a blocking path, then recheck.
  std::uint64_t version() const noexcept;
  void wait_for_change(std::uint64_t seen) const;
  /// Signal after publishing a route if the activation scheduler is asleep.
  void routes_changed() const noexcept;

 private:
  friend class Fragment;
  explicit ExecutionControl(std::shared_ptr<detail::execution_state> state);
  std::shared_ptr<detail::execution_state> state_;
};

/// Facts about the effective error of one wait. A stop records where the
/// original exception arose, even when another member rethrows it. Other is
/// also returned for success, untagged errors and before a successful join.
enum class WaitOrigin : std::uint8_t {
  kOther,
  kActivationDeadline,
  kExecutionDeadline,
  kActivationCancelled,
  kExecutionCancelled,
  kCommit
};

/// Terminal outcomes of accepted executions. The optional diagnostic is never used to classify.
enum class ExecutionStatus : std::uint8_t {
  kSuccess,
  kCancelled,
  kAllocationFailure,
  kSourceError,
  kFailed
};

/// One plan fragment of a multi-fragment query, executed on this process's [`Context`].
///
/// A fragment is either **intermediate** (declares output streams, rooted in a streaming sink)
/// or a **result** fragment (no output streams, produces Arrow). Both kinds may declare input
/// streams fed by other fragments without copying.
///
/// Declare inputs and outputs, build, then relay from every sender. Execute with run() or
/// start() and wait(). Drain through relay_from() or result_to_arrow() after success.
///
/// Any number of fragments may be built before any runs; run them in any order where each
/// source finishes before its receiver's relay_from. Each fragment owns a connection. Independent
/// builds serialize with other builds and Context::execute_substrait. Independent fragments may
/// execute concurrently, subject to admission. Use one owner at a time for a fragment, including
/// relay and destruction. Ownership may move between threads.
class SIRIUS_FFI_EXPORT Fragment {
 public:
  ~Fragment();

  /// Shared path only. The control can be published before preparation or submission.
  std::unique_ptr<ExecutionControl> execution_control() const;
  BuildState prepare_shared(const std::string& substrait_plan);
  /// Submission rejection leaves no wait obligation. Success requires exactly one wait or drop.
  void submit_parked();

  /// For an independent, thread-safe route object. Install once before submission.
  /// May run before admission. The probe must own its captures, never wait for a peer,
  /// and tolerate concurrent reads.
  /// A true result must be stable. A thrown error terminates the parked execution.
  void require_route(std::function<bool()> ready);
  AttemptKey attempt_key() const;
  std::uint32_t worker() const;

  Fragment(const Fragment&)            = delete;
  Fragment& operator=(const Fragment&) = delete;

  /// Declare one column of input stream `stream_id` (in plan order). `type` is a DuckDB type
  /// name (`BIGINT`, `DECIMAL(15,2)`, `DATE`, …).
  /// @throws after build().
  void declare_input_column(std::uint64_t stream_id,
                            const std::string& name,
                            const std::string& type);

  /// Declare a sender that must close input stream `stream_id` before it ends. With none
  /// declared the stream expects single sender 0.
  /// @throws after build().
  void declare_input_sender(std::uint64_t stream_id, std::uint32_t sender_id);

  /// Declare the row count of input stream `stream_id`, summed over its senders, so the
  /// optimizer can pick a join's build side. Undeclared streams plan as 1 row. Last call wins.
  /// GPU admission (`admission_bytes_per_gpu`) does not need the count: run() takes closed
  /// inputs only, and admission sizes a closed input from the batches it holds.
  /// @throws after build().
  void declare_input_cardinality(std::uint64_t stream_id, std::uint64_t rows);

  /// Declare an output stream. A fragment with no output stream is a result fragment; two or
  /// more need declare_output_broadcast() or declare_output_hash_key(), or build() throws.
  /// @throws after build() or on duplicate id.
  void declare_output(std::uint64_t stream_id);

  /// Every output receives the full fragment output (broadcast sink). Requires at least two
  /// declared outputs: build() rejects a partition mode declared on 0 or 1 outputs rather than
  /// silently ignoring it. Mutually exclusive with declare_output_hash_key.
  /// @throws after build() or after declare_output_hash_key(), or from build() itself when
  /// fewer than two outputs are declared.
  void declare_output_broadcast();

  /// Declare one hash-partition key column for a multi-output sink. Call once per key in
  /// partition-expression order. Requires at least two declared outputs, same as
  /// declare_output_broadcast(). Mutually exclusive with declare_output_broadcast.
  /// @throws after build() or after declare_output_broadcast(), or from build() itself when
  /// fewer than two outputs are declared or the key column is out of range or of an
  /// unsupported type (integer, boolean, varchar, and decimal keys are supported).
  void declare_output_hash_key(std::uint32_t column_index);

  /// Lower and plan `substrait_plan` against the declared streams.
  /// Creates a view `sirius_stream_<id>` for each declared input stream. A failed build() rolls
  /// back and leaves the Fragment unbuilt, so it may be called again.
  /// @throws if already built, on an unknown input type name, a declared input the plan never
  /// reads, an invalid output partitioning (see declare_output*), or translation/planning
  /// failure.
  void build(const std::string& substrait_plan);

  /// Move every batch on `source`'s output stream `source_stream_id` into this fragment's
  /// input stream `input_stream_id`, then close `sender_id` on it. Must be called after
  /// a successful source run() or wait() and before this fragment starts. Both fragments must
  /// be independent or belong to the same SharedAttempt object. Checks precede transfer,
  /// except an input that already ended: that throws on the first batch, which is lost.
  /// @return number of batches moved.
  /// @throws before either fragment's build(), when the source has not run or its run() failed,
  /// after this fragment starts, when the source is a result fragment or on another Context, on an
  /// undeclared input or unknown stream id, on a sender outside the declared set, on a schema
  /// mismatch, or when the input already ended.
  std::size_t relay_from(Fragment& source,
                         std::uint64_t source_stream_id,
                         std::uint64_t input_stream_id,
                         std::uint32_t sender_id);

  /// Close sender `sender_id` on input stream `stream_id`. EOS mirror for remote senders
  /// (relay_from closes its own sender). Idempotent per sender.
  /// @throws before build() or on unknown stream/sender.
  void close_input(std::uint64_t stream_id, std::uint32_t sender_id);

  /// Execute the fragment and block until pipelines finish. Every input must be closed first
  /// (relay_from and close_input close their sender). Runs once; after a failure, build a new
  /// fragment.
  /// @throws before build(), while an input is open (the fragment stays runnable), on a second
  /// call, or on execution failure.
  void run();

  /// Submit once, returning a cancellation handle without waiting for admission. The worker
  /// owns its transaction. A throw means no worker was accepted and the fragment is unchanged.
  /// Until wait(), only destruction is allowed. Destruction stops and joins this worker.
  [[nodiscard]] std::unique_ptr<Cancellation> start();

  /// Join an outstanding start() once, including transaction cleanup and retirement.
  /// Throws for an unmatched wait(). Execution failures return a terminal status instead.
  [[nodiscard]] ExecutionStatus wait();
  /// Read on the owning thread after wait(). No second join or engine access.
  [[nodiscard]] WaitOrigin wait_origin() const noexcept;
  /// Best-effort text available after a failed wait(). May be empty for any status.
  [[nodiscard]] const std::string& execution_error() const noexcept;

  /// Write this result fragment's rows into the caller-owned ArrowArrayStream at
  /// `out_stream_addr` (Arrow C Data Interface). Same contract as Context::execute_substrait.
  /// Callable once.
  /// @throws on an intermediate fragment, before a successful run() or wait(), or when already
  /// called.
  void result_to_arrow(std::uintptr_t out_stream_addr);

  /// Batches currently parked on output stream `stream_id`. For diagnostics. 0 before build().
  /// @throws after build() on an unknown id, including any id on a result fragment.
  [[nodiscard]] std::size_t output_batch_count(std::uint64_t stream_id) const;

  /// Total rows parked on output stream `stream_id`, without draining it. A throw means the
  /// count is unknown: callers feeding declare_input_cardinality() leave the stream undeclared.
  /// @throws before build(), on an unknown id, or on a parked batch that is not GPU-resident
  ///         (a spilled batch's row count is not readable without materializing it).
  [[nodiscard]] std::uint64_t output_row_count(std::uint64_t stream_id) const;

  /// DuckDB type-name strings for each output column. Matches what declare_input_column accepts.
  /// @throws before build() or on a result fragment.
  [[nodiscard]] std::unique_ptr<std::vector<std::string>> output_types() const;

 private:
  struct Impl;
  friend struct testing::context_access;
  friend class SharedAttempt;
  void build_impl(const std::string& substrait_plan);
  explicit Fragment(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend SIRIUS_FFI_EXPORT std::unique_ptr<Fragment> make_fragment(Context& context);
};

/// Create a [`Context`] configured from built-in defaults.
SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context();

/// Create a [`Context`] configured from the YAML file at `config_path`.
SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_from_config(const std::string& config_path);

/// Create a [`Context`] configured from the YAML file at `config_path` (empty = built-in
/// defaults) with `cfg` as its object-store snapshot (nullptr = no object store). `cfg` is
/// checked as by `Context::put_object_store()` before the engine is brought up, so a rejected
/// snapshot leaves no engine state. Throws like the other factories (unreadable config file,
/// engine bring-up failure) and `std::invalid_argument` for a rejected `cfg`.
SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_from_config(
  const std::string& config_path, std::shared_ptr<ObjectStoreConfig> cfg);

/// Create a [`Fragment`] on `context`. The context must outlive it.
SIRIUS_FFI_EXPORT std::unique_ptr<Fragment> make_fragment(Context& context);

/// DuckDB view name a plan must read to consume input stream `stream_id`.
/// Fragment::build() creates this view; the plan emits a read of this name where a file scan
/// would otherwise appear.
SIRIUS_FFI_EXPORT std::unique_ptr<std::string> stream_view_name(std::uint64_t stream_id);

}  // namespace sirius::ffi
