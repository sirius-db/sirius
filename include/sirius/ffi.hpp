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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#ifndef SIRIUS_FFI_EXPORT
#define SIRIUS_FFI_EXPORT __attribute__((visibility("default")))
#endif

namespace sirius::ffi {

class Fragment;

/// Wire transport of an object-store snapshot. `kRdma` requires a build that registers an
/// S3-over-RDMA backend and is refused otherwise.
enum class Transport : std::uint8_t { kAuto, kHttp, kRdma };
/// Where SigV4 authentication travels: in the URL query (works everywhere AWS does) or in the
/// `Authorization` header (for gateways that prefer header auth).
enum class SigningMode : std::uint8_t { kPresigned, kHeader };
/// How a fragment's exchange output routes its rows to workers (see
/// Fragment::declare_exchange_output()).
enum class ExchangeMode : std::uint8_t { kHash, kGather, kBroadcast };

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

  /// Stops query group `query` on this Context (see Fragment::set_query_group()) with `reason`:
  /// a member that waits for admission or for rows, or that executes, ends, and its wait()
  /// reports `reason`. With `normal_end` the host has what it needed from the query: a member
  /// this stops is cancelled, not failed. Without it the exchange query of that number also
  /// fails on every worker, as with abort_exchange_query(). A query that has no member here yet
  /// is recorded as ended, so its fragments are refused when they start. Thread-safe.
  void cancel_query(std::uint64_t query, const std::string& reason, bool normal_end) const;

  /// The host has finished with exchange query `query` on this worker (see
  /// Fragment::set_exchange_query()), whether it succeeded or was aborted: waits, up to a minute,
  /// until the exchange holds none of the batches this worker sent for it, then drops what it keeps
  /// for the query and whatever still arrives for it. Call it once every fragment of the query on
  /// this worker has returned from run(); no fragment's own end does this, since a later fragment
  /// of the query may still be to come. Does not wait for a run in progress, and does nothing on
  /// a context without a connected exchange. Thread-safe.
  void end_exchange_query(std::uint64_t query);

  /// Fails exchange query `query` on every worker with `reason`: a fragment of it that is running,
  /// or runs later, fails instead of waiting for rows. A fragment whose run() fails does this
  /// itself; this is for a failure the host learns of elsewhere. Does not wait for a run in
  /// progress, and does nothing on a context without a connected exchange. Thread-safe.
  void abort_exchange_query(std::uint64_t query, const std::string& reason);

 private:
  struct Impl;
  explicit Context(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend class Fragment;
  friend SIRIUS_FFI_EXPORT std::unique_ptr<Fragment> make_fragment(Context& context);
  friend SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_from_config(
    const std::string& config_path, std::shared_ptr<ObjectStoreConfig> cfg);
  friend SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_with_exchange(
    const std::string& config_path, const std::string& peers, std::uint32_t worker);
};

/// One plan fragment of a multi-fragment query, executed on this process's [`Context`].
///
/// A fragment is either **intermediate** (declares output streams, rooted in a streaming sink)
/// or a **result** fragment (no output streams, produces Arrow). Both kinds may declare input
/// streams fed by other fragments without copying.
///
/// Usage order: declare inputs/outputs → build → relay_from every sender → run →
/// drain via relay_from or result_to_arrow.
///
/// Any number of fragments may be built before any runs; run them in any order where each
/// source runs before its receiver's relay_from. run() and destruction may happen on a thread
/// other than build()'s.
///
/// Each Fragment has its own connection to the Context's database, so the fragments of one
/// Context may be made, built and run at the same time on different threads, and beside
/// Context::execute_substrait. A fragment that reads an exchange input can therefore wait in
/// run() while the fragment that sends to it is built and run. One Fragment is still one
/// thread's at a time: its own build() and run() wait for each other.
///
/// A run that is not a member of a query group (see set_query_group()) holds one of the
/// engine's query admission permits from its start until it returns; build() holds none. The limit
/// is `sirius.max_concurrent_queries`, 1 by default, so by default runs still execute one at a
/// time. To run N fragments at once, configure a limit of N or more, which requires
/// `per_stream_reservation: false` (the default). A run that finds no permit waits for one, as a
/// query does. A fragment that waits for its senders keeps its permit, so with a limit too small to
/// admit those senders too, none of them ever runs. Context::abort_exchange_query() ends that wait:
/// the receiver fails and gives its permit back, and each sender fails once it is admitted.
class SIRIUS_FFI_EXPORT Fragment {
 public:
  ~Fragment();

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

  /// The number of the query this fragment is part of, for its exchange edges: the same on every
  /// worker, for every fragment of the query, from 1 to 2^44 - 1. Required by
  /// declare_exchange_input() and declare_exchange_output(), and the Context must have been made
  /// by make_context_with_exchange(). A number is used for one query per Context: once
  /// Context::end_exchange_query() ended it, build() refuses a fragment that reads an exchange
  /// input of it.
  /// @throws after build().
  void set_exchange_query(std::uint64_t query);

  /// The fragment's run is a member of its query's group on this Context: the fragments of one
  /// host query, which the engine admits once. The group's number is that of
  /// set_exchange_query(), which is therefore required. `expected_members` is how many fragments
  /// of the query this Context gets; the group is complete once that many have started.
  /// `timeout_ms`, when not zero, stops the group that long after its first member started.
  /// Every fragment of one query states the same two values, or its start() is refused.
  ///
  /// The members share one admission permit, so a fragment that waits for rows does not keep its
  /// senders from running, whatever the limit. A failure of one member, Context::cancel_query()
  /// or the timeout stops them all, and every wait() then reports that one cause. The group ends
  /// when it is complete or stopped and its last member is over: the exchange then forgets the
  /// query, and a fragment that names it later is refused.
  /// @throws after build().
  void set_query_group(std::uint32_t expected_members, std::uint64_t timeout_ms);

  /// Input stream `stream_id` (its columns declared with declare_input_column()) arrives through
  /// exchange `exchange_id` of the fragment's query, from `sender_count` workers, instead of by
  /// relay_from() or push_received(). run() waits for every sender to end it. The fragment starts
  /// to receive in build(): if build() then fails, the rows that arrive before another attempt
  /// are lost, so abort the query instead of building again.
  /// @throws after build().
  void declare_exchange_input(std::uint64_t stream_id,
                              std::uint32_t exchange_id,
                              std::uint32_t sender_count);

  /// The fragment's output goes to other workers through exchange `exchange_id` of its query,
  /// instead of to output streams. kHash: by a hash of `key_columns`, part i of the split to
  /// `target_workers[i]`. kBroadcast: every row to every worker of `target_workers`. For both,
  /// empty `target_workers` means every worker. kGather: every row to the one worker in
  /// `target_workers`.
  /// @throws after build(), on a second call, on a gather without exactly one target, or from
  /// build() itself when output streams are declared too, on key columns that do not fit the
  /// mode or the plan's output, or on targets that are not distinct workers.
  void declare_exchange_output(std::uint32_t exchange_id,
                               ExchangeMode mode,
                               const std::vector<std::uint32_t>& key_columns,
                               const std::vector<std::uint32_t>& target_workers);

  /// Lower and plan `substrait_plan` against the declared streams.
  /// Creates a temporary view `sirius_stream_<id>` on this fragment's connection for each
  /// declared input stream, so other fragments may read the same stream id. A failed build()
  /// rolls back and leaves the Fragment unbuilt, so it may be called again.
  /// @throws if already built, on an unknown input type name, a declared input the plan never
  /// reads, an invalid output partitioning (see declare_output*), or translation/planning
  /// failure.
  void build(const std::string& substrait_plan);

  /// Move every batch on `source`'s output stream `source_stream_id` into this fragment's
  /// input stream `input_stream_id`, then close `sender_id` on it. Must be called after
  /// source.run() and before this->run(). Every check below runs before any data moves, except
  /// an input that already ended: that throws on the first batch, which is lost.
  /// @return number of batches moved.
  /// @throws before either fragment's build(), when the source has not run or its run() failed,
  /// after this->run(), when the source is a result fragment or on another Context, on an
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

  /// Starts the fragment's run on a thread of the engine and returns: it waits neither for
  /// admission nor for rows. Every input must be closed first (relay_from and close_input close
  /// their sender), except one read from the exchange. Starts once; after a failure, build a new
  /// fragment.
  /// @throws before build(), while an input is open (the fragment stays startable), on a second
  /// call, or when the fragment's query group refuses it (the fragment has then failed).
  void start();

  /// Blocks until the run that start() began is over. It returns no rows: a result fragment's
  /// are read with result_to_arrow().
  /// @return true when the run completed; false when it was stopped because the host ended its
  /// query normally (Context::cancel_query() with `normal_end`).
  /// @throws before start(); on execution failure; or with the cause that stopped the
  /// fragment's query group.
  bool wait();

  /// start(), then wait(), which throws when the run did not complete.
  void run();

  /// Write this result fragment's rows into the caller-owned ArrowArrayStream at
  /// `out_stream_addr` (Arrow C Data Interface). Same contract as Context::execute_substrait.
  /// Callable once.
  /// @throws on an intermediate fragment, before a successful run(), or when already called.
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

/// Create a [`Context`] that is worker `worker` of a fixed world of engines, configured from the
/// YAML file at `config_path` (empty = built-in defaults). `peers` is the "host:port" of every
/// worker's exchange listener, comma-separated in worker order, the same on every worker. With two
/// or more peers this connects to all of them before it returns, so start every worker's context
/// together. The context is host-planned: a plan's scans read exactly the files it names, and the
/// engine adds no exchange of its own.
/// @throws std::invalid_argument when `worker` is not below the number of peers.
SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_with_exchange(
  const std::string& config_path, const std::string& peers, std::uint32_t worker);

/// Create a [`Fragment`] on `context`. The context must outlive it.
SIRIUS_FFI_EXPORT std::unique_ptr<Fragment> make_fragment(Context& context);

/// DuckDB view name a plan must read to consume input stream `stream_id`.
/// Fragment::build() creates this view; the plan emits a read of this name where a file scan
/// would otherwise appear.
SIRIUS_FFI_EXPORT std::unique_ptr<std::string> stream_view_name(std::uint64_t stream_id);

}  // namespace sirius::ffi
