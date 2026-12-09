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
#include <span>
#include <string>
#include <string_view>
#include <vector>

#ifndef SIRIUS_FFI_EXPORT
#define SIRIUS_FFI_EXPORT __attribute__((visibility("default")))
#endif

namespace sirius::ffi {

class Fragment;

/// What a call that takes one reports about a lake scan: the class, the reason and the phase of
/// its failure, as the numbers of the engine's enumerations. One per call, owned by the caller.
/// A call clears it on entry, leaves it clear on success, and fills it when it fails with a lake
/// outcome; a failure that is not one leaves it clear. The call throws either way. Filling it
/// allocates nothing.
struct LakeStatus {
  bool present         = false;
  std::uint8_t cls     = 0;  ///< outcome class
  std::uint16_t reason = 0;  ///< reason
  std::uint8_t phase   = 0;  ///< phase
};

/// One compiled reason: its number, its name and the number of its class.
struct LakeReasonInfo {
  std::uint16_t number;
  std::string_view name;
  std::uint8_t cls;
};

/// The object stores a host authorizes for the declared scans of a fragment: checked once by
/// make_object_store_set(), immutable, shared. Opaque.
class ObjectStoreSet;
struct testing_access;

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
  friend struct testing_access;
  friend SIRIUS_FFI_EXPORT std::unique_ptr<Fragment> make_fragment(Context& context);
  friend SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_from_config(
    const std::string& config_path, std::shared_ptr<ObjectStoreConfig> cfg);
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
/// source runs before its receiver's relay_from. build(), run() and Context::execute_substrait
/// execute one at a time per Context: a concurrent call waits for the one in progress. run() and
/// destruction may happen on a thread other than build()'s.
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

  /// Lower and plan `substrait_plan` against the declared streams.
  /// Creates a view `sirius_stream_<id>` for each declared input stream. A failed build() rolls
  /// back and leaves the Fragment unbuilt, so it may be called again.
  /// @throws if already built, on an unknown input type name, a declared input the plan never
  /// reads, an invalid output partitioning (see declare_output*), or translation/planning
  /// failure.
  void build(const std::string& substrait_plan);

  /// @name Declared scans
  /// A fragment declares the scans its plan reads, each under an id of its own choice, and
  /// reads scan `id` as the named table `lake_scan_name(id)`: exactly once, as a name of that
  /// one part, without an output mapping, and only the scans it declares. The read states the
  /// scan's columns: its base schema lists the declared names, in the declared order, each with
  /// the Substrait type of
  /// its declared type (bool, i8, i16, i32, i64, fp32, fp64, string or varchar); a scan that
  /// declares an unsigned column cannot be read by a plan. A scan is declared with
  /// scan_begin(), its columns, delete files and files in that order of dependency, and
  /// scan_end(), once per fragment and before build(). Numbers are those of the engine's
  /// enumerations. A present optional says so with its flag. The value of a version that is
  /// absent is empty; the kind of an absent version and the value of an absent field id or row
  /// count are not read.
  ///
  /// A call checks what it can on the caller's memory — tags, sizes, counts, texts and the end
  /// of each byte range — before it copies any of it.
  ///
  /// Every call takes a LakeStatus (see there). While `lake_scan.enabled` is off, each of these
  /// calls fails as (unsupported, lake_disabled, construction). After a call for a scan failed,
  /// every later call for that scan fails, and so does build(): no part of a declaration that
  /// failed is built.
  /// @{

  /// Begins scan `scan_id`: a request of version 1 for Parquet files.
  void scan_begin(std::uint64_t scan_id,
                  std::uint8_t profile,
                  std::uint32_t profile_version,
                  std::string_view selector,
                  std::string_view label,
                  LakeStatus& status);
  /// Adds a column, in declared order. `type` is the number of a scalar sirius::type_id.
  void scan_add_column(std::uint64_t scan_id,
                       std::string_view name,
                       std::uint8_t type,
                       bool nullable,
                       bool has_field_id,
                       std::int32_t field_id,
                       std::uint8_t missing,
                       LakeStatus& status);
  /// Adds a delete file. @return the index a file's `delete_refs` name it by.
  [[nodiscard]] std::uint32_t scan_add_delete_file(std::uint64_t scan_id,
                                                   std::uint8_t kind,
                                                   std::string_view location,
                                                   std::uint64_t size,
                                                   bool has_version,
                                                   std::uint8_t version_kind,
                                                   std::string_view version,
                                                   LakeStatus& status);
  /// Adds a data file: whole (`ranged` false, both slices empty) or by byte ranges (`ranged`
  /// true, both slices non-empty and of equal length; range i is `range_lengths[i]` bytes from
  /// `range_starts[i]`).
  void scan_add_file(std::uint64_t scan_id,
                     std::string_view location,
                     std::uint64_t size,
                     bool has_version,
                     std::uint8_t version_kind,
                     std::string_view version,
                     bool ranged,
                     std::span<const std::uint64_t> range_starts,
                     std::span<const std::uint64_t> range_lengths,
                     bool has_row_count,
                     std::uint64_t row_count,
                     std::string_view delete_key,
                     std::uint8_t visibility,
                     std::span<const std::uint32_t> delete_refs,
                     LakeStatus& status);
  /// Ends scan `scan_id`: checks the declaration as a whole.
  void scan_end(std::uint64_t scan_id, LakeStatus& status);
  /// Designates the stores of the declared scans' `s3://` locations for the next build(). At
  /// most once per build attempt: an attempt takes the set, and a failed one keeps nothing of
  /// it. Without a set, a declared `s3://` location is refused; the object stores published on
  /// the Context never serve a declared scan.
  void bind_object_stores(std::shared_ptr<const ObjectStoreSet> set, LakeStatus& status);
  /// @}

  /// @name Calls that report a lake outcome
  /// As the calls of the same name, with a LakeStatus. A call whose precondition is unmet fails
  /// as (invalid, lake_call_order, the call's phase) and has started nothing. relay_from()
  /// checks what it can before a batch moves, and only such a check is a precondition: an
  /// input that already ended refuses a batch that has left the source, which fails as the
  /// call without a status does. A fragment that declares scans gives nothing out of a run
  /// before the commit of that run has succeeded: until then result_to_arrow() and relay_from()
  /// from it refuse, and the counts are 0. When its run() or the commit failed it is finished:
  /// each later call that would give out its rows or count them fails with the cause of that
  /// failure.
  /// @{
  void build(const std::string& substrait_plan, LakeStatus& status);
  /// Prepares what the declared scans need before they run. Nothing of this build needs it: a
  /// built fragment may run without it, and the call starts nothing.
  void prepare(LakeStatus& status);
  void run(LakeStatus& status);
  std::size_t relay_from(Fragment& source,
                         std::uint64_t source_stream_id,
                         std::uint64_t input_stream_id,
                         std::uint32_t sender_id,
                         LakeStatus& status);
  void result_to_arrow(std::uintptr_t out_stream_addr, LakeStatus& status);
  /// @}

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

  /// Execute the fragment and block until pipelines finish. Every input must be closed first
  /// (relay_from and close_input close their sender). Runs once; after a failure, build a new
  /// fragment.
  /// @throws before build(), while an input is open (the fragment stays runnable), on a second
  /// call, or on execution failure.
  void run();

  /// Write this result fragment's rows into the caller-owned ArrowArrayStream at
  /// `out_stream_addr` (Arrow C Data Interface). Same contract as Context::execute_substrait.
  /// Callable once.
  /// @throws on an intermediate fragment, before a successful run(), or when already called.
  void result_to_arrow(std::uintptr_t out_stream_addr);

  /// Batches currently parked on output stream `stream_id`. For diagnostics. 0 before build().
  /// @throws after build() on an unknown id, including any id on a result fragment; the cause
  /// of a fragment that declares scans and failed for good.
  [[nodiscard]] std::size_t output_batch_count(std::uint64_t stream_id) const;

  /// Total rows parked on output stream `stream_id`, without draining it. A throw means the
  /// count is unknown: callers feeding declare_input_cardinality() leave the stream undeclared.
  /// @throws before build(), on an unknown id, or on a parked batch that is not GPU-resident
  ///         (a spilled batch's row count is not readable without materializing it); the cause
  ///         of a fragment that declares scans and failed for good.
  [[nodiscard]] std::uint64_t output_row_count(std::uint64_t stream_id) const;

  /// DuckDB type-name strings for each output column. Matches what declare_input_column accepts.
  /// @throws before build() or on a result fragment.
  [[nodiscard]] std::unique_ptr<std::vector<std::string>> output_types() const;

 private:
  struct Impl;
  explicit Fragment(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend struct testing_access;

  friend SIRIUS_FFI_EXPORT std::unique_ptr<Fragment> make_fragment(Context& context);
};

/// Every reason this library was compiled with, once.
[[nodiscard]] SIRIUS_FFI_EXPORT std::span<const LakeReasonInfo> lake_reason_catalog() noexcept;

/// The name of the table a plan reads to consume declared scan `scan_id`. An id above INT64_MAX
/// is refused as (invalid, lake_invalid_field, construction): a plan cannot name it.
[[nodiscard]] SIRIUS_FFI_EXPORT std::unique_ptr<std::string> lake_scan_name(std::uint64_t scan_id,
                                                                            LakeStatus& status);

/// Checks every configuration as Context::put_object_store() does, without network access, and
/// returns the set. Equal configurations of one prefix collapse; conflicting ones are refused.
/// @throws std::invalid_argument that names the refused field, never its value
[[nodiscard]] SIRIUS_FFI_EXPORT std::shared_ptr<const ObjectStoreSet> make_object_store_set(
  std::span<const std::shared_ptr<ObjectStoreConfig>> configs);

/// Whether two sets authorize the same stores with the same settings.
[[nodiscard]] SIRIUS_FFI_EXPORT bool object_store_sets_equal(const ObjectStoreSet& a,
                                                             const ObjectStoreSet& b) noexcept;

/// The version of the lake-scan ABI of this library: 1. A loader may look the symbol up before
/// it binds any other lake symbol; a library without it has no lake-scan entry.
extern "C" SIRIUS_FFI_EXPORT std::uint32_t sirius_lake_abi_version_v1() noexcept;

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
