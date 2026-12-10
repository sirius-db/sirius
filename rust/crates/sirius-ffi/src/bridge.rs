//! Low-level bindings to `include/sirius/ffi.hpp`.

// The `# Safety` docs on the unsafe bridge fns live on the declarations below;
// cxx's macro expansion hides them from clippy's `missing_safety_doc`, so allow
// it for the generated module.
#[allow(clippy::missing_safety_doc, clippy::too_many_arguments)]
#[cxx::bridge(namespace = "sirius::ffi")]
mod ffi {
    /// Wire transport of an object-store snapshot (mirrors `sirius::ffi::Transport`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    #[repr(u8)]
    enum Transport {
        #[default]
        kAuto,
        kHttp,
        kRdma,
    }
    /// SigV4 placement (mirrors `sirius::ffi::SigningMode`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    #[repr(u8)]
    enum SigningMode {
        #[default]
        kPresigned,
        kHeader,
    }

    /// Named fields for building an [`ObjectStoreConfig`] snapshot; see the C++ struct for
    /// the meaning of each field. `Debug` redacts all seven text values; transport and
    /// signing mode remain visible.
    #[derive(Clone, Default)]
    struct ObjectStoreConfigArgs {
        endpoint: String,
        region: String,
        access_key: String,
        secret_key: String,
        session_token: String,
        transport: Transport,
        signing_mode: SigningMode,
        ca_bundle_path: String,
        uri_prefix: String,
    }

    /// What a call reports about a declared scan (mirrors `sirius::ffi::LakeStatus`): the
    /// class, the reason and the phase of its failure, as the engine's numbers. `present` is
    /// false after a success and after a failure that is not a lake outcome.
    #[derive(Clone, Copy, Debug, Default)]
    struct RawLakeStatus {
        present: bool,
        cls: u8,
        reason: u16,
        phase: u8,
    }

    /// One reason the linked library was compiled with.
    #[derive(Clone, Debug)]
    struct LakeReasonRow {
        number: u16,
        name: String,
        cls: u8,
    }

    unsafe extern "C++" {
        include!("sirius/ffi.hpp");
        include!("sirius-ffi/src/shim.hpp");

        // The enums are defined by the C++ header; these declarations make CXX check the shared
        // declarations above against them instead of emitting a second definition.
        type Transport;
        type SigningMode;

        /// RAII handle to an initialized Sirius engine context.
        type Context;

        /// Construct an initialized [`Context`] from built-in defaults, owned by
        /// the returned `UniquePtr`.
        fn make_context() -> Result<UniquePtr<Context>>;

        /// Construct an initialized [`Context`] from the YAML config file at
        /// `config_path`, owned by the returned `UniquePtr`. `config_path` binds
        /// to the C++ `const std::string&` parameter.
        fn make_context_from_config(config_path: &CxxString) -> Result<UniquePtr<Context>>;

        /// Execute a serialized Substrait plan on the GPU, writing the results
        /// into the Arrow C Data Interface stream at `out_stream_addr` — the
        /// address (as `usize`) of a caller-owned `ArrowArrayStream` the caller
        /// releases per the Arrow ABI. `plan` binds to the C++ `const
        /// std::string&` and carries the protobuf-encoded `substrait::Plan`
        /// bytes. Bound as fallible: translation or execution failure surfaces as
        /// `Err(cxx::Exception)`.
        ///
        /// # Safety
        /// `out_stream_addr` must be the address of a valid, writable
        /// `ArrowArrayStream` that outlives this call; C++ writes the result
        /// stream through it. The safe [`crate::SiriusContext`] wrapper upholds this.
        unsafe fn execute_substrait(
            self: Pin<&mut Context>,
            plan: &CxxString,
            out_stream_addr: usize,
        ) -> Result<()>;

        /// Immutable object-store (S3 API) settings of a [`Context`]; built once from
        /// [`ObjectStoreConfigArgs`] and shared by pointer. Field semantics are documented on
        /// the C++ struct.
        type ObjectStoreConfig;

        /// Build a snapshot from named fields. No validation and no I/O here; the snapshot is
        /// checked when it is given to a context.
        fn make_object_store_config(args: &ObjectStoreConfigArgs) -> SharedPtr<ObjectStoreConfig>;

        /// A new snapshot with these credentials and every other field copied from `self`,
        /// which is left unchanged. Use an empty token for long-lived keys.
        fn with_credentials(
            self: &ObjectStoreConfig,
            new_access_key: &CxxString,
            new_secret_key: &CxxString,
            new_session_token: &CxxString,
        ) -> SharedPtr<ObjectStoreConfig>;

        /// Publish `cfg` for the scope named by its `uri_prefix`, replacing the snapshot
        /// published for exactly that prefix (the empty prefix is the default scope). Other
        /// scopes are untouched. Fails (leaving the set unchanged) when a required field is
        /// empty, the endpoint is malformed, the CA bundle is not a readable regular file, the
        /// prefix is malformed, or the configured IO backend does not honor an option. No network
        /// access; executions that already captured a set keep it. Thread-safe; a null pointer
        /// is rejected.
        fn put_object_store(self: &Context, cfg: SharedPtr<ObjectStoreConfig>) -> Result<()>;

        /// Remove the snapshot published for exactly `uri_prefix`; removing an absent prefix
        /// is a no-op. Fails on a malformed prefix without changing the published set.
        fn drop_object_store_prefix(ctx: &Context, uri_prefix: &CxxString) -> Result<()>;

        /// The snapshot that would serve `uri`: the longest matching published prefix. After
        /// the raw-key check, the default scope matches only URIs beginning with `s3://` in
        /// either ASCII case. A lookup with no matching scope returns a null snapshot, as does
        /// a lookup when nothing is published. Whenever at least one snapshot is published, a
        /// key that cannot be matched byte-for-byte (an empty, `.` or `..` segment, or a raw
        /// `%` byte) fails before any scope is selected, default scope included, as an
        /// execution would.
        fn object_store_config_for_uri(
            ctx: &Context,
            uri: &CxxString,
        ) -> Result<SharedPtr<ObjectStoreConfig>>;

        /// Construct an initialized [`Context`] from the YAML config file at `config_path`
        /// (empty = built-in defaults) with `cfg` as its object-store snapshot (null = none).
        /// `cfg` is checked before the engine is brought up; a rejected snapshot leaves no
        /// engine state.
        fn make_context_from_config_with_object_store(
            config_path: &CxxString,
            cfg: SharedPtr<ObjectStoreConfig>,
        ) -> Result<UniquePtr<Context>>;

        /// One plan fragment of a multi-fragment query, running on the [`Context`] it was made
        /// from. The contract of every member is documented on the C++ class.
        type Fragment;

        /// Create a [`Fragment`] on `context`.
        ///
        /// # Safety
        /// `context` must outlive the returned fragment, which keeps a reference to it. The
        /// safe [`crate::Fragment`] wrapper upholds this by sharing ownership of the context.
        unsafe fn make_fragment(context: Pin<&mut Context>) -> Result<UniquePtr<Fragment>>;

        /// Name of the view a plan reads to consume input stream `stream_id`.
        fn stream_view_name(stream_id: u64) -> UniquePtr<CxxString>;

        /// Declare one column of input stream `stream_id`, in plan order. `ty` is a DuckDB
        /// type name. Fails after `build()`.
        fn declare_input_column(
            self: Pin<&mut Fragment>,
            stream_id: u64,
            name: &CxxString,
            ty: &CxxString,
        ) -> Result<()>;

        /// Declare a sender that must close input stream `stream_id` before it ends.
        fn declare_input_sender(
            self: Pin<&mut Fragment>,
            stream_id: u64,
            sender_id: u32,
        ) -> Result<()>;

        /// Declare the row count of input stream `stream_id`, summed over its senders.
        fn declare_input_cardinality(
            self: Pin<&mut Fragment>,
            stream_id: u64,
            rows: u64,
        ) -> Result<()>;

        /// Declare an output stream. A fragment without one is a result fragment.
        fn declare_output(self: Pin<&mut Fragment>, stream_id: u64) -> Result<()>;

        /// Every declared output receives the full fragment output.
        fn declare_output_broadcast(self: Pin<&mut Fragment>) -> Result<()>;

        /// Declare one hash-partition key column of a multi-output fragment.
        fn declare_output_hash_key(self: Pin<&mut Fragment>, column_index: u32) -> Result<()>;

        /// Lower and plan the serialized Substrait plan against the declared streams. A failed
        /// build leaves the fragment unbuilt.
        fn build(self: Pin<&mut Fragment>, substrait_plan: &CxxString) -> Result<()>;

        /// Move every batch parked on `source`'s output stream `source_stream_id` into this
        /// fragment's input stream `input_stream_id`, then close `sender_id` on it. Returns
        /// the number of batches moved.
        fn relay_from(
            self: Pin<&mut Fragment>,
            source: Pin<&mut Fragment>,
            source_stream_id: u64,
            input_stream_id: u64,
            sender_id: u32,
        ) -> Result<usize>;

        fn close_input(self: Pin<&mut Fragment>, stream_id: u64, sender_id: u32) -> Result<()>;

        /// Execute the fragment and block until its pipelines finish.
        fn run(self: Pin<&mut Fragment>) -> Result<()>;

        /// Write a result fragment's rows into the Arrow C Data Interface stream at
        /// `out_stream_addr`.
        ///
        /// # Safety
        /// `out_stream_addr` must be the address of a valid, writable `ArrowArrayStream` that
        /// outlives this call.
        unsafe fn result_to_arrow(self: Pin<&mut Fragment>, out_stream_addr: usize) -> Result<()>;

        fn output_batch_count(self: &Fragment, stream_id: u64) -> Result<usize>;

        fn output_row_count(self: &Fragment, stream_id: u64) -> Result<u64>;

        /// DuckDB type names of the output columns of an intermediate fragment.
        fn output_types(self: &Fragment) -> Result<UniquePtr<CxxVector<CxxString>>>;

        // --- Declared scans. Each call that takes a status fills it when it fails with a lake
        // outcome and leaves it clear otherwise; the contract of every call is documented on
        // the C++ members of the same names.

        /// `sirius_lake_abi_version_v1()` of the linked library.
        fn lake_abi_version() -> u32;

        /// Every reason the linked library was compiled with, once.
        fn lake_compiled_reasons() -> Vec<LakeReasonRow>;

        fn lake_scan_name_raw(
            scan_id: u64,
            status: &mut RawLakeStatus,
        ) -> Result<UniquePtr<CxxString>>;

        /// A checked, immutable set of object stores, shared by pointer.
        type ObjectStoreSetHandle;

        /// Checks every configuration, without network access, and returns the set.
        fn make_object_store_set_handle(
            configs: &[ObjectStoreConfigArgs],
        ) -> Result<UniquePtr<ObjectStoreSetHandle>>;

        /// As `make_object_store_set_handle`; `refused` says whether a failure is a
        /// configuration the factory refused.
        fn make_object_store_set_handle_checked(
            configs: &[ObjectStoreConfigArgs],
            refused: &mut bool,
        ) -> Result<UniquePtr<ObjectStoreSetHandle>>;

        fn object_store_set_handles_equal(
            a: &ObjectStoreSetHandle,
            b: &ObjectStoreSetHandle,
        ) -> bool;

        /// One declaration that is built and never declared. Of the binding, not of the API.
        #[namespace = "sirius::ffi::detail"]
        type LakeScanDraft;

        #[namespace = "sirius::ffi::detail"]
        fn make_lake_scan_draft() -> Result<UniquePtr<LakeScanDraft>>;

        /// What the engine checks of a file on the caller's memory, but for the values of its
        /// byte ranges: before the wrapper copies the lists the engine takes.
        fn lake_check_file(
            files: usize,
            location: &str,
            size: u64,
            has_version: bool,
            version_kind: u8,
            version: &str,
            ranged: bool,
            ranges: usize,
            delete_key: &str,
            visibility: u8,
            delete_refs: usize,
            status: &mut RawLakeStatus,
        ) -> Result<()>;

        /// What the engine checks of one byte range, with the range given before it.
        fn lake_check_file_range(
            size: u64,
            start: u64,
            length: u64,
            has_previous: bool,
            previous_start: u64,
            previous_end: u64,
            status: &mut RawLakeStatus,
        ) -> Result<()>;

        fn draft_begin(
            draft: Pin<&mut LakeScanDraft>,
            profile: u8,
            profile_version: u32,
            selector: &str,
            label: &str,
            status: &mut RawLakeStatus,
        ) -> Result<()>;

        fn draft_add_column(
            draft: Pin<&mut LakeScanDraft>,
            name: &str,
            ty: u8,
            nullable: bool,
            has_field_id: bool,
            field_id: i32,
            missing: u8,
            status: &mut RawLakeStatus,
        ) -> Result<()>;

        fn draft_add_delete_file(
            draft: Pin<&mut LakeScanDraft>,
            kind: u8,
            location: &str,
            size: u64,
            has_version: bool,
            version_kind: u8,
            version: &str,
            status: &mut RawLakeStatus,
        ) -> Result<u32>;

        fn draft_add_file(
            draft: Pin<&mut LakeScanDraft>,
            location: &str,
            size: u64,
            has_version: bool,
            version_kind: u8,
            version: &str,
            ranged: bool,
            range_starts: &[u64],
            range_lengths: &[u64],
            has_row_count: bool,
            row_count: u64,
            delete_key: &str,
            visibility: u8,
            delete_refs: &[u32],
            status: &mut RawLakeStatus,
        ) -> Result<()>;

        fn draft_end(draft: Pin<&mut LakeScanDraft>, status: &mut RawLakeStatus) -> Result<()>;

        fn file_count(self: &LakeScanDraft) -> Result<usize>;
        fn file_ranged(self: &LakeScanDraft, file: usize) -> Result<bool>;
        fn file_range_count(self: &LakeScanDraft, file: usize) -> Result<usize>;
        fn file_range_start(self: &LakeScanDraft, file: usize, range: usize) -> Result<u64>;
        fn file_range_length(self: &LakeScanDraft, file: usize, range: usize) -> Result<u64>;
        fn draft_file_delete_refs(draft: &LakeScanDraft, file: usize) -> Result<Vec<u32>>;
        fn identity_bytes(self: &LakeScanDraft) -> Result<u64>;

        fn fragment_scan_begin(
            fragment: Pin<&mut Fragment>,
            scan_id: u64,
            profile: u8,
            profile_version: u32,
            selector: &str,
            label: &str,
            status: &mut RawLakeStatus,
        ) -> Result<()>;

        fn fragment_scan_add_column(
            fragment: Pin<&mut Fragment>,
            scan_id: u64,
            name: &str,
            ty: u8,
            nullable: bool,
            has_field_id: bool,
            field_id: i32,
            missing: u8,
            status: &mut RawLakeStatus,
        ) -> Result<()>;

        fn fragment_scan_add_delete_file(
            fragment: Pin<&mut Fragment>,
            scan_id: u64,
            kind: u8,
            location: &str,
            size: u64,
            has_version: bool,
            version_kind: u8,
            version: &str,
            status: &mut RawLakeStatus,
        ) -> Result<u32>;

        fn fragment_scan_add_file(
            fragment: Pin<&mut Fragment>,
            scan_id: u64,
            location: &str,
            size: u64,
            has_version: bool,
            version_kind: u8,
            version: &str,
            ranged: bool,
            range_starts: &[u64],
            range_lengths: &[u64],
            has_row_count: bool,
            row_count: u64,
            delete_key: &str,
            visibility: u8,
            delete_refs: &[u32],
            status: &mut RawLakeStatus,
        ) -> Result<()>;

        fn fragment_scan_end(
            fragment: Pin<&mut Fragment>,
            scan_id: u64,
            status: &mut RawLakeStatus,
        ) -> Result<()>;

        fn fragment_bind_object_stores(
            fragment: Pin<&mut Fragment>,
            set: &ObjectStoreSetHandle,
            status: &mut RawLakeStatus,
        ) -> Result<()>;

        fn fragment_build_typed(
            fragment: Pin<&mut Fragment>,
            substrait_plan: &CxxString,
            status: &mut RawLakeStatus,
        ) -> Result<()>;

        fn fragment_prepare(fragment: Pin<&mut Fragment>, status: &mut RawLakeStatus)
        -> Result<()>;

        fn fragment_run_typed(
            fragment: Pin<&mut Fragment>,
            status: &mut RawLakeStatus,
        ) -> Result<()>;

        fn fragment_relay_from_typed(
            fragment: Pin<&mut Fragment>,
            source: Pin<&mut Fragment>,
            source_stream_id: u64,
            input_stream_id: u64,
            sender_id: u32,
            status: &mut RawLakeStatus,
        ) -> Result<usize>;

        /// # Safety
        /// As [`Fragment::result_to_arrow`]: `out_stream_addr` is the address of a valid,
        /// writable `ArrowArrayStream` that outlives the call.
        unsafe fn fragment_result_to_arrow_typed(
            fragment: Pin<&mut Fragment>,
            out_stream_addr: usize,
            status: &mut RawLakeStatus,
        ) -> Result<()>;
    }
}

// Callers can format these arguments before validation, including an endpoint with user-info
// or a signed query.
impl std::fmt::Debug for ffi::ObjectStoreConfigArgs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ObjectStoreConfigArgs")
            .field("endpoint", &"<redacted>")
            .field("region", &"<redacted>")
            .field("access_key", &"<redacted>")
            .field("secret_key", &"<redacted>")
            .field("session_token", &"<redacted>")
            .field("transport", &self.transport)
            .field("signing_mode", &self.signing_mode)
            .field("ca_bundle_path", &"<redacted>")
            .field("uri_prefix", &"<redacted>")
            .finish()
    }
}

pub use ffi::{
    Context, ObjectStoreConfig, ObjectStoreConfigArgs, SigningMode, Transport,
    drop_object_store_prefix, make_context, make_context_from_config,
    make_context_from_config_with_object_store, make_object_store_config,
    object_store_config_for_uri, stream_view_name,
};
// A raw fragment keeps a reference to its context, so its constructor is not public: the safe
// `crate::Fragment` is the only way to make one.
pub(crate) use ffi::{Fragment, make_fragment};
// The raw declared-scan calls: `crate::lake` is their safe surface.
pub(crate) use ffi::{
    LakeScanDraft, ObjectStoreSetHandle, RawLakeStatus, draft_add_column, draft_add_delete_file,
    draft_add_file, draft_begin, draft_end, draft_file_delete_refs, fragment_bind_object_stores,
    fragment_build_typed, fragment_prepare, fragment_relay_from_typed,
    fragment_result_to_arrow_typed, fragment_run_typed, fragment_scan_add_column,
    fragment_scan_add_delete_file, fragment_scan_add_file, fragment_scan_begin, fragment_scan_end,
    lake_abi_version, lake_check_file, lake_check_file_range, lake_compiled_reasons,
    lake_scan_name_raw, make_lake_scan_draft, make_object_store_set_handle,
    make_object_store_set_handle_checked, object_store_set_handles_equal,
};
