//! Low-level bindings to `include/sirius/ffi.hpp`.

// The `# Safety` docs on the unsafe bridge fns live on the declarations below;
// cxx's macro expansion hides them from clippy's `missing_safety_doc`, so allow
// it for the generated module.
#[allow(clippy::missing_safety_doc)]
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
    /// How a fragment's exchange output routes rows to workers (mirrors
    /// `sirius::ffi::ExchangeMode`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    enum ExchangeMode {
        kHash,
        kGather,
        kBroadcast,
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

    unsafe extern "C++" {
        include!("sirius/ffi.hpp");
        include!("sirius-ffi/src/shim.hpp");

        // The enums are defined by the C++ header; these declarations make CXX check the shared
        // declarations above against them instead of emitting a second definition.
        type Transport;
        type SigningMode;
        type ExchangeMode;

        /// RAII handle to an initialized Sirius engine context.
        type Context;

        /// Construct an initialized [`Context`] from built-in defaults, owned by
        /// the returned `UniquePtr`.
        fn make_context() -> Result<UniquePtr<Context>>;

        /// Construct an initialized [`Context`] from the YAML config file at
        /// `config_path`, owned by the returned `UniquePtr`. `config_path` binds
        /// to the C++ `const std::string&` parameter.
        fn make_context_from_config(config_path: &CxxString) -> Result<UniquePtr<Context>>;

        /// Create a host-planned [`Context`] that is worker `worker` of a fixed world
        /// of engines. `peers` is every worker's exchange listener as "host:port",
        /// comma-separated in worker order. With two or more peers this connects
        /// to all of them before it returns.
        fn make_context_with_exchange(
            config_path: &CxxString,
            peers: &CxxString,
            worker: u32,
        ) -> Result<UniquePtr<Context>>;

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

        /// One plan fragment of a multi-fragment query. Either declares output
        /// streams (an intermediate fragment, whose results park as native GPU
        /// batches) or none (a result fragment, which produces Arrow). The
        /// contract of every method is documented on the C++ class.
        type Fragment;

        /// Create a [`Fragment`] on `context`, which must outlive it.
        fn make_fragment(context: Pin<&mut Context>) -> Result<UniquePtr<Fragment>>;

        /// Name of the view a plan reads to consume input stream `stream_id`.
        fn stream_view_name(stream_id: u64) -> UniquePtr<CxxString>;

        /// Declare one column of an input stream, in plan order. `ty` is a
        /// DuckDB type name.
        fn declare_input_column(
            self: Pin<&mut Fragment>,
            stream_id: u64,
            name: &CxxString,
            ty: &CxxString,
        ) -> Result<()>;

        /// The number of the query this fragment is part of, for its exchange
        /// edges: the same for every fragment of the query on every worker.
        fn set_exchange_query(self: Pin<&mut Fragment>, query: u64) -> Result<()>;

        /// The fragment's run is a member of its query's group on this
        /// context, which `expected_members` fragments join and which stops
        /// `timeout_ms` after its first member started (0: never).
        fn set_query_group(
            self: Pin<&mut Fragment>,
            expected_members: u32,
            timeout_ms: u64,
        ) -> Result<()>;

        /// Read input stream `stream_id` from exchange `exchange_id` of the
        /// fragment's query, which `sender_count` workers send on.
        fn declare_exchange_input(
            self: Pin<&mut Fragment>,
            stream_id: u64,
            exchange_id: u32,
            sender_count: u32,
        ) -> Result<()>;

        /// Send the fragment's output through exchange `exchange_id` of its
        /// query, routed by `mode` to `target_workers`.
        fn declare_exchange_output(
            self: Pin<&mut Fragment>,
            exchange_id: u32,
            mode: ExchangeMode,
            key_columns: &CxxVector<u32>,
            target_workers: &CxxVector<u32>,
        ) -> Result<()>;

        /// Plan `substrait_plan` against the declared streams.
        fn build(self: Pin<&mut Fragment>, substrait_plan: &CxxString) -> Result<()>;

        /// Start the fragment's run on a thread of the engine, and return.
        fn start(self: Pin<&mut Fragment>) -> Result<()>;

        /// Block until the started run is over. False: it was cancelled at
        /// a normal end of its query.
        fn wait(self: Pin<&mut Fragment>) -> Result<bool>;

        /// Execute the fragment. Blocks until its pipelines finish.
        fn run(self: Pin<&mut Fragment>) -> Result<()>;

        /// Write a result fragment's rows into the caller-owned
        /// `ArrowArrayStream` at `out_stream_addr`.
        ///
        /// # Safety
        /// `out_stream_addr` must be the address of a valid, writable
        /// `ArrowArrayStream` that outlives this call. The safe wrapper upholds
        /// this.
        unsafe fn result_to_arrow(self: Pin<&mut Fragment>, out_stream_addr: usize) -> Result<()>;

        /// Stop query group `query` on this context with `reason`.
        fn cancel_query(
            self: &Context,
            query: u64,
            reason: &CxxString,
            normal_end: bool,
        ) -> Result<()>;

        /// The host has finished with exchange query `query` on this worker:
        /// waits for its sends to drain, then drops what the exchange keeps
        /// and what still arrives for it.
        fn end_exchange_query(self: Pin<&mut Context>, query: u64) -> Result<()>;

        /// Fail exchange query `query` on every worker with `reason`.
        fn abort_exchange_query(
            self: Pin<&mut Context>,
            query: u64,
            reason: &CxxString,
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
    Context, ExchangeMode, Fragment, ObjectStoreConfig, ObjectStoreConfigArgs, SigningMode,
    Transport, drop_object_store_prefix, make_context, make_context_from_config,
    make_context_from_config_with_object_store, make_context_with_exchange, make_fragment,
    make_object_store_config, object_store_config_for_uri, stream_view_name,
};
