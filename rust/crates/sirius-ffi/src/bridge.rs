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

    /// Terminal execution status, independent of optional diagnostic text.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    enum ExecutionStatus {
        #[cxx_name = "kSuccess"]
        Success,
        #[cxx_name = "kCancelled"]
        Cancelled,
        #[cxx_name = "kAllocationFailure"]
        AllocationFailure,
        #[cxx_name = "kSourceError"]
        SourceError,
        #[cxx_name = "kFailed"]
        Failed,
    }

    /// Original stop or commit site for the error returned by one wait.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    enum WaitOrigin {
        #[cxx_name = "kOther"]
        Other,
        #[cxx_name = "kActivationDeadline"]
        ActivationDeadline,
        #[cxx_name = "kExecutionDeadline"]
        ExecutionDeadline,
        #[cxx_name = "kActivationCancelled"]
        ActivationCancelled,
        #[cxx_name = "kExecutionCancelled"]
        ExecutionCancelled,
        #[cxx_name = "kCommit"]
        Commit,
    }

    /// Whether preparation built a plan or should be retried after maintenance or admission.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    enum BuildState {
        #[cxx_name = "kBuilt"]
        Built,
        #[cxx_name = "kPendingMaintenance"]
        PendingMaintenance,
    }

    /// Current gate state. Only Activated releases the worker. Use wait for the final result.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[repr(u8)]
    enum ActivateState {
        #[cxx_name = "kPendingAdmission"]
        PendingAdmission,
        #[cxx_name = "kPendingRoute"]
        PendingRoute,
        #[cxx_name = "kActivated"]
        Activated,
        #[cxx_name = "kAlreadyActivated"]
        AlreadyActivated,
        #[cxx_name = "kStopped"]
        Stopped,
        #[cxx_name = "kCompleted"]
        Completed,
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
        type ExecutionStatus;
        type WaitOrigin;
        type ActivateState;
        type BuildState;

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

        type FragmentFactory;
        type SharedAttempt;
        type ExecutionControl;

        /// # Safety
        /// The context must outlive the factory and all derived attempts and fragments.
        unsafe fn fragment_factory(self: &Context) -> Result<UniquePtr<FragmentFactory>>;
        unsafe fn make_shared_attempt(
            factory: &FragmentFactory,
            hi: u64,
            lo: u64,
            attempt: u64,
            deadline_ns: i64,
        ) -> Result<UniquePtr<SharedAttempt>>;
        fn steady_now_ns() -> i64;
        fn tighten_shared_deadline(attempt: &SharedAttempt, deadline_ns: i64);
        fn wait_origin(self: &Fragment) -> WaitOrigin;
        fn admit(self: &SharedAttempt) -> Result<()>;
        unsafe fn fragment(self: &SharedAttempt, worker: u32) -> Result<UniquePtr<Fragment>>;
        fn cancel(self: &SharedAttempt);
        fn finish(self: &SharedAttempt) -> Result<()>;
        fn execution_control(self: &Fragment) -> Result<UniquePtr<ExecutionControl>>;
        fn prepare_shared(self: Pin<&mut Fragment>, plan: &CxxString) -> Result<BuildState>;
        fn submit_parked(self: Pin<&mut Fragment>) -> Result<()>;
        fn try_activate(self: &ExecutionControl) -> Result<ActivateState>;
        fn version(self: &ExecutionControl) -> u64;
        fn wait_for_change(self: &ExecutionControl, seen: u64) -> Result<()>;
        fn routes_changed(self: &ExecutionControl);
        fn cancel(self: &ExecutionControl);

        type Cancellation;
        fn cancel(self: &Cancellation);
        fn start(self: Pin<&mut Fragment>) -> Result<UniquePtr<Cancellation>>;
        fn wait(self: Pin<&mut Fragment>) -> Result<ExecutionStatus>;
        fn execution_error(self: &Fragment) -> &CxxString;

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
    ActivateState, BuildState, Context, ExecutionStatus, ObjectStoreConfig, ObjectStoreConfigArgs,
    SigningMode, Transport, WaitOrigin, drop_object_store_prefix, make_context,
    make_context_from_config, make_context_from_config_with_object_store, make_object_store_config,
    object_store_config_for_uri, stream_view_name,
};
// A raw fragment keeps a reference to its context, so its constructor is not public: the safe
// `crate::Fragment` is the only way to make one.
pub(crate) use ffi::{
    Cancellation, ExecutionControl, Fragment, FragmentFactory, SharedAttempt, make_fragment,
    make_shared_attempt, steady_now_ns, tighten_shared_deadline,
};
