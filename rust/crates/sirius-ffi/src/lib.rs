//! Bindings to the existing Sirius C++ FFI for execution and object stores.
//!
//! This API remains supported while the public C API gains execution support.
//! It requires a C++20 compiler and a matching Sirius C++ toolchain.
//! Use `sirius` for the public C ABI configuration API.
//!
//! Two entry points:
//!
//! * [`SiriusContext`] — an initialized engine, constructed from defaults or a
//!   YAML config file, able to execute a whole Substrait plan in one call.
//! * [`Fragment`] — one plan fragment of a multi-fragment query, for driving a
//!   distributed plan a piece at a time.

// Retain this dependency so its native library link directives reach consumers.
use sirius_sys as _;

/// Low-level C++ bridge, including object-store configuration.
pub mod bridge;
pub use bridge::{
    Context, ExchangeMode, ObjectStoreConfig, ObjectStoreConfigArgs, SigningMode, Transport,
    drop_object_store_prefix, make_context, make_context_from_config,
    make_context_from_config_with_object_store, make_object_store_config,
    object_store_config_for_uri,
};

use std::cell::RefCell;
use std::marker::PhantomData;
use std::path::Path;

use arrow_array::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use arrow_array::{RecordBatch, RecordBatchReader};
use arrow_schema::SchemaRef;
use cxx::{Exception, UniquePtr, let_cxx_string};

/// An initialized Sirius engine context.
///
/// Constructing one brings up the engine (GPU resources included); dropping it
/// tears the engine down. The `cxx::UniquePtr` owns the C++ object, so lifetime
/// is pure RAII — there is no uninitialized or manually-freed state.
///
/// Bring-up is fallible: GPU initialization or parsing a config file can fail,
/// surfaced here as a [`cxx::Exception`].
///
/// The engine keeps process-global GPU state, so it currently supports a single
/// live context per process; constructing or holding more than one concurrently
/// is unsupported and is not prevented by a runtime check.
pub struct SiriusContext {
    // RAII handle owning the C++ engine context for its lifetime.
    //
    // Behind a `RefCell` because every call into C++ needs `Pin<&mut Context>`, yet a distributed
    // plan keeps several fragments alive at once, each borrowing the context through `&self`.
    // Every call borrows mutably only for its own duration.
    inner: RefCell<UniquePtr<bridge::Context>>,
}

/// Fully materialized output of one Substrait execution.
pub struct SubstraitResult {
    /// Arrow schema reported by the result stream, also available for empty results.
    pub schema: SchemaRef,
    /// Eagerly collected output batches.
    pub batches: Vec<RecordBatch>,
}

impl SiriusContext {
    /// Bring up a new, initialized Sirius engine context configured from
    /// built-in defaults.
    pub fn new() -> Result<Self, Exception> {
        Ok(Self {
            inner: RefCell::new(bridge::make_context()?),
        })
    }

    /// Bring up a new, initialized Sirius engine context configured from the
    /// YAML config file at `path`.
    pub fn from_config_file(path: &Path) -> Result<Self, Exception> {
        // cxx passes the path to the C++ `const std::string&` parameter; build
        // one from the (lossy) UTF-8 form of the platform path.
        let_cxx_string!(config_path = path.to_string_lossy().as_ref());
        Ok(Self {
            inner: RefCell::new(bridge::make_context_from_config(&config_path)?),
        })
    }

    /// Bring up a host-planned context that is worker `worker` of a fixed world of engines.
    /// `peers` is every worker's exchange listener as `host:port`, in worker order, the same on
    /// every worker. With two or more peers this connects to all of them before it returns, so
    /// start every worker's context together.
    pub fn with_exchange(
        path: Option<&Path>,
        peers: &[String],
        worker: u32,
    ) -> Result<Self, Exception> {
        let_cxx_string!(
            config_path = path
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default()
        );
        let_cxx_string!(peer_list = peers.join(","));
        Ok(Self {
            inner: RefCell::new(bridge::make_context_with_exchange(
                &config_path,
                &peer_list,
                worker,
            )?),
        })
    }

    /// Start a new [`Fragment`] on this context. The fragment borrows the context, so it cannot
    /// outlive the engine it runs on.
    pub fn fragment(&self) -> Result<Fragment<'_>, Exception> {
        Ok(Fragment {
            inner: bridge::make_fragment(self.inner.borrow_mut().pin_mut())?,
            _context: PhantomData,
        })
    }

    /// Execute a serialized Substrait plan on the GPU and return the result rows.
    ///
    /// `plan` is the protobuf-encoded `substrait::Plan`; its reads must be
    /// resolvable by the embedded DuckDB used for lowering (e.g. `local_files`
    /// parquet reads), and every operator must be one the GPU engine supports —
    /// there is no CPU fallback here, so an unsupported plan returns an error.
    ///
    /// The result is collected eagerly into owned [`RecordBatch`]es. DuckDB's
    /// Arrow stream converts each batch using this context's client state, so the
    /// stream is drained while the context is alive; the returned batches own
    /// their buffers and are independent of the context's lifetime.
    pub fn execute_substrait(&self, plan: &[u8]) -> Result<Vec<RecordBatch>, SiriusError> {
        Ok(self.execute_substrait_result(plan)?.batches)
    }

    /// Execute a serialized Substrait plan and retain its Arrow schema for empty results.
    pub fn execute_substrait_result(&self, plan: &[u8]) -> Result<SubstraitResult, SiriusError> {
        // The engine writes a self-owning Arrow C Data Interface stream into
        // `stream`; the FFI takes its address as an integer (a `uintptr_t`).
        let mut stream = FFI_ArrowArrayStream::empty();
        let out_stream_addr = std::ptr::addr_of_mut!(stream) as usize;
        let_cxx_string!(plan = plan);
        // SAFETY: `out_stream_addr` is the address of `stream`, a live, writable
        // `FFI_ArrowArrayStream` owned by this stack frame for the call's duration.
        unsafe {
            self.inner
                .borrow_mut()
                .pin_mut()
                .execute_substrait(&plan, out_stream_addr)
                .map_err(SiriusError::Engine)?;
        }
        // Drain fully while `self` is alive (conversion dereferences the context).
        collect_arrow_stream(stream)
    }

    /// Stops query group `query` on this context (see [`Fragment::set_query_group`]) with
    /// `reason`: each of its fragments ends, and its [`wait`](Fragment::wait) reports `reason`.
    /// With `normal_end` the host has what it needed: a fragment this stops is cancelled, not
    /// failed. Without it the exchange query of that number also fails on every worker. A query
    /// with no fragment here yet is recorded as ended, and its fragments are refused.
    pub fn cancel_query(
        &self,
        query: u64,
        reason: &str,
        normal_end: bool,
    ) -> Result<(), Exception> {
        let_cxx_string!(reason = reason);
        self.inner.borrow().cancel_query(query, &reason, normal_end)
    }

    /// The host has finished with exchange query `query` on this worker, whether it succeeded or
    /// was aborted: waits (up to a minute) for the batches this worker sent for it, then drops what
    /// the exchange keeps for the query and whatever still arrives for it. Call it once every
    /// fragment of the query on this worker has run; no fragment's own end does this.
    pub fn end_exchange_query(&self, query: u64) -> Result<(), Exception> {
        self.inner.borrow_mut().pin_mut().end_exchange_query(query)
    }

    /// Fail exchange query `query` on every worker with `reason`, so a fragment of it fails
    /// instead of waiting for rows. A fragment whose `run` fails does this itself.
    pub fn abort_exchange_query(&self, query: u64, reason: &str) -> Result<(), Exception> {
        let_cxx_string!(reason = reason);
        self.inner
            .borrow_mut()
            .pin_mut()
            .abort_exchange_query(query, &reason)
    }
}

fn collect_arrow_stream(stream: FFI_ArrowArrayStream) -> Result<SubstraitResult, SiriusError> {
    let reader = RecordBatchStreamReader::try_new(stream).map_err(SiriusError::Arrow)?;
    let schema = reader.schema();
    let batches = reader
        .collect::<Result<Vec<_>, _>>()
        .map_err(SiriusError::Arrow)?;
    Ok(SubstraitResult { schema, batches })
}

/// The name of the view a plan must read to consume input stream `stream_id`.
pub fn stream_view_name(stream_id: u64) -> String {
    bridge::stream_view_name(stream_id)
        .to_string_lossy()
        .into_owned()
}

/// One plan fragment of a multi-fragment query.
///
/// A fragment that declares an exchange output sends its rows to other workers. A fragment that
/// declares none is a result fragment and produces Arrow via [`Fragment::result_to_arrow`].
///
/// Calls are ordered: declare, [`build`](Fragment::build), [`run`](Fragment::run), then, for a
/// result fragment, take the result. Any number of fragments may be built before any runs.
/// The full contract of each method is documented on the C++ `sirius::ffi::Fragment`.
pub struct Fragment<'ctx> {
    inner: UniquePtr<bridge::Fragment>,
    _context: PhantomData<&'ctx SiriusContext>,
}

// SAFETY: once `make_fragment` has returned, a C++ `Fragment` uses only its own connection and
// members of `Context::Impl` that are fixed after construction or lock internally, and C++
// documents that `run()` and destruction may happen on another thread than `build()`'s, while
// the context's other fragments are made, built and run. It never touches the `RefCell` around
// the Rust context, which only `SiriusContext`'s own calls borrow. A `Fragment` is still one
// thread's at a time, so it is not `Sync`, and neither is `SiriusContext`.
unsafe impl Send for Fragment<'_> {}

impl Fragment<'_> {
    /// Declare one column of input stream `stream_id`, in plan order. `ty` is a DuckDB type name
    /// (`BIGINT`, `DECIMAL(15,2)`, `DATE`, …).
    pub fn declare_input_column(
        &mut self,
        stream_id: u64,
        name: &str,
        ty: &str,
    ) -> Result<(), Exception> {
        let_cxx_string!(name = name);
        let_cxx_string!(ty = ty);
        self.inner
            .pin_mut()
            .declare_input_column(stream_id, &name, &ty)
    }

    /// The number of the query this fragment is part of, for its exchange edges: the same for
    /// every fragment of the query on every worker, from 1 to 2^44 - 1. The context must come from
    /// [`SiriusContext::with_exchange`].
    pub fn set_exchange_query(&mut self, query: u64) -> Result<(), Exception> {
        self.inner.pin_mut().set_exchange_query(query)
    }

    /// Read input stream `stream_id` (its columns declared with
    /// [`declare_input_column`](Fragment::declare_input_column)) from exchange `exchange_id` of
    /// the fragment's query, which `sender_count` workers send on. `run` waits for all of them.
    pub fn declare_exchange_input(
        &mut self,
        stream_id: u64,
        exchange_id: u32,
        sender_count: u32,
    ) -> Result<(), Exception> {
        self.inner
            .pin_mut()
            .declare_exchange_input(stream_id, exchange_id, sender_count)
    }

    /// Send the fragment's output through exchange `exchange_id` of its query instead of to
    /// output streams. `kHash` sends part `i` of a hash split on `key_columns` to
    /// `target_workers[i]`, `kBroadcast` every row to every worker of `target_workers` (empty means
    /// every worker, for both), and `kGather` every row to the one worker in `target_workers`.
    pub fn declare_exchange_output(
        &mut self,
        exchange_id: u32,
        mode: ExchangeMode,
        key_columns: &[u32],
        target_workers: &[u32],
    ) -> Result<(), Exception> {
        let to_cxx = |values: &[u32]| {
            let mut out = cxx::CxxVector::<u32>::new();
            for value in values {
                out.pin_mut().push(*value);
            }
            out
        };
        let key_columns = to_cxx(key_columns);
        let target_workers = to_cxx(target_workers);
        self.inner.pin_mut().declare_exchange_output(
            exchange_id,
            mode,
            &key_columns,
            &target_workers,
        )
    }

    /// The fragment's run is a member of its query's group on this context: the fragments of
    /// one host query, which share one admission permit, one cancel, one deadline and one first
    /// failure. The group's number is that of [`set_exchange_query`](Fragment::set_exchange_query).
    /// `expected_members` fragments join it, and it stops `timeout_ms` after its first member
    /// started (0: never). Every fragment of the query states the same two values.
    pub fn set_query_group(
        &mut self,
        expected_members: u32,
        timeout_ms: u64,
    ) -> Result<(), Exception> {
        self.inner
            .pin_mut()
            .set_query_group(expected_members, timeout_ms)
    }

    /// Plan `substrait_plan` against the declared streams.
    pub fn build(&mut self, substrait_plan: &[u8]) -> Result<(), Exception> {
        let_cxx_string!(plan = substrait_plan);
        self.inner.pin_mut().build(&plan)
    }

    /// Start the fragment's run on a thread of the engine and return: it waits neither for
    /// admission nor for rows.
    pub fn start(&mut self) -> Result<(), Exception> {
        self.inner.pin_mut().start()
    }

    /// Block until the run that [`start`](Fragment::start) began is over. `Ok(false)`: it was
    /// cancelled because the host ended its query normally. An error is the run's failure, or
    /// the cause that stopped its query group.
    pub fn wait(&mut self) -> Result<bool, Exception> {
        self.inner.pin_mut().wait()
    }

    /// Execute the fragment. Blocks until its pipelines finish.
    pub fn run(&mut self) -> Result<(), Exception> {
        self.inner.pin_mut().run()
    }

    /// Collect a result fragment's rows over the Arrow C Data Interface, after
    /// [`run`](Fragment::run). Consumes the fragment: the rows can be collected only once.
    pub fn result_to_arrow(mut self) -> Result<SubstraitResult, SiriusError> {
        let mut stream = FFI_ArrowArrayStream::empty();
        let out_stream_addr = std::ptr::addr_of_mut!(stream) as usize;
        // SAFETY: `out_stream_addr` is the address of `stream`, a live, writable
        // `FFI_ArrowArrayStream` owned by this stack frame for the call's duration.
        unsafe {
            self.inner
                .pin_mut()
                .result_to_arrow(out_stream_addr)
                .map_err(SiriusError::Engine)?;
        }
        collect_arrow_stream(stream)
    }
}

/// Error returned by [`SiriusContext::execute_substrait`] and [`Fragment::result_to_arrow`].
#[derive(Debug)]
pub enum SiriusError {
    /// The engine failed to translate or execute the plan (a C++ exception).
    Engine(Exception),
    /// The Arrow result stream could not be consumed.
    Arrow(arrow_schema::ArrowError),
}

impl std::fmt::Display for SiriusError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Engine(err) => write!(f, "sirius engine error: {err}"),
            Self::Arrow(err) => write!(f, "arrow result error: {err}"),
        }
    }
}

impl std::error::Error for SiriusError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Engine(err) => Some(err),
            Self::Arrow(err) => Some(err),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use arrow_array::{ArrayRef, Int64Array, RecordBatch, StringArray};
    use arrow_schema::{DataType, Field, Schema};
    use parquet::arrow::ArrowWriter;
    use prost::Message;
    use substrait::proto::{Plan, PlanRel, ReadRel, Rel, RelRoot, plan_rel, rel};

    use super::{SiriusContext, SubstraitResult, stream_view_name};

    /// The engine keeps process-global GPU state, so at most one context may be
    /// live at a time; context-constructing tests hold this for their duration.
    static GPU_CONTEXT_LOCK: Mutex<()> = Mutex::new(());

    /// Proof-of-life: bring up a real Sirius engine context and drop it. This
    /// links the real Sirius library and exercises the full cxx round-trip +
    /// `initialize()`/teardown. Requires a GPU (construction does GPU bring-up).
    #[test]
    fn constructs_and_drops() {
        let _guard = GPU_CONTEXT_LOCK
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let _ctx = SiriusContext::new().expect("bring up default Sirius context");
    }

    /// Encodes a `local_files` parquet read plan with `names` as the root output names and one
    /// item per `(path, start, length)` — `(0, 0)` meaning the whole file. The shape DuckDB's
    /// Substrait reader resolves to `parquet_scan(<path>)`; a non-zero range is what a compute
    /// node emits for one byte-range split of a distributed scan.
    fn local_files_plan_ranged(items: &[(&str, u64, u64)], names: Vec<String>) -> Vec<u8> {
        use substrait::proto::read_rel::local_files::FileOrFiles;
        use substrait::proto::read_rel::local_files::file_or_files::{
            FileFormat, ParquetReadOptions, PathType,
        };
        use substrait::proto::read_rel::{LocalFiles, ReadType};

        let read = Rel {
            rel_type: Some(rel::RelType::Read(Box::new(ReadRel {
                read_type: Some(ReadType::LocalFiles(LocalFiles {
                    items: items
                        .iter()
                        .map(|(path, start, length)| FileOrFiles {
                            path_type: Some(PathType::UriFile(path.to_string())),
                            file_format: Some(FileFormat::Parquet(ParquetReadOptions {})),
                            start: *start,
                            length: *length,
                            ..Default::default()
                        })
                        .collect(),
                    ..Default::default()
                })),
                ..Default::default()
            }))),
        };
        root_plan(read, names)
    }

    /// Encodes a plan that reads input stream `stream_id` as `(id BIGINT, name VARCHAR)`.
    fn stream_read_plan(stream_id: u64) -> Vec<u8> {
        use substrait::proto::read_rel::{NamedTable, ReadType};
        use substrait::proto::r#type::{self, Kind, Nullability};
        use substrait::proto::{NamedStruct, Type};

        let nullability = Nullability::Nullable as i32;
        let types = vec![
            Type {
                kind: Some(Kind::I64(r#type::I64 {
                    type_variation_reference: 0,
                    nullability,
                })),
            },
            Type {
                kind: Some(Kind::String(r#type::String {
                    type_variation_reference: 0,
                    nullability,
                })),
            },
        ];
        let names = vec!["id".to_string(), "name".to_string()];
        let read = Rel {
            rel_type: Some(rel::RelType::Read(Box::new(ReadRel {
                base_schema: Some(NamedStruct {
                    names: names.clone(),
                    r#struct: Some(r#type::Struct {
                        types,
                        type_variation_reference: 0,
                        nullability: Nullability::Required as i32,
                    }),
                }),
                read_type: Some(ReadType::NamedTable(NamedTable {
                    names: vec![stream_view_name(stream_id)],
                    ..Default::default()
                })),
                ..Default::default()
            }))),
        };
        root_plan(read, names)
    }

    fn root_plan(read: Rel, names: Vec<String>) -> Vec<u8> {
        Plan {
            relations: vec![PlanRel {
                rel_type: Some(plan_rel::RelType::Root(RelRoot {
                    input: Some(read),
                    names,
                })),
            }],
            ..Default::default()
        }
        .encode_to_vec()
    }

    /// Encodes a single-file whole-file `local_files` parquet read plan.
    fn local_files_plan(path: &str, names: Vec<String>) -> Vec<u8> {
        local_files_plan_ranged(&[(path, 0, 0)], names)
    }

    /// Writes a `(id BIGINT, name VARCHAR)` parquet with `rows` rows split into row groups of
    /// `rows_per_group`, so byte ranges of one file can own different row groups.
    fn write_multi_row_group_parquet(path: &Path, rows: i64, rows_per_group: usize) {
        use parquet::file::properties::WriterProperties;
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let ids: ArrayRef = Arc::new(Int64Array::from((0..rows).collect::<Vec<_>>()));
        let names: ArrayRef = Arc::new(StringArray::from(
            (0..rows).map(|i| format!("n{i}")).collect::<Vec<_>>(),
        ));
        let batch = RecordBatch::try_new(schema.clone(), vec![ids, names]).unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(rows_per_group))
            .build();
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, Some(props)).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    /// Sorted `(id, name)` rows of a result, independent of batch boundaries.
    fn rows(result: &SubstraitResult) -> Vec<(i64, String)> {
        let mut rows = Vec::new();
        for batch in &result.batches {
            let ids = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .expect("id column");
            let names = batch
                .column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .expect("name column");
            for i in 0..batch.num_rows() {
                rows.push((ids.value(i), names.value(i).to_string()));
            }
        }
        rows.sort();
        rows
    }

    /// Writes rows (1, "a"), (2, "b"), (3, "c") as `(id BIGINT, name VARCHAR)` parquet.
    fn write_users_parquet(path: &Path) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("name", DataType::Utf8, false),
        ]));
        let ids: ArrayRef = Arc::new(Int64Array::from(vec![1, 2, 3]));
        let names: ArrayRef = Arc::new(StringArray::from(vec!["a", "b", "c"]));
        let batch = RecordBatch::try_new(schema.clone(), vec![ids, names]).unwrap();
        let file = std::fs::File::create(path).unwrap();
        let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }

    /// End-to-end: execute a `local_files` parquet plan on the GPU and read the
    /// result rows back over the Arrow C Data Interface. Requires a GPU.
    #[test]
    fn executes_local_files_plan_on_gpu() {
        let _guard = GPU_CONTEXT_LOCK
            .lock()
            .unwrap_or_else(|err| err.into_inner());

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("users.parquet");
        write_users_parquet(&path);

        let plan = local_files_plan(
            path.to_str().unwrap(),
            vec!["id".to_string(), "name".to_string()],
        );

        // Execute twice on one context to verify standalone query state is reset,
        // then drop it before inspecting the returned owned results.
        let results = {
            let ctx = SiriusContext::new().expect("bring up sirius context");
            vec![
                ctx.execute_substrait_result(&plan)
                    .expect("execute first substrait plan"),
                ctx.execute_substrait_result(&plan)
                    .expect("execute second substrait plan"),
            ]
        };

        for result in results {
            assert_eq!(result.schema.fields().len(), 2);
            assert_eq!(result.schema.field(0).name(), "id");
            assert_eq!(result.schema.field(1).name(), "name");
            let total_rows: usize = result.batches.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(total_rows, 3, "expected 3 rows from the parquet fixture");
        }
    }

    /// Byte-range splits of one parquet file must read every row exactly once: each split
    /// yields a disjoint subset, their union is the whole file, and one plan carrying both
    /// splits as separate LocalFiles items equals the whole-file plan. Requires a GPU.
    #[test]
    fn byte_range_splits_read_every_row_exactly_once() {
        let _guard = GPU_CONTEXT_LOCK
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("many.parquet");
        // 30k rows in ~6 row groups: big enough that both halves hold data pages.
        write_multi_row_group_parquet(&path, 30000, 5000);
        let file_size = std::fs::metadata(&path).unwrap().len();
        let half = file_size / 2;
        let p = path.to_str().unwrap();
        let names = || vec!["id".to_string(), "name".to_string()];

        let ctx = SiriusContext::new().expect("bring up sirius context");
        let whole = ctx
            .execute_substrait_result(&local_files_plan(p, names()))
            .expect("whole-file plan");
        let left = ctx
            .execute_substrait_result(&local_files_plan_ranged(&[(p, 0, half)], names()))
            .expect("left split plan");
        let right = ctx
            .execute_substrait_result(&local_files_plan_ranged(
                &[(p, half, file_size - half)],
                names(),
            ))
            .expect("right split plan");

        let whole_rows = rows(&whole);
        let left_rows = rows(&left);
        let right_rows = rows(&right);
        assert_eq!(whole_rows.len(), 30000);
        assert!(!left_rows.is_empty(), "left split must own row groups");
        assert!(!right_rows.is_empty(), "right split must own row groups");
        let mut union = left_rows.clone();
        union.extend(right_rows.iter().cloned());
        union.sort();
        assert_eq!(
            union, whole_rows,
            "splits must partition the file: no duplication, no loss"
        );

        // Both splits in ONE plan (two LocalFiles items for the same path) also equal the
        // whole file — the multi-range-per-instance shape a CN emits when the FE co-locates
        // two splits of one file.
        let both = ctx
            .execute_substrait_result(&local_files_plan_ranged(
                &[(p, 0, half), (p, half, file_size - half)],
                names(),
            ))
            .expect("two-splits-one-plan");
        assert_eq!(rows(&both), whole_rows);

        // An empty split (range inside one row group) is a valid empty result, not an error.
        let empty = ctx
            .execute_substrait_result(&local_files_plan_ranged(&[(p, 10, 5)], names()))
            .expect("empty split plan");
        assert_eq!(rows(&empty).len(), 0);
    }

    /// A world of one: a receiver built here runs on another thread, where it waits for a
    /// sender that is built and run after it. Requires a GPU.
    #[test]
    fn a_receiver_runs_on_another_thread_while_its_sender_is_built_and_run() {
        let _guard = GPU_CONTEXT_LOCK
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("users.parquet");
        write_users_parquet(&path);
        // Two permits: the receiver holds one while it waits for its sender. Small spaces, so
        // the engine fits beside whatever else uses the GPU.
        let config = dir.path().join("sirius.yaml");
        let yaml = "sirius:
  max_concurrent_queries: 2
  topology:
    num_gpus: 1
  space:
    gpu:
      - device_id: 0
        memory_capacity: 2147483648
    host:
      - numa_id: 0
        memory_capacity: 4294967296
";
        std::fs::write(&config, yaml).unwrap();
        let port = (28000..30000)
            .find(|port| std::net::TcpListener::bind(("127.0.0.1", *port)).is_ok())
            .expect("a free port");
        let ctx = SiriusContext::with_exchange(Some(&config), &[format!("127.0.0.1:{port}")], 0)
            .expect("bring up a world of one");

        let mut receiver = ctx.fragment().unwrap();
        receiver.set_exchange_query(1).unwrap();
        receiver.declare_input_column(0, "id", "BIGINT").unwrap();
        receiver.declare_input_column(0, "name", "VARCHAR").unwrap();
        receiver.declare_exchange_input(0, 1, 1).unwrap();
        receiver.build(&stream_read_plan(0)).unwrap();

        let send = || -> Result<(), cxx::Exception> {
            let mut sender = ctx.fragment()?;
            sender.set_exchange_query(1)?;
            sender.declare_exchange_output(1, super::ExchangeMode::kGather, &[], &[0])?;
            sender.build(&local_files_plan(
                path.to_str().unwrap(),
                vec!["id".to_string(), "name".to_string()],
            ))?;
            sender.run()
        };
        let received = std::thread::scope(|scope| {
            let received = scope.spawn(move || {
                receiver.run().map_err(|err| err.to_string())?;
                receiver.result_to_arrow().map_err(|err| err.to_string())
            });
            if let Err(err) = send() {
                // So the receiver stops waiting and the test fails instead of hanging.
                ctx.abort_exchange_query(1, "the sender failed").unwrap();
                panic!("the sender failed: {err}");
            }
            received.join().unwrap()
        })
        .expect("run the receiver");
        assert_eq!(
            rows(&received),
            [(1, "a"), (2, "b"), (3, "c")].map(|(id, name)| (id, name.to_string()))
        );
        ctx.end_exchange_query(1).unwrap();
    }

    /// A missing config file is rejected before any GPU work (`load_from_file`
    /// throws first), so this exercises the fallible config path and the cxx
    /// exception round-trip without needing a GPU.
    #[test]
    fn missing_config_file_is_an_error() {
        let result = SiriusContext::from_config_file(Path::new(
            "/nonexistent/sirius-config-does-not-exist.yaml",
        ));
        assert!(result.is_err(), "missing config file should fail bring-up");
    }
}
