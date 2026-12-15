#![warn(missing_docs)]
#![doc(test(attr(forbid(unsafe_code))))]
//! Configure Sirius, construct immutable query plans, and execute them on GPUs.
//!
//! Use [`ContextConfigBuilder`] to load a YAML configuration or select the built-in
//! defaults. Use [`Schema`], [`PlanNode`], and [`Expression`] to describe a query,
//! then call [`Plan::from_root`] to finish it. Plan construction requires no GPU or
//! engine context. For a Parquet scan, supply the schema you expect to read.
//!
//! This crate manages native handle lifetimes for you. It uses the owning handles in
//! `sirius_sys::handles` to call the public C ABI. The [C reference](https://sirius-db.github.io/sirius/c/)
//! describes the underlying handles, and the [C++ reference](https://sirius-db.github.io/sirius/cpp/)
//! documents the corresponding C++ API. Rust applications can use these bindings
//! without compiling C++. Use [`Context`] to prepare plans, [`PreparedPlan::start`]
//! to dispatch them, and [`BatchReader`] to read Arrow results. The older C++
//! execution and object-store bindings remain available in `sirius-ffi`.
//!
//! # Execution
//!
//! Only one engine may be active per process, including engines owned by other
//! integrations. Prepared plans, executions, and readers retain it independently.
//! Dropping an execution requests cancellation and waits for retirement. See
//! [`Context`] for process-wide initialization and shutdown restrictions.
//!
//! ```no_run
#![doc = include_str!("../examples/execute.rs")]
//! ```
//!
//! # Example
//!
//! Construct a scan of `data.parquet` and keep rows where `id > 10`. The example
//! prints the plan description without opening the file or executing the query.
//!
//! ```rust
#![doc = include_str!("../examples/plan.rs")]
//! ```

mod config;
pub use config::{ConfigError, ContextConfig, ContextConfigBuilder};
mod plan;
pub use plan::Plan;
pub use sirius_plan_builder::{
    Comparison, DataType, Expression, Field, PlanError, PlanNode, PlanNodeKind, Schema,
};

mod execution;
pub use execution::{
    ArrowSchemaRef, BatchReader, Bindings, Context, Execution, ExecutionError, ExecutionReport,
    OutputDelivery, PrepareOptions, PreparedPlan, RecordBatch, SourceCheck, StartedExecution,
};
