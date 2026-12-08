//! A single static library for the engine's Rust components.

mod substrait;

// Include telemetry's NVTX initializer in the native archive.
use telemetry_bridge as _;
