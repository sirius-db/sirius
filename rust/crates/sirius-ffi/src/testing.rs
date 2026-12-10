//! Test hooks, behind the feature `testing`: those of this wrapper, and those of the engine
//! library that a test of the wrapper needs.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::{Fragment, LakeOutcome, SiriusContext};

#[cxx::bridge(namespace = "sirius::ffi::testing")]
mod hooks {
    unsafe extern "C++" {
        include!("sirius/ffi.hpp");
        include!("sirius_ffi_testing.hpp");

        #[namespace = "sirius::ffi"]
        type Fragment = crate::bridge::Fragment;
        #[namespace = "sirius::ffi"]
        type Context = crate::bridge::Context;

        fn fail_next_build_commit(context: Pin<&mut Context>);
        fn clear_build_commit_fault(context: Pin<&mut Context>);
        fn fail_next_run_commit(fragment: Pin<&mut Fragment>);
        fn fail_next_export(fragment: Pin<&mut Fragment>);
        fn fail_next_detail_allocation(fragment: Pin<&mut Fragment>);
        fn fail_declaring_allocation_after(fragment: Pin<&mut Fragment>, allocations: usize);
    }
}

pub(crate) static FAIL_ARROW_IMPORT: AtomicBool = AtomicBool::new(false);
pub(crate) static FAIL_ARROW_DRAIN: AtomicBool = AtomicBool::new(false);

/// The next typed export of this process fails where the wrapper imports the Arrow stream.
pub fn fail_next_arrow_import() {
    FAIL_ARROW_IMPORT.store(true, Ordering::SeqCst);
}

/// The next typed export of this process fails where the wrapper drains the Arrow stream.
pub fn fail_next_arrow_drain() {
    FAIL_ARROW_DRAIN.store(true, Ordering::SeqCst);
}

/// Decodes the three numbers of a status with the decoder the typed calls use.
pub fn decode_raw_status(cls: u8, reason: u16, phase: u8) -> LakeOutcome {
    crate::lake::decode(cls, reason, phase, String::new())
}

/// The commit of the next `build` of a fragment of `context` fails.
pub fn fail_next_build_commit(context: &SiriusContext) {
    let mut engine = context.engine.lock();
    hooks::fail_next_build_commit(engine.0.pin_mut());
}

/// Takes back [`fail_next_build_commit`] when no build has reached its commit since.
pub fn clear_build_commit_fault(context: &SiriusContext) {
    let mut engine = context.engine.lock();
    hooks::clear_build_commit_fault(engine.0.pin_mut());
}

/// The next `run_typed` of `fragment` executes, and its commit fails.
pub fn fail_next_run_commit(fragment: &mut Fragment) {
    let _engine = fragment.engine.lock();
    hooks::fail_next_run_commit(fragment.inner.0.pin_mut());
}

/// The next export of `fragment` fails in the engine, after a successful run and commit.
pub fn fail_next_export(fragment: &mut Fragment) {
    let _engine = fragment.engine.lock();
    hooks::fail_next_export(fragment.inner.0.pin_mut());
}

/// The next lake outcome `fragment` fails with has no detail.
pub fn fail_next_detail_allocation(fragment: &mut Fragment) {
    let _engine = fragment.engine.lock();
    hooks::fail_next_detail_allocation(fragment.inner.0.pin_mut());
}

/// A declaring call of `fragment` fails to allocate at the buffer of its own that it would
/// grow after `allocations` others.
pub fn fail_declaring_allocation_after(fragment: &mut Fragment, allocations: usize) {
    let _engine = fragment.engine.lock();
    hooks::fail_declaring_allocation_after(fragment.inner.0.pin_mut(), allocations);
}
