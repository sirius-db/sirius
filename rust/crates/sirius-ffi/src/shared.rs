use cxx::{UniquePtr, let_cxx_string};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{
    ActivateState, BuildState, Engine, Fragment, FragmentPtr, SiriusContext, SiriusError, bridge,
};

/// Complete host query identity and local generation. No membership is inferred.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct AttemptKey {
    pub query_hi: u64,
    pub query_lo: u64,
    pub attempt: u64,
}

// Both epochs can differ. Keep one bounded, conservative offset for all
// updates, including the first deadline of an initially untimed attempt.
struct DeadlineAnchor {
    native_ns: i64,
    host: Instant,
}

impl DeadlineAnchor {
    fn sample(
        mut host_now: impl FnMut() -> Instant,
        mut native_now: impl FnMut() -> i64,
    ) -> Result<Self, SiriusError> {
        // A preemption inside the bracket would otherwise shorten every
        // future deadline. The later endpoint never adds transit time.
        for _ in 0..4 {
            let before = host_now();
            let native_ns = native_now();
            let host = host_now();
            if host
                .checked_duration_since(before)
                .is_some_and(|span| span <= Duration::from_micros(100))
            {
                return Ok(Self { native_ns, host });
            }
        }
        Err(SiriusError::ClockSampling)
    }

    fn translate(&self, end: Instant) -> i64 {
        let delta = end.saturating_duration_since(self.host).as_nanos();
        self.native_ns
            .saturating_add(i64::try_from(delta).unwrap_or(i64::MAX))
    }
}

/// Share with an Arc. Drop of the last owner cancels unfinished work.
pub struct SharedAttempt {
    inner: UniquePtr<bridge::SharedAttempt>,
    anchor: DeadlineAnchor,
    engine: Arc<Engine>,
}

// SAFETY: native methods synchronize admission publication, stops and retirement. The
// Arc outlives the native owner, whose methods use only the factory's shared resources.
unsafe impl Send for SharedAttempt {}
unsafe impl Sync for SharedAttempt {}

impl SharedAttempt {
    /// Request the logical permit once. May block. Never run on a deployment thread.
    pub fn admit(&self) -> Result<(), SiriusError> {
        self.inner.admit().map_err(SiriusError::Engine)
    }

    /// Allocate an independent connection before or after admission.
    pub fn fragment(&self, worker: u32) -> Result<Fragment, SiriusError> {
        // SAFETY: the fragment retains this same engine until after join and destruction.
        let inner = unsafe { self.inner.fragment(worker) }.map_err(SiriusError::Engine)?;
        Ok(Fragment {
            inner: FragmentPtr(inner),
            engine: Arc::clone(&self.engine),
        })
    }

    /// Enforce an earlier absolute host deadline on the existing request and all
    /// its windows. Later, duplicate, expired or closed updates cannot extend it.
    pub fn tighten_deadline(&self, end: Instant) {
        bridge::tighten_shared_deadline(&self.inner, self.anchor.translate(end));
    }

    /// Stop all uses of this admission, including an in-flight request.
    pub fn cancel(&self) {
        self.inner.cancel();
    }

    /// Seal after all preparations and accepted workers have been dropped or joined.
    /// An early error leaves the attempt open. Independent of result consumption.
    pub fn finish(&self) -> Result<(), SiriusError> {
        self.inner.finish().map_err(SiriusError::Engine)
    }
}

/// Thread-safe single-execution signal. May outlive the fragment and engine.
pub struct ExecutionControl(UniquePtr<bridge::ExecutionControl>);
// SAFETY: C++ owns no connection or fragment pointer here. The attempt mutex serializes
// transitions. Route probes retain their own thread-safe state.
unsafe impl Send for ExecutionControl {}
unsafe impl Sync for ExecutionControl {}

impl ExecutionControl {
    /// Request only this member's cancellation. Does not wait for retirement.
    pub fn cancel(&self) {
        self.0.cancel();
    }

    /// Check admission and routes now. At most one caller releases the worker.
    pub fn try_activate(&self) -> Result<ActivateState, SiriusError> {
        self.0.try_activate().map_err(SiriusError::Engine)
    }

    /// Read before checking readiness to avoid losing a concurrent change.
    pub fn version(&self) -> u64 {
        self.0.version()
    }

    /// Block until a change, stop or deadline. Sibling notifications are possible.
    pub fn wait_for_change(&self, seen: u64) -> Result<(), SiriusError> {
        self.0.wait_for_change(seen).map_err(SiriusError::Engine)
    }

    /// Wake a scheduler after a route update. This never authorizes execution.
    pub fn routes_changed(&self) {
        self.0.routes_changed();
    }
}

impl SiriusContext {
    /// Create an attempt without waiting for admission or the primary connection.
    /// An unstable clock sample fails with [`SiriusError::ClockSampling`] before
    /// creating any native attempt. A retry must keep the original deadline.
    pub fn shared_attempt(
        &self,
        key: AttemptKey,
        deadline: Option<Instant>,
    ) -> Result<SharedAttempt, SiriusError> {
        let anchor = DeadlineAnchor::sample(Instant::now, bridge::steady_now_ns)?;
        // SAFETY: both the factory and its context outlive the returned native handle.
        let inner = unsafe {
            bridge::make_shared_attempt(
                &self.engine.factory.0,
                key.query_hi,
                key.query_lo,
                key.attempt,
                deadline.map_or(i64::MAX, |end| anchor.translate(end)),
            )
        }
        .map_err(SiriusError::Engine)?;
        Ok(SharedAttempt {
            inner,
            anchor,
            engine: Arc::clone(&self.engine),
        })
    }
}

impl Fragment {
    /// Read after the one accepted wait, before dropping the fragment. Other
    /// carries no evidence of independence. A stop may be a peer's rethrow.
    pub fn wait_origin(&self) -> super::WaitOrigin {
        self.inner.0.wait_origin()
    }

    /// Publish this control before handing the fragment to the submitting thread.
    pub fn execution_control(&self) -> Result<ExecutionControl, SiriusError> {
        self.inner
            .0
            .execution_control()
            .map(ExecutionControl)
            .map_err(SiriusError::Engine)
    }

    /// Build without waiting for a slot. Read the control version first. On
    /// PendingMaintenance the fragment is unbuilt. Wait on that version and retry.
    pub fn prepare_shared(&mut self, plan: &[u8]) -> Result<BuildState, SiriusError> {
        let_cxx_string!(plan = plan);
        self.inner
            .0
            .pin_mut()
            .prepare_shared(&plan)
            .map_err(SiriusError::Engine)
    }

    /// On success, transfer the connection to a parked worker. Only wait or drop may follow.
    /// A Submission error leaves no wait obligation.
    pub fn submit_parked(&mut self) -> Result<(), SiriusError> {
        self.inner
            .0
            .pin_mut()
            .submit_parked()
            .map_err(SiriusError::Submission)
    }
}

#[cfg(test)]
mod clock_tests {
    use super::*;

    #[test]
    fn discard_delayed_sample_for_initial_and_future_deadlines() {
        let start = Instant::now();
        let at = |us| start + Duration::from_micros(us);
        let mut host = [at(0), at(250_000), at(250_010), at(250_030)].into_iter();
        let mut native = [0, 250_020_000].into_iter();
        let anchor =
            DeadlineAnchor::sample(|| host.next().unwrap(), || native.next().unwrap()).unwrap();
        // A 400 ms initial limit and a later update still use the original
        // absolute budget, conservatively shortened by just 10 microseconds.
        assert_eq!(anchor.translate(at(400_000)), 399_990_000);
        assert_eq!(anchor.translate(at(350_000)), 349_990_000);
        assert_eq!(anchor.translate(at(1)), 250_020_000);
    }

    #[test]
    fn persistent_clock_skew_is_bounded_and_reported() {
        let mut host = Instant::now();
        let mut calls = 0;
        let result = DeadlineAnchor::sample(
            || {
                host += Duration::from_millis(1);
                host
            },
            || {
                calls += 1;
                0
            },
        );
        assert!(matches!(result, Err(SiriusError::ClockSampling)));
        assert_eq!(calls, 4);
    }
}
