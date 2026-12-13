//! In-memory buffer of executed-fragment results awaiting FE `fetch_data` collection.
//!
//! StarRocks dispatches a fragment with `exec_plan_fragment`, then polls `fetch_data` with the
//! fragment instance id until end-of-stream. This store bridges those two RPCs: the exec handler
//! buffers a fragment's rows here, and each `fetch_data` poll drains them.
//!
//! The store is the one owner of an instance id. It keeps one record per id, of one dispatch:
//! a dispatch takes the id as soon as its request names the instance, before its plan is
//! translated, and what it publishes later is applied only while the record is still its own.
//! So a fetch never gets the rows of one dispatch beside the outcome of another, whether the
//! dispatches had declared scans or not, and however the later one ends.
//!
//! A dispatch with declared scans keeps more than rows. Its record holds the outcome it was
//! refused or failed with, and a fetch of such an instance fails with that outcome. From the
//! moment it is known to have declared scans it keeps the id: another dispatch of the id is
//! refused and a fetch waits for it. Its rows have a share of a bound until the reply that
//! carries them is written.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use starrocks_plan_translator::LakeOutcome;
use starrocks_thrift::data::TResultBatch;
use starrocks_thrift::types::TUniqueId;
use uuid::Uuid;

use crate::lake_submit::{self, Reservation};
use crate::proto::starrocks::PUniqueId;

/// StarRocks `fragment_instance_id`, the key the FE passes to `fetch_data`.
///
/// StarRocks identifies a fragment instance by a 128-bit id split into `hi`/`lo`
/// 64-bit halves (thrift `TUniqueId` on dispatch, proto `PUniqueId` on
/// `fetch_data`). It is held here as a [`Uuid`] so the two wire forms compare
/// equal and logs render the canonical hyphenated form instead of `hi-lo`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct FragmentInstanceId(Uuid);

impl FragmentInstanceId {
    /// Packs the `hi`/`lo` 64-bit halves of a StarRocks unique id into a [`Uuid`].
    pub(crate) fn from_halves(hi: i64, lo: i64) -> Self {
        Self(Uuid::from_u64_pair(hi as u64, lo as u64))
    }
}

impl From<&TUniqueId> for FragmentInstanceId {
    fn from(id: &TUniqueId) -> Self {
        Self::from_halves(id.hi, id.lo)
    }
}

impl From<&PUniqueId> for FragmentInstanceId {
    fn from(id: &PUniqueId) -> Self {
        Self::from_halves(id.hi, id.lo)
    }
}

impl fmt::Display for FragmentInstanceId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

/// How many records of declared dispatches without rows are kept. The oldest goes first.
const HISTORY: usize = 4096;

/// What a kept result of a declared dispatch weighs beside its bytes.
pub(crate) const RESULT_OVERHEAD: usize = 256;

/// The bytes of declared results the store keeps without a share of a worker's bound: the
/// results of an executor that has no bound of its own.
const UNSHARED_ROWS: usize = 1 << 30;

/// Whether a dispatch is known to have declared scans. It is not until its plan is translated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Ordinary,
    Declared,
}

/// What rows that wait for their fetch are charged to: a share of the worker's bound, or the
/// store's own bound. Dropping it gives the charge back.
pub(crate) struct Credit {
    _share: Option<Reservation>,
    _unshared: Option<Unshared>,
}

/// Bytes counted against the store's own bound.
struct Unshared {
    counted: Arc<AtomicUsize>,
    bytes: usize,
}

impl Drop for Unshared {
    fn drop(&mut self) {
        self.counted.fetch_sub(self.bytes, Ordering::AcqRel);
    }
}

/// Where the dispatch of an instance is.
enum Phase {
    /// It is being worked on.
    Pending,
    /// The build of its fragment was committed.
    Accepted,
    /// An ordinary dispatch ended with rows: delivered once, then end-of-stream.
    Buffered(TResultBatch),
    /// A dispatch with declared scans ended with rows, encoded for their reply.
    Rows { bytes: Vec<u8>, credit: Credit },
    /// The rows were handed to a fetch whose reply is being written. The fetch holds their
    /// credit.
    Delivering,
    /// The rows were delivered.
    Drained,
    /// The dispatch was refused, or it failed after it was accepted.
    Failed {
        accepted: bool,
        outcome: LakeOutcome,
    },
}

struct Record {
    /// Which dispatch of the instance the record is of.
    generation: u64,
    kind: Kind,
    phase: Phase,
}

impl Record {
    /// Whether the dispatch is still worked on.
    fn in_flight(&self) -> bool {
        matches!(self.phase, Phase::Pending | Phase::Accepted)
    }
}

#[derive(Default)]
struct State {
    records: HashMap<FragmentInstanceId, Record>,
    /// The records of declared dispatches without rows, oldest first, with their generation.
    history: VecDeque<(FragmentInstanceId, u64)>,
    generations: u64,
}

impl State {
    /// Notes that the record of `id` holds no rows any more, and forgets the oldest such
    /// record over the bound.
    fn retire(&mut self, id: FragmentInstanceId, generation: u64) {
        self.history.push_back((id, generation));
        while self.history.len() > HISTORY {
            let Some((old, generation)) = self.history.pop_front() else {
                break;
            };
            if self
                .records
                .get(&old)
                .is_some_and(|record| record.generation == generation)
            {
                self.records.remove(&old);
            }
        }
    }
}

/// Process-wide store of fragment results keyed by fragment instance id.
///
/// Shared across all BRPC connections via an `Arc` inside the compute-node service, so a
/// `fetch_data` poll on one connection sees results buffered by an `exec_plan_fragment` on another.
#[derive(Default)]
pub(crate) struct ResultStore {
    state: Mutex<State>,
    changed: Condvar,
    unshared: Arc<AtomicUsize>,
}

impl fmt::Debug for ResultStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResultStore")
            .field("records", &self.lock().records.len())
            .finish()
    }
}

/// The id is taken by a dispatch that is worked on.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Busy;

/// How a dispatch ended.
pub(crate) enum Ended {
    /// An ordinary dispatch buffered its rows.
    Buffered(TResultBatch),
    /// A dispatch with declared scans encoded its rows; `share` is their share of the worker's
    /// bound, when the worker has one.
    Rows {
        bytes: Vec<u8>,
        share: Option<Reservation>,
    },
    Refused(LakeOutcome),
    Failed(LakeOutcome),
}

/// What became of the end of a dispatch.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Kept {
    /// The record took it.
    Yes,
    /// The record is no longer of this dispatch: nothing was kept.
    Stale,
    /// The rows came without a share and do not fit the store's own bound: the record holds
    /// this failure instead.
    OverBound(LakeOutcome),
}

/// The right to finish one declared generation. A late stop cannot publish a
/// failure under a newer dispatch of the same instance id.
pub(crate) struct GroupRoot {
    store: Arc<ResultStore>,
    pub(crate) id: FragmentInstanceId,
    pub(crate) generation: u64,
}

impl GroupRoot {
    pub(crate) fn accept(&self) {
        self.store.accept(self.id, self.generation);
    }

    pub(crate) fn end(self, ended: Ended) -> Kept {
        self.store.end(self.id, self.generation, ended)
    }
}

/// What a fetch finds.
pub(crate) enum Fetched {
    /// Nothing is buffered for the instance.
    Unknown,
    /// The dispatch with this generation is worked on, or its rows are being written.
    Waiting(u64),
    /// The rows of an ordinary dispatch.
    Buffered(TResultBatch),
    /// The rows of a dispatch with declared scans, and the ticket of their delivery.
    Rows(Vec<u8>, DeliveryTicket),
    Drained,
    /// The instance was refused, or failed after it was accepted.
    Failed {
        accepted: bool,
        outcome: LakeOutcome,
    },
    /// The dispatch the fetch waited for is not the instance's dispatch any more.
    Stale,
}

impl ResultStore {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Starts a dispatch of `id` and returns its generation. What an earlier dispatch left
    /// under the id goes, undelivered rows included. A dispatch that is worked on and known to
    /// have declared scans keeps the id against every other dispatch; any other dispatch that
    /// is worked on yields it to a newer one, and what it publishes later is stale.
    pub(crate) fn begin(&self, id: FragmentInstanceId) -> Result<u64, Busy> {
        let mut state = self.lock();
        if let Some(held) = state.records.get(&id)
            && held.in_flight()
            && held.kind == Kind::Declared
        {
            return Err(Busy);
        }
        state.generations += 1;
        let generation = state.generations;
        state.records.insert(
            id,
            Record {
                generation,
                kind: Kind::Ordinary,
                phase: Phase::Pending,
            },
        );
        drop(state);
        // A fetch that waited for the dispatch the id was taken from sees that it is gone.
        self.changed.notify_all();
        Ok(generation)
    }

    /// The dispatch `generation` of `id` has declared scans: from here on it keeps the id and
    /// a fetch waits for it. `false` when a newer dispatch took the id meanwhile.
    pub(crate) fn declare(&self, id: FragmentInstanceId, generation: u64) -> bool {
        match self.lock().records.get_mut(&id) {
            Some(record) if record.generation == generation && record.in_flight() => {
                record.kind = Kind::Declared;
                true
            }
            _ => false,
        }
    }

    pub(crate) fn declare_root(
        self: &Arc<Self>,
        id: FragmentInstanceId,
        generation: u64,
    ) -> Option<GroupRoot> {
        self.declare(id, generation).then(|| GroupRoot {
            store: Arc::clone(self),
            id,
            generation,
        })
    }

    /// The dispatch `generation` of `id` was accepted.
    pub(crate) fn accept(&self, id: FragmentInstanceId, generation: u64) {
        if let Some(record) = self.lock().records.get_mut(&id)
            && record.generation == generation
            && matches!(record.phase, Phase::Pending)
        {
            record.phase = Phase::Accepted;
        }
    }

    /// The dispatch `generation` of `id` ended.
    pub(crate) fn end(&self, id: FragmentInstanceId, generation: u64, ended: Ended) -> Kept {
        let mut state = self.lock();
        let Some(record) = state.records.get_mut(&id) else {
            return Kept::Stale;
        };
        if record.generation != generation || !record.in_flight() {
            return Kept::Stale;
        }
        let mut kept = Kept::Yes;
        let failed = |accepted, outcome| Phase::Failed { accepted, outcome };
        let mut history = true;
        record.phase = match ended {
            Ended::Buffered(batch) => {
                history = false;
                Phase::Buffered(batch)
            }
            Ended::Rows { bytes, share } => match self.credit(bytes.len(), share) {
                Some(credit) => {
                    history = false;
                    Phase::Rows { bytes, credit }
                }
                None => {
                    let outcome = lake_submit::process_limit(LakeOutcome::PHASE_EXECUTION);
                    kept = Kept::OverBound(outcome);
                    failed(true, outcome)
                }
            },
            Ended::Refused(outcome) => failed(false, outcome),
            Ended::Failed(outcome) => failed(true, outcome),
        };
        if history {
            state.retire(id, generation);
        }
        drop(state);
        self.changed.notify_all();
        kept
    }

    /// The credit of rows of `len` bytes: the share they came with, or room in the store's own
    /// bound. `None` when they came without a share and the store has no room.
    fn credit(&self, len: usize, share: Option<Reservation>) -> Option<Credit> {
        if share.is_some() {
            return Some(Credit {
                _share: share,
                _unshared: None,
            });
        }
        let bytes = RESULT_OVERHEAD.checked_add(len)?;
        self.unshared
            .try_update(Ordering::AcqRel, Ordering::Acquire, |counted| {
                counted
                    .checked_add(bytes)
                    .filter(|total| *total <= UNSHARED_ROWS)
            })
            .ok()?;
        Some(Credit {
            _share: None,
            _unshared: Some(Unshared {
                counted: Arc::clone(&self.unshared),
                bytes,
            }),
        })
    }

    /// The dispatch `generation` of `id` was given up before it ended: its caller unwound, or
    /// returned an error of its own. A dispatch with declared scans fails — as an accepted
    /// one when it had been accepted — and the outcome its record now holds is returned, with
    /// whether it had been accepted. Any other dispatch leaves nothing.
    pub(crate) fn abandon(
        &self,
        id: FragmentInstanceId,
        generation: u64,
    ) -> Option<(bool, LakeOutcome)> {
        let mut state = self.lock();
        let record = state.records.get_mut(&id)?;
        if record.generation != generation || !record.in_flight() {
            return None;
        }
        let latched = if record.kind == Kind::Ordinary {
            state.records.remove(&id);
            None
        } else {
            let accepted = matches!(record.phase, Phase::Accepted);
            let outcome = lake_submit::unclassified(if accepted {
                LakeOutcome::PHASE_EXECUTION
            } else {
                LakeOutcome::PHASE_CONSTRUCTION
            });
            record.phase = Phase::Failed { accepted, outcome };
            state.retire(id, generation);
            Some((accepted, outcome))
        };
        drop(state);
        self.changed.notify_all();
        latched
    }

    /// What a fetch of `id` finds now. It never waits. It advances the `fetch_data` state
    /// machine of the instance: rows are handed out once, then end-of-stream. A drained record
    /// stays in the map so a repeat poll still reports EOS rather than reading as unknown.
    ///
    /// TODO(starrocks-execute): for a plan without declared scans this is a single-batch,
    /// single-poller model. The real executor needs (a) chunked/streamed delivery of many
    /// batches, (b) safety against duplicate or concurrent polls (advance state only after the
    /// response is written; keep a per-fragment in-flight guard), and (c) eviction of drained
    /// entries on `cancel_plan_fragment`/timeout so the map does not grow for the process
    /// lifetime.
    pub(crate) fn try_fetch(self: &Arc<Self>, id: FragmentInstanceId) -> Fetched {
        let state = self.lock();
        self.resolve(id, None, state)
    }

    /// What a fetch of `id` finds once the dispatch `generation`, which it found worked on or
    /// in write, has ended and its reply is written. It blocks until then. The answer is of
    /// that dispatch, or [`Fetched::Stale`]: never of another dispatch of the id.
    pub(crate) fn fetch_after(
        self: &Arc<Self>,
        id: FragmentInstanceId,
        generation: u64,
    ) -> Fetched {
        let mut state = self.lock();
        while state.records.get(&id).is_some_and(|record| {
            record.generation == generation
                && (record.in_flight() || matches!(record.phase, Phase::Delivering))
        }) {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        self.resolve(id, Some(generation), state)
    }

    /// What a fetch of `id` finds, waiting for a dispatch that is worked on.
    #[cfg(any(test, feature = "testing"))]
    pub(crate) fn fetch(self: &Arc<Self>, id: FragmentInstanceId) -> Fetched {
        match self.try_fetch(id) {
            Fetched::Waiting(generation) => self.fetch_after(id, generation),
            found => found,
        }
    }

    fn resolve(
        self: &Arc<Self>,
        id: FragmentInstanceId,
        waited_for: Option<u64>,
        mut state: MutexGuard<'_, State>,
    ) -> Fetched {
        let Some(record) = state.records.get_mut(&id) else {
            return match waited_for {
                Some(_) => Fetched::Stale,
                None => Fetched::Unknown,
            };
        };
        if waited_for.is_some_and(|generation| generation != record.generation) {
            return Fetched::Stale;
        }
        let generation = record.generation;
        match &mut record.phase {
            // An ordinary dispatch that is worked on has buffered nothing yet.
            Phase::Pending | Phase::Accepted if record.kind == Kind::Ordinary => Fetched::Unknown,
            Phase::Pending | Phase::Accepted | Phase::Delivering => Fetched::Waiting(generation),
            Phase::Buffered(_) => {
                let Phase::Buffered(batch) = std::mem::replace(&mut record.phase, Phase::Drained)
                else {
                    unreachable!("the phase matched Buffered");
                };
                Fetched::Buffered(batch)
            }
            Phase::Rows { .. } => {
                let Phase::Rows { bytes, credit } =
                    std::mem::replace(&mut record.phase, Phase::Delivering)
                else {
                    unreachable!("the phase matched Rows");
                };
                Fetched::Rows(
                    bytes,
                    DeliveryTicket {
                        store: Arc::clone(self),
                        id,
                        generation,
                        credit: Some(credit),
                    },
                )
            }
            Phase::Drained => Fetched::Drained,
            Phase::Failed { accepted, outcome } => Fetched::Failed {
                accepted: *accepted,
                outcome: *outcome,
            },
        }
    }

    /// The reply that carried the rows of dispatch `generation` of `id` was written, or was
    /// not. A record that is of another dispatch by now is left alone.
    fn delivered(&self, id: FragmentInstanceId, generation: u64, delivered: bool) {
        let mut state = self.lock();
        if let Some(record) = state.records.get_mut(&id)
            && record.generation == generation
            && matches!(record.phase, Phase::Delivering)
        {
            record.phase = if delivered {
                Phase::Drained
            } else {
                Phase::Failed {
                    accepted: true,
                    outcome: lake_submit::result_delivery(),
                }
            };
            state.retire(id, generation);
        }
        drop(state);
        self.changed.notify_all();
    }

    /// How the last dispatch of `id` with declared scans ended, when it has: the typed result
    /// the service keeps.
    #[cfg(feature = "testing")]
    pub(crate) fn disposition(&self, id: FragmentInstanceId) -> Option<lake_submit::Completion> {
        use crate::fragment_executor::FragmentResult;
        use lake_submit::Completion;
        let state = self.lock();
        let record = state.records.get(&id)?;
        if record.kind == Kind::Ordinary {
            return None;
        }
        match &record.phase {
            Phase::Pending | Phase::Accepted | Phase::Buffered(_) => None,
            Phase::Rows { .. } | Phase::Delivering | Phase::Drained => {
                Some(Completion::Done(FragmentResult::new(Vec::new())))
            }
            Phase::Failed {
                accepted: false,
                outcome,
            } => Some(Completion::Refused(*outcome)),
            Phase::Failed {
                accepted: true,
                outcome,
            } => Some(Completion::AcceptedFailure(*outcome)),
        }
    }
}

/// The rows of one dispatch on their way to the frontend, with their credit. It is settled
/// with what the transport reports of the reply that carries them; a ticket that is dropped
/// unsettled was not delivered. The credit ends with the ticket, whatever became of the record.
pub(crate) struct DeliveryTicket {
    store: Arc<ResultStore>,
    id: FragmentInstanceId,
    generation: u64,
    credit: Option<Credit>,
}

impl DeliveryTicket {
    /// The reply was written and flushed, or it was not.
    pub(crate) fn settle(mut self, delivered: bool) {
        self.finish(delivered);
    }

    fn finish(&mut self, delivered: bool) {
        if self.credit.take().is_some() {
            self.store.delivered(self.id, self.generation, delivered);
        }
    }
}

impl Drop for DeliveryTicket {
    fn drop(&mut self) {
        self.finish(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lake_submit::{Ledger, QueueLimits};

    fn id(n: i64) -> FragmentInstanceId {
        FragmentInstanceId::from_halves(7, n)
    }

    fn batch(rows: &[&str]) -> TResultBatch {
        TResultBatch::new(
            rows.iter().map(|row| row.as_bytes().to_vec()).collect(),
            false,
            0,
            None,
        )
    }

    fn ledger(parked_bytes: usize) -> Arc<Ledger> {
        Ledger::new(QueueLimits {
            submissions: 1,
            submission_bytes: 1,
            built_unrun: 1,
            parked_bytes,
        })
    }

    /// A dispatch of `n` that is known to have declared scans.
    fn declared(store: &ResultStore, n: i64) -> u64 {
        let generation = store.begin(id(n)).unwrap();
        assert!(store.declare(id(n), generation));
        generation
    }

    fn rows(store: &Arc<ResultStore>, n: i64, bytes: &[u8]) -> u64 {
        let generation = declared(store, n);
        let ended = Ended::Rows {
            bytes: bytes.to_vec(),
            share: None,
        };
        assert_eq!(store.end(id(n), generation, ended), Kept::Yes);
        generation
    }

    #[test]
    fn delivers_rows_once_then_reports_eos_on_repeat_polls() {
        let store = Arc::new(ResultStore::default());
        let generation = store.begin(id(1)).unwrap();
        assert!(matches!(store.try_fetch(id(1)), Fetched::Unknown));
        store.end(id(1), generation, Ended::Buffered(batch(&["a", "b"])));
        let Fetched::Buffered(first) = store.try_fetch(id(1)) else {
            panic!("known fragment");
        };
        assert_eq!(first.rows.len(), 2);
        // A drained fragment keeps reporting EOS, never reverting to "unknown".
        assert!(matches!(store.try_fetch(id(1)), Fetched::Drained));
        assert!(matches!(store.try_fetch(id(1)), Fetched::Drained));
    }

    #[test]
    fn unknown_fragment_is_none() {
        let store = Arc::new(ResultStore::default());
        assert!(matches!(store.try_fetch(id(9)), Fetched::Unknown));
    }

    #[test]
    fn a_new_dispatch_of_either_kind_takes_the_id_from_a_finished_one() {
        let store = Arc::new(ResultStore::default());
        // Declared rows, then an ordinary dispatch that fails: nothing of the rows is left.
        rows(&store, 1, b"old");
        let generation = store.begin(id(1)).unwrap();
        store.abandon(id(1), generation);
        assert!(matches!(store.try_fetch(id(1)), Fetched::Unknown));
        // Ordinary rows, then a declared dispatch that is refused: its outcome is fetched.
        let generation = store.begin(id(2)).unwrap();
        store.end(id(2), generation, Ended::Buffered(batch(&["old"])));
        let generation = declared(&store, 2);
        let refused = lake_submit::lake_disabled();
        assert_eq!(
            store.end(id(2), generation, Ended::Refused(refused)),
            Kept::Yes
        );
        let Fetched::Failed { accepted, outcome } = store.try_fetch(id(2)) else {
            panic!("the rows of the older dispatch are still fetched");
        };
        assert_eq!((accepted, outcome), (false, refused));
    }

    #[test]
    fn a_dispatch_that_is_worked_on_keeps_the_id() {
        let store = Arc::new(ResultStore::default());
        let held = declared(&store, 3);
        assert_eq!(store.begin(id(3)), Err(Busy));
        store.accept(id(3), held);
        assert_eq!(store.begin(id(3)), Err(Busy));
        // A dispatch that is not known to have declared scans yields the id to a newer one,
        // whichever of them is translated or finishes first: it cannot declare itself any
        // more, and what it publishes is stale.
        let older = store.begin(id(4)).unwrap();
        let newer = store.begin(id(4)).unwrap();
        assert!(!store.declare(id(4), older));
        assert_eq!(store.abandon(id(4), older), None);
        let late = Ended::Buffered(batch(&["late"]));
        assert_eq!(store.end(id(4), older, late), Kept::Stale);
        assert_eq!(
            store.end(id(4), newer, Ended::Buffered(batch(&["new"]))),
            Kept::Yes
        );
        let Fetched::Buffered(got) = store.try_fetch(id(4)) else {
            panic!("no rows");
        };
        assert_eq!(got.rows, [b"new".to_vec()]);
    }

    #[test]
    fn a_fetch_that_waited_answers_from_its_dispatch_or_is_stale() {
        let store = Arc::new(ResultStore::default());
        let first = declared(&store, 5);
        let Fetched::Waiting(waited) = store.try_fetch(id(5)) else {
            panic!("a dispatch that is worked on is not waited for");
        };
        assert_eq!(waited, first);
        let waiting = {
            let store = Arc::clone(&store);
            std::thread::spawn(move || store.fetch_after(id(5), waited))
        };
        store.end(id(5), first, Ended::Failed(lake_submit::result_encoding()));
        assert!(matches!(
            waiting.join().unwrap(),
            Fetched::Failed { accepted: true, .. }
        ));
        // The id is dispatched again before a fetch that waited for the first dispatch looks.
        let second = declared(&store, 5);
        assert!(matches!(store.fetch_after(id(5), first), Fetched::Stale));
        store.end(id(5), second, Ended::Refused(lake_submit::lake_disabled()));
        assert!(matches!(store.fetch_after(id(5), first), Fetched::Stale));
    }

    #[test]
    fn a_second_fetch_waits_for_the_first_reply_and_gets_what_became_of_it() {
        let store = Arc::new(ResultStore::default());
        for (n, delivered) in [(6, true), (7, false)] {
            let generation = rows(&store, n, b"rows");
            let Fetched::Rows(_, ticket) = store.try_fetch(id(n)) else {
                panic!("no rows");
            };
            assert!(matches!(store.try_fetch(id(n)), Fetched::Waiting(g) if g == generation));
            let second = {
                let store = Arc::clone(&store);
                std::thread::spawn(move || store.fetch(id(n)))
            };
            if delivered {
                ticket.settle(true);
                assert!(matches!(second.join().unwrap(), Fetched::Drained));
            } else {
                drop(ticket);
                let Fetched::Failed { accepted, outcome } = second.join().unwrap() else {
                    panic!("the second fetch does not see the failed delivery");
                };
                assert_eq!((accepted, outcome), (true, lake_submit::result_delivery()));
            }
        }
    }

    #[test]
    fn rows_in_write_keep_their_credit_whatever_becomes_of_the_record() {
        let store = Arc::new(ResultStore::default());
        let ledger = ledger(8);
        let generation = declared(&store, 8);
        let ended = Ended::Rows {
            bytes: b"rows".to_vec(),
            share: ledger.reserve_parked(8),
        };
        store.end(id(8), generation, ended);
        let Fetched::Rows(_, ticket) = store.try_fetch(id(8)) else {
            panic!("no rows");
        };
        // A new dispatch takes the id while the reply is written.
        let newer = declared(&store, 8);
        assert_eq!(ledger.usage().parked_bytes, 8);
        ticket.settle(true);
        assert_eq!(ledger.usage().parked_bytes, 0);
        // The late settlement did not touch the newer dispatch.
        assert!(matches!(store.try_fetch(id(8)), Fetched::Waiting(g) if g == newer));
        // A stale end gives its share back.
        let late = Ended::Rows {
            bytes: b"late".to_vec(),
            share: ledger.reserve_parked(8),
        };
        assert_eq!(store.end(id(8), generation, late), Kept::Stale);
        assert_eq!(ledger.usage().parked_bytes, 0);
    }

    #[test]
    fn rows_without_a_share_are_bounded_by_the_store() {
        let store = Arc::new(ResultStore::default());
        rows(&store, 9, b"rows");
        assert_eq!(store.unshared.load(Ordering::Acquire), RESULT_OVERHEAD + 4);
        store.unshared.fetch_add(UNSHARED_ROWS, Ordering::AcqRel);
        let generation = declared(&store, 10);
        let ended = Ended::Rows {
            bytes: b"more".to_vec(),
            share: None,
        };
        let outcome = lake_submit::process_limit(LakeOutcome::PHASE_EXECUTION);
        assert_eq!(
            store.end(id(10), generation, ended),
            Kept::OverBound(outcome)
        );
        assert!(matches!(
            store.try_fetch(id(10)),
            Fetched::Failed { accepted: true, .. }
        ));
        store.unshared.fetch_sub(UNSHARED_ROWS, Ordering::AcqRel);
        let Fetched::Rows(_, ticket) = store.try_fetch(id(9)) else {
            panic!("no rows");
        };
        ticket.settle(true);
        assert_eq!(store.unshared.load(Ordering::Acquire), 0);
    }

    #[test]
    fn an_abandoned_dispatch_ends_and_wakes_its_fetch() {
        let store = Arc::new(ResultStore::default());
        for (n, accept) in [(11, false), (12, true)] {
            let generation = declared(&store, n);
            if accept {
                store.accept(id(n), generation);
            }
            let waiting = {
                let store = Arc::clone(&store);
                std::thread::spawn(move || store.fetch(id(n)))
            };
            let latched = store.abandon(id(n), generation);
            let Fetched::Failed { accepted, outcome } = waiting.join().unwrap() else {
                panic!("the fetch of an abandoned dispatch does not fail");
            };
            assert_eq!(latched, Some((accepted, outcome)));
            assert_eq!(accepted, accept);
            assert_eq!(outcome.phase, if accept { 4 } else { 1 });
            assert!(store.begin(id(n)).is_ok());
        }
    }

    #[test]
    fn history_is_bounded_and_rows_are_not_history() {
        let store = Arc::new(ResultStore::default());
        rows(&store, -1, b"kept");
        for n in 0..(HISTORY as i64 + 10) {
            let generation = declared(&store, n);
            store.end(
                id(n),
                generation,
                Ended::Refused(lake_submit::lake_disabled()),
            );
        }
        assert_eq!(store.lock().records.len(), HISTORY + 1);
        assert!(matches!(store.try_fetch(id(0)), Fetched::Unknown));
        assert!(matches!(store.try_fetch(id(-1)), Fetched::Rows(..)));
    }
}
