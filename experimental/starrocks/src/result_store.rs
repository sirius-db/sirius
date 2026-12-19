//! In-memory buffer of executed-fragment results awaiting FE `fetch_data` collection.
//!
//! StarRocks dispatches a fragment with `exec_plan_fragment`, then polls `fetch_data` with the
//! fragment instance id until end-of-stream. This store bridges those two RPCs: the exec handler
//! buffers a fragment's rows here, and each `fetch_data` poll drains them.

use std::collections::{HashMap, hash_map::Entry};
use std::fmt;
use std::sync::{Arc, Mutex};

use starrocks_thrift::data::TResultBatch;
use starrocks_thrift::internal_service::TPlanFragmentExecParams;
use starrocks_thrift::types::TUniqueId;
use uuid::Uuid;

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

/// Fetch carries only the instance id. Never let another query claim that same index.
#[derive(Debug)]
pub(crate) struct RootKey {
    attempt: Uuid,
    instance: FragmentInstanceId,
}

impl From<&TPlanFragmentExecParams> for RootKey {
    fn from(params: &TPlanFragmentExecParams) -> Self {
        Self {
            attempt: Uuid::from_u64_pair(params.query_id.hi as u64, params.query_id.lo as u64),
            instance: FragmentInstanceId::from(&params.fragment_instance_id),
        }
    }
}

#[derive(Debug)]
struct Owner {
    key: RootKey,
    // A single root cannot vouch for the success of a whole batch RPC.
    single_digest: Option<[u8; 32]>,
}

#[derive(Debug)]
enum FragmentState {
    Reserved(Arc<Owner>),
    Pending(Arc<Owner>, Box<TResultBatch>),
    /// Rows taken by fetch, not necessarily written to the socket yet.
    Drained,
}

impl FragmentState {
    fn reserved_by(&self, owner: &Arc<Owner>) -> bool {
        matches!(self, Self::Reserved(current) if Arc::ptr_eq(current, owner))
    }
}

pub(crate) enum RootClaim<'a> {
    Owner(RootReservation<'a>),
    ReplayOk,
}

/// Exclusive right to publish rows, not an engine submission or admission.
pub(crate) struct RootReservation<'a> {
    store: &'a ResultStore,
    owner: Arc<Owner>,
    published: bool,
}

impl RootReservation<'_> {
    pub(crate) fn publish(mut self, batch: TResultBatch) -> Result<(), &'static str> {
        let batch = Box::new(batch);
        let mut entries = self.store.lock();
        let Some(slot) = entries.get_mut(&self.owner.key.instance) else {
            return Err("root result reservation lost");
        };
        if !slot.reserved_by(&self.owner) {
            return Err("root result reservation changed");
        }
        *slot = FragmentState::Pending(self.owner.clone(), batch);
        self.published = true;
        Ok(())
    }
}

impl Drop for RootReservation<'_> {
    fn drop(&mut self) {
        if self.published {
            return;
        }
        let mut entries = self.store.lock();
        let id = self.owner.key.instance;
        if entries
            .get(&id)
            .is_some_and(|slot| slot.reserved_by(&self.owner))
        {
            entries.remove(&id);
        }
    }
}

/// What a single `fetch_data` poll should return to the FE.
#[derive(Debug)]
pub(crate) struct FetchOutcome {
    /// Result rows to ship as the response attachment, when present.
    pub(crate) batch: Option<TResultBatch>,
    /// Monotonic packet sequence the FE uses to detect lost packets.
    pub(crate) packet_seq: i64,
    /// End-of-stream marker; the FE stops polling once true.
    pub(crate) eos: bool,
}

/// Process-wide store of fragment results keyed by fragment instance id.
///
/// Shared across all BRPC connections via an `Arc` inside the compute-node service, so a
/// `fetch_data` poll on one connection sees results buffered by an `exec_plan_fragment` on another.
#[derive(Debug, Default)]
pub(crate) struct ResultStore {
    /// Buffered results keyed by fragment instance id.
    inner: Mutex<HashMap<FragmentInstanceId, FragmentState>>,
}

impl ResultStore {
    pub(crate) fn has_root(&self, id: FragmentInstanceId) -> bool {
        self.lock().contains_key(&id)
    }

    /// Decide ownership before executing. Only a completed, still-fetchable single
    /// dispatch can safely replay OK; competing calls must not wait on the executor.
    pub(crate) fn reserve_root(
        &self,
        key: RootKey,
        single_digest: Option<[u8; 32]>,
    ) -> Result<RootClaim<'_>, &'static str> {
        match self.lock().entry(key.instance) {
            Entry::Vacant(slot) => {
                let owner = Arc::new(Owner { key, single_digest });
                slot.insert(FragmentState::Reserved(owner.clone()));
                Ok(RootClaim::Owner(RootReservation {
                    store: self,
                    owner,
                    published: false,
                }))
            }
            Entry::Occupied(slot) => match slot.get() {
                FragmentState::Drained => Err("root result already taken"),
                FragmentState::Reserved(owner) | FragmentState::Pending(owner, _)
                    if owner.key.attempt != key.attempt =>
                {
                    Err("root instance belongs to another query")
                }
                FragmentState::Reserved(_) => Err("root dispatch already in progress"),
                FragmentState::Pending(owner, _)
                    if single_digest.is_some() && owner.single_digest == single_digest =>
                {
                    Ok(RootClaim::ReplayOk)
                }
                FragmentState::Pending(..) => Err("conflicting root dispatch"),
            },
        }
    }

    /// Advances the `fetch_data` state machine for one fragment: deliver rows once, then EOS.
    /// Returns `None` for an id with no published rows yet, which the caller reports as an error
    /// (StarRocks treats a missing result buffer as a failure, not an empty result). A drained
    /// fragment stays in the map so a repeat poll still reports EOS rather than reading as unknown.
    ///
    /// TODO(starrocks-execute): this is a single-batch, single-poller model. The real executor
    /// needs (a) chunked/streamed delivery of many batches, (b) safety against duplicate or
    /// concurrent polls (advance state only after the response is written; keep a per-fragment
    /// in-flight guard), and (c) eviction of drained entries on `cancel_plan_fragment`/timeout so
    /// the map does not grow for the process lifetime.
    pub(crate) fn take_next(&self, id: FragmentInstanceId) -> Option<FetchOutcome> {
        let mut guard = self.lock();
        match guard.get_mut(&id) {
            None | Some(FragmentState::Reserved(_)) => None,
            Some(state @ FragmentState::Pending(..)) => {
                let FragmentState::Pending(_, batch) =
                    std::mem::replace(state, FragmentState::Drained)
                else {
                    unreachable!("state matched Pending")
                };
                Some(FetchOutcome {
                    batch: Some(*batch),
                    packet_seq: 0,
                    eos: false,
                })
            }
            Some(FragmentState::Drained) => Some(FetchOutcome {
                batch: None,
                packet_seq: 1,
                eos: true,
            }),
        }
    }

    /// Recover the existing slots rather than forgetting their owners after a panic.
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<FragmentInstanceId, FragmentState>> {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn batch(rows: &[&str]) -> TResultBatch {
        TResultBatch::new(
            rows.iter().map(|row| row.as_bytes().to_vec()).collect(),
            false,
            0,
            None,
        )
    }

    #[test]
    fn delivers_rows_once_then_reports_eos_on_repeat_polls() {
        let store = ResultStore::default();
        let id = FragmentInstanceId::from_halves(1, 2);
        let key = RootKey {
            attempt: Uuid::nil(),
            instance: id,
        };
        let RootClaim::Owner(reservation) = store.reserve_root(key, None).unwrap() else {
            panic!("expected a new reservation");
        };
        assert!(store.take_next(id).is_none());
        reservation.publish(batch(&["a", "b"])).unwrap();

        let first = store.take_next(id).expect("known fragment");
        assert!(!first.eos);
        assert_eq!(first.batch.unwrap().rows.len(), 2);

        // A drained fragment keeps reporting EOS, never reverting to "unknown".
        let second = store.take_next(id).expect("drained fragment still known");
        assert!(second.eos);
        assert!(second.batch.is_none());

        let third = store.take_next(id).expect("drained fragment still known");
        assert!(third.eos);
    }

    #[test]
    fn batch_root_cannot_replay_an_entire_dispatch() {
        let store = ResultStore::default();
        let key = || RootKey {
            attempt: Uuid::nil(),
            instance: FragmentInstanceId::from_halves(1, 2),
        };
        let RootClaim::Owner(reservation) = store.reserve_root(key(), None).unwrap() else {
            panic!("expected a new reservation");
        };
        reservation.publish(batch(&["original"])).unwrap();
        assert!(store.reserve_root(key(), None).is_err());
        assert!(store.reserve_root(key(), Some([1; 32])).is_err());
        let rows = store.take_next(key().instance).unwrap().batch.unwrap().rows;
        assert_eq!(rows, vec![b"original".to_vec()]);
    }

    #[test]
    fn unknown_fragment_is_none() {
        let store = ResultStore::default();
        assert!(
            store
                .take_next(FragmentInstanceId::from_halves(9, 9))
                .is_none()
        );
    }
}
