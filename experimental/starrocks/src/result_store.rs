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
    Delivering(Arc<Owner>),
    /// The local write finished. The protocol has no FE acknowledgement.
    Drained,
    DeliveryFailed,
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

pub(crate) enum FetchOutcome {
    Rows(Box<TResultBatch>, DeliveryTicket),
    Eos,
}

/// Moves with the one response carrying packet 0. Dropping an unfinished
/// response cannot replay the rows: fetch requests have no expected sequence.
pub(crate) struct DeliveryTicket {
    store: Arc<ResultStore>,
    owner: Arc<Owner>,
    written: bool,
}

impl DeliveryTicket {
    pub(crate) fn written(mut self) {
        self.written = true;
    }
}

impl Drop for DeliveryTicket {
    fn drop(&mut self) {
        let mut entries = self.store.lock();
        if let Some(slot) = entries.get_mut(&self.owner.key.instance)
            && matches!(slot, FragmentState::Delivering(owner) if Arc::ptr_eq(owner, &self.owner))
        {
            *slot = if self.written {
                FragmentState::Drained
            } else {
                FragmentState::DeliveryFailed
            };
        }
    }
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
                FragmentState::Delivering(_) => Err("root result delivery in progress"),
                FragmentState::DeliveryFailed => Err("root result delivery failed"),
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

    /// Hand off the single batch without waiting for another connection's write.
    /// TODO(starrocks-execute): stream multiple batches and evict terminal slots on cancel/timeout.
    pub(crate) fn begin_fetch(
        self: &Arc<Self>,
        id: FragmentInstanceId,
    ) -> Result<FetchOutcome, &'static str> {
        let mut entries = self.lock();
        let state = entries.get_mut(&id).ok_or("no buffered result")?;
        match state {
            FragmentState::Reserved(_) => Err("no buffered result"),
            FragmentState::Delivering(_) => Err("result delivery in progress"),
            FragmentState::DeliveryFailed => Err("result delivery failed"),
            FragmentState::Drained => Ok(FetchOutcome::Eos),
            FragmentState::Pending(owner, _) => {
                let delivering = FragmentState::Delivering(owner.clone());
                let FragmentState::Pending(owner, batch) = std::mem::replace(state, delivering)
                else {
                    unreachable!("state matched Pending")
                };
                Ok(FetchOutcome::Rows(
                    batch,
                    DeliveryTicket {
                        store: self.clone(),
                        owner,
                        written: false,
                    },
                ))
            }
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
        let store = Arc::new(ResultStore::default());
        let id = FragmentInstanceId::from_halves(1, 2);
        let key = RootKey {
            attempt: Uuid::nil(),
            instance: id,
        };
        let RootClaim::Owner(reservation) = store.reserve_root(key, None).unwrap() else {
            panic!("expected a new reservation");
        };
        assert!(store.begin_fetch(id).is_err());
        reservation.publish(batch(&["a", "b"])).unwrap();

        let FetchOutcome::Rows(batch, ticket) = store.begin_fetch(id).unwrap() else {
            panic!("expected rows");
        };
        assert_eq!(batch.rows.len(), 2);
        assert!(store.begin_fetch(id).is_err());
        ticket.written();

        // A drained fragment keeps reporting EOS, never reverting to "unknown".
        for _ in 0..2 {
            assert!(matches!(store.begin_fetch(id), Ok(FetchOutcome::Eos)));
        }
    }

    #[test]
    fn batch_root_cannot_replay_an_entire_dispatch() {
        let store = Arc::new(ResultStore::default());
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
        let FetchOutcome::Rows(batch, ticket) = store.begin_fetch(key().instance).unwrap() else {
            panic!("expected original rows");
        };
        assert_eq!(batch.rows, vec![b"original".to_vec()]);
        ticket.written();
    }

    #[test]
    fn unknown_fragment_is_an_error() {
        let store = Arc::new(ResultStore::default());
        assert!(
            store
                .begin_fetch(FragmentInstanceId::from_halves(9, 9))
                .is_err()
        );
    }
}
