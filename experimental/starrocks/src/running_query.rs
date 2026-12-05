//! Which queries have runs in flight on the engine, and which were purged, so a run of a purged
//! query that is still queued never starts.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use crate::recent_queries::{REMEMBER_FOR, RecentQueries};
use crate::result_store::FragmentInstanceId;

/// How many purged queries the engine remembers, so a run of one still queued is refused.
const PURGED_QUERIES: usize = 4096;

#[derive(Debug)]
struct State {
    /// How many runs each query has in flight, by [`FragmentInstanceId::query_hi`]. A query
    /// with none has no entry.
    running: HashMap<u64, usize>,
    /// Queries purged here: a run of one that was still queued never starts.
    purged: RecentQueries<()>,
}

/// The runs in flight on the engine, and the queries whose runs must not start.
#[derive(Debug)]
pub(crate) struct RunningQuery {
    state: Mutex<State>,
}

impl Default for RunningQuery {
    fn default() -> Self {
        Self {
            state: Mutex::new(State {
                running: HashMap::new(),
                purged: RecentQueries::new(REMEMBER_FOR, PURGED_QUERIES),
            }),
        }
    }
}

impl RunningQuery {
    /// Records a run of `query` as in flight until the returned [`Run`] drops. Returns `None`
    /// when `query` was already purged: the run must then not start.
    pub(crate) fn begin(&self, query: Option<FragmentInstanceId>) -> Option<Run<'_>> {
        let query = query.map(FragmentInstanceId::query_hi);
        let mut state = self.lock();
        if let Some(query) = query {
            if state.purged.get(query).is_some() {
                return None;
            }
            *state.running.entry(query).or_default() += 1;
        }
        Some(Run {
            running: self,
            query,
        })
    }

    /// Runs `run` as a run of `query`. Returns `None`, without running it, when `query` was
    /// already purged.
    pub(crate) fn run_as<T>(
        &self,
        query: Option<FragmentInstanceId>,
        run: impl FnOnce() -> T,
    ) -> Option<T> {
        let _run = self.begin(query)?;
        Some(run())
    }

    /// Records that `query` was purged: a run of it still queued never starts.
    pub(crate) fn purge(&self, query: FragmentInstanceId) {
        self.lock()
            .purged
            .get_or_insert_with(query.query_hi(), || ());
    }

    /// Whether a run of `query` is in flight.
    #[cfg(test)]
    pub(crate) fn is_running(&self, query: FragmentInstanceId) -> bool {
        self.lock().running.contains_key(&query.query_hi())
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// One run in flight. Dropping it ends the record however the run ended, a panic included.
#[derive(Debug)]
pub(crate) struct Run<'a> {
    running: &'a RunningQuery,
    query: Option<u64>,
}

impl Drop for Run<'_> {
    fn drop(&mut self) {
        let Some(query) = self.query else {
            return;
        };
        let mut state = self.running.lock();
        if let Some(runs) = state.running.get_mut(&query) {
            *runs -= 1;
            if *runs == 0 {
                state.running.remove(&query);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_that_panics_leaves_no_record() {
        let running = RunningQuery::default();
        let query = FragmentInstanceId::from_halves(3, 1);
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            running.run_as(Some(query), || panic!("the engine panicked"))
        }));
        assert!(panicked.is_err());
        assert!(!running.is_running(query), "the record is cleared");
    }

    #[test]
    fn a_queued_run_of_a_purged_query_never_starts() {
        let running = RunningQuery::default();
        running.purge(FragmentInstanceId::from_halves(5, 0));
        assert_eq!(
            running.run_as(Some(FragmentInstanceId::from_halves(5, 7)), || ()),
            None
        );
        assert_eq!(
            running.run_as(Some(FragmentInstanceId::from_halves(6, 7)), || 42),
            Some(42)
        );
    }

    #[test]
    fn a_query_is_running_until_the_last_of_its_runs_ends() {
        let running = RunningQuery::default();
        let (ours, theirs) = (
            FragmentInstanceId::from_halves(7, 1),
            FragmentInstanceId::from_halves(8, 1),
        );
        let receiver = running.begin(Some(ours)).unwrap();
        let sender = running
            .begin(Some(FragmentInstanceId::from_halves(7, 2)))
            .unwrap();
        let other = running.begin(Some(theirs)).unwrap();
        drop(receiver);
        assert!(running.is_running(ours), "its sender still runs");
        drop(other);
        assert!(!running.is_running(theirs));
        assert!(running.is_running(ours), "another query's end is not ours");
        drop(sender);
        assert!(!running.is_running(ours));
    }
}
