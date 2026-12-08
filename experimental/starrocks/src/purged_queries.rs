//! Which queries were purged, so a run of a purged query that is still queued never starts.

use std::sync::Mutex;

use crate::recent_queries::{REMEMBER_FOR, RecentQueries};
use crate::result_store::FragmentInstanceId;

/// How many purged queries the engine remembers, so a run of one still queued is refused.
const PURGED_QUERIES: usize = 4096;

/// The queries whose runs must not start.
#[derive(Debug)]
pub(crate) struct PurgedQueries {
    purged: Mutex<RecentQueries<()>>,
}

impl Default for PurgedQueries {
    fn default() -> Self {
        Self {
            purged: Mutex::new(RecentQueries::new(REMEMBER_FOR, PURGED_QUERIES)),
        }
    }
}

impl PurgedQueries {
    /// Records that `query` was purged: a run of it still queued never starts.
    pub(crate) fn purge(&self, query: FragmentInstanceId) {
        self.lock().get_or_insert_with(query, || ());
    }

    /// Whether a run of `query` must not start.
    pub(crate) fn contains(&self, query: Option<FragmentInstanceId>) -> bool {
        query.is_some_and(|query| self.lock().get(query).is_some())
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, RecentQueries<()>> {
        self.purged
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_queued_run_of_a_purged_query_never_starts() {
        let purged = PurgedQueries::default();
        let query = FragmentInstanceId::from_halves(5, 0);
        purged.purge(query);
        assert!(purged.contains(Some(query)));
        assert!(!purged.contains(Some(FragmentInstanceId::from_halves(5, 7))));
        assert!(!purged.contains(None));
    }
}
