//! What this CN remembers about queries that ended, for a while after they did.
//!
//! A cancel can overtake a dispatch, so the CN remembers each ended query long enough to refuse
//! whatever of it comes late. Memory is bounded by time rather than by count: a count lets a burst
//! of short queries push out one that is still running. A hard cap backs the window up.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tracing::warn;

use crate::result_store::FragmentInstanceId;

/// How long an ended query is remembered before any query timeout was seen.
pub(crate) const REMEMBER_FOR: Duration = Duration::from_secs(3600);

/// The shortest window ended queries are remembered for, however short the query timeouts.
const REMEMBER_AT_LEAST: Duration = Duration::from_secs(600);

/// How long ended queries are remembered once `longest` is the longest query timeout seen: twice
/// that, as nothing of a query can arrive later than its own timeout by design.
pub(crate) fn window_for(longest: Duration) -> Duration {
    (longest * 2).max(REMEMBER_AT_LEAST)
}

/// At most this many ended queries are remembered; past it the oldest is forgotten early.
const MAX_ENDED_QUERIES: usize = 65_536;

/// How every cause of a normal end (QUERY_FINISHED, LIMIT_REACH) begins.
pub(crate) const ENDED_NORMALLY: &str = "the query ended normally";

/// Values by query id, each kept for a fixed time after it was first recorded, and at most `cap`
/// of them.
#[derive(Debug)]
pub(crate) struct RecentQueries<V> {
    window: Duration,
    cap: usize,
    /// What it holds for each query, and when that was recorded.
    entries: HashMap<FragmentInstanceId, (Instant, V)>,
    /// When each query was recorded, oldest first. An entry whose time no longer matches
    /// `entries` was removed or replaced, and is skipped.
    recorded: VecDeque<(Instant, FragmentInstanceId)>,
}

impl<V> Default for RecentQueries<V> {
    fn default() -> Self {
        Self::new(REMEMBER_FOR, MAX_ENDED_QUERIES)
    }
}

impl<V> RecentQueries<V> {
    pub(crate) fn new(window: Duration, cap: usize) -> Self {
        Self {
            window,
            cap,
            entries: HashMap::new(),
            recorded: VecDeque::new(),
        }
    }

    /// `query`'s value, recorded with `value()` first if it has none.
    pub(crate) fn get_or_insert_with(
        &mut self,
        query: FragmentInstanceId,
        value: impl FnOnce() -> V,
    ) -> &mut V {
        self.expire();
        if let std::collections::hash_map::Entry::Vacant(entry) = self.entries.entry(query) {
            let now = Instant::now();
            entry.insert((now, value()));
            self.recorded.push_back((now, query));
            self.cap_entries();
        }
        &mut self.entries.get_mut(&query).expect("recorded above").1
    }

    pub(crate) fn get(&mut self, query: FragmentInstanceId) -> Option<&V> {
        self.expire();
        self.entries.get(&query).map(|(_, value)| value)
    }

    /// Keeps each query for `window` after it was recorded.
    pub(crate) fn set_window(&mut self, window: Duration) {
        self.window = window;
    }

    pub(crate) fn remove(&mut self, query: FragmentInstanceId) -> Option<V> {
        self.entries.remove(&query).map(|(_, value)| value)
    }

    #[cfg(test)]
    pub(crate) fn len(&mut self) -> usize {
        self.expire();
        self.entries.len()
    }

    /// Forgets every query recorded longer ago than the window.
    fn expire(&mut self) {
        let now = Instant::now();
        while let Some(&(at, _)) = self.recorded.front() {
            if now.duration_since(at) < self.window {
                break;
            }
            self.forget_oldest();
        }
    }

    /// Forgets the oldest queries past the cap.
    fn cap_entries(&mut self) {
        while self.entries.len() > self.cap {
            if let Some(query) = self.forget_oldest() {
                warn!(
                    %query,
                    cap = self.cap,
                    "forgetting an ended query early: too many are remembered"
                );
            }
        }
    }

    /// Forgets the oldest recorded query, returning it unless its record was already gone.
    fn forget_oldest(&mut self) -> Option<FragmentInstanceId> {
        let (at, query) = self.recorded.pop_front()?;
        match self.entries.get(&query) {
            Some((recorded, _)) if *recorded == at => {
                self.entries.remove(&query);
                Some(query)
            }
            _ => None,
        }
    }
}

/// How one query ended on this CN.
#[derive(Debug, Default)]
struct QueryEnd {
    /// Why: its first failure, or the FE's cancel. Its later fragments are refused with it.
    cause: Option<Arc<str>>,
    /// The FE ended it: it cancelled the query, or this CN's result sink delivered the last row.
    /// A failure of its instances after that is only teardown.
    by_fe: bool,
    /// How many cancels the FE sent for it.
    cancels: u32,
}

/// The one record per ended query that dispatch, the deadlines and the cancel handler share.
#[derive(Debug)]
pub(crate) struct QueryEnds {
    ends: Mutex<RecentQueries<QueryEnd>>,
    /// The longest query timeout seen, which sizes the window.
    longest_timeout: Mutex<Duration>,
}

impl Default for QueryEnds {
    fn default() -> Self {
        Self::new(REMEMBER_FOR)
    }
}

impl QueryEnds {
    pub(crate) fn new(window: Duration) -> Self {
        Self {
            ends: Mutex::new(RecentQueries::new(window, MAX_ENDED_QUERIES)),
            longest_timeout: Mutex::new(Duration::ZERO),
        }
    }

    /// A query with `timeout` started here. Ended queries are then remembered for
    /// [`window_for`] the longest timeout seen; returns the new window when it changed.
    pub(crate) fn observe_timeout(&self, timeout: Duration) -> Option<Duration> {
        let mut longest = self
            .longest_timeout
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if timeout <= *longest {
            return None;
        }
        *longest = timeout;
        let window = window_for(timeout);
        self.lock().set_window(window);
        Some(window)
    }

    /// Records that `query` failed or ended because of `cause`, unless it already had a cause,
    /// which is kept. Returns whether this was the first.
    pub(crate) fn fail(&self, query: FragmentInstanceId, cause: &str) -> bool {
        let mut ends = self.lock();
        let end = ends.get_or_insert_with(query, QueryEnd::default);
        if end.cause.is_some() {
            return false;
        }
        end.cause = Some(Arc::from(cause));
        true
    }

    /// Records that `query` failed because of `cause`, unless it already ended in any way: it
    /// failed, or the FE ended it (a cancel, or its last row delivered here). Returns whether
    /// this claimed the failure, under one lock, so a normal end at the same moment can never be
    /// overtaken by it.
    pub(crate) fn fail_unless_ended(&self, query: FragmentInstanceId, cause: &str) -> bool {
        let mut ends = self.lock();
        let end = ends.get_or_insert_with(query, QueryEnd::default);
        if end.cause.is_some() || end.by_fe {
            return false;
        }
        end.cause = Some(Arc::from(cause));
        true
    }

    /// Why `query` ended here, if it did.
    pub(crate) fn cause(&self, query: FragmentInstanceId) -> Option<Arc<str>> {
        self.lock().get(query).and_then(|end| end.cause.clone())
    }

    /// The FE cancelled `query` because of `cause`. Returns how many cancels it sent for it so far.
    pub(crate) fn cancel(&self, query: FragmentInstanceId, cause: &str) -> u32 {
        let mut ends = self.lock();
        let end = ends.get_or_insert_with(query, QueryEnd::default);
        end.by_fe = true;
        end.cause.get_or_insert_with(|| Arc::from(cause));
        end.cancels += 1;
        end.cancels
    }

    /// This CN's result sink of `query` delivered its last row.
    pub(crate) fn delivered(&self, query: FragmentInstanceId) {
        self.lock()
            .get_or_insert_with(query, QueryEnd::default)
            .by_fe = true;
    }

    /// Whether the FE already ended `query`, so a failure of it is only teardown.
    pub(crate) fn ended_by_fe(&self, query: FragmentInstanceId) -> bool {
        self.lock().get(query).is_some_and(|end| end.by_fe)
    }

    /// How many cancels the FE sent for `query`.
    #[cfg(test)]
    pub(crate) fn cancels(&self, query: FragmentInstanceId) -> u32 {
        self.lock().get(query).map_or(0, |end| end.cancels)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, RecentQueries<QueryEnd>> {
        self.ends
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query(n: i64) -> FragmentInstanceId {
        FragmentInstanceId::from_halves(1, n)
    }

    #[test]
    fn a_query_is_remembered_for_the_window_however_many_others_end() {
        let mut recent = RecentQueries::new(Duration::from_millis(200), usize::MAX);
        *recent.get_or_insert_with(query(1), || "first") = "first";
        assert_eq!(
            *recent.get_or_insert_with(query(1), || "second"),
            "first",
            "the first value is kept"
        );
        for n in 2..5000 {
            recent.get_or_insert_with(query(n), || "burst");
        }
        assert_eq!(
            recent.get(query(1)),
            Some(&"first"),
            "a burst of queries pushes out none"
        );
        std::thread::sleep(Duration::from_millis(250));
        assert_eq!(recent.get(query(1)), None);
        assert_eq!(recent.len(), 0);
    }

    #[test]
    fn a_failure_is_claimed_only_while_the_query_has_not_ended() {
        let ends = QueryEnds::default();
        let (open, finished, failed) = (
            FragmentInstanceId::from_halves(20, 0),
            FragmentInstanceId::from_halves(21, 0),
            FragmentInstanceId::from_halves(22, 0),
        );
        ends.cancel(finished, "the query ended normally (QUERY_FINISHED)");
        ends.fail(failed, "scan exploded");
        assert!(ends.fail_unless_ended(open, "query timed out after 1 s on this CN"));
        assert!(!ends.fail_unless_ended(open, "again"));
        assert!(!ends.fail_unless_ended(finished, "query timed out after 1 s on this CN"));
        assert!(!ends.fail_unless_ended(failed, "query timed out after 1 s on this CN"));
        let delivered = FragmentInstanceId::from_halves(23, 0);
        ends.delivered(delivered);
        assert!(!ends.fail_unless_ended(delivered, "query timed out after 1 s on this CN"));
        assert_eq!(
            ends.cause(finished).as_deref(),
            Some("the query ended normally (QUERY_FINISHED)")
        );
    }

    #[test]
    fn the_ended_query_window_follows_the_longest_timeout() {
        assert_eq!(window_for(Duration::from_secs(1)), REMEMBER_AT_LEAST);
        assert_eq!(
            window_for(Duration::from_secs(3600)),
            Duration::from_secs(7200)
        );
        let ends = QueryEnds::default();
        assert_eq!(
            ends.observe_timeout(Duration::from_secs(900)),
            Some(Duration::from_secs(1800))
        );
        assert_eq!(
            ends.observe_timeout(Duration::from_secs(300)),
            None,
            "only longer"
        );

        // A short window forgets an ended query once it passed.
        let short = QueryEnds::new(Duration::from_millis(50));
        let query = FragmentInstanceId::from_halves(9, 0);
        short.fail(query, "boom");
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(short.cause(query), None);
    }

    #[test]
    fn past_the_cap_the_oldest_query_is_forgotten() {
        let mut recent = RecentQueries::new(REMEMBER_FOR, 3);
        for n in 1..=4 {
            recent.get_or_insert_with(query(n), || n);
        }
        assert_eq!(recent.len(), 3);
        assert_eq!(recent.get(query(1)), None);
        assert_eq!(recent.get(query(4)), Some(&4));
        // A removed and re-recorded query is not forgotten by its old record.
        recent.remove(query(2));
        recent.get_or_insert_with(query(2), || 20);
        recent.get_or_insert_with(query(5), || 5);
        assert_eq!(recent.get(query(2)), Some(&20));
        assert_eq!(recent.get(query(3)), None);
    }

    #[test]
    fn one_record_per_query_shared_by_failure_cancel_and_delivery() {
        let ends = QueryEnds::default();
        let query = FragmentInstanceId::from_halves(9, 0);
        let twin = FragmentInstanceId::from_halves(9, 4);
        assert!(ends.fail(query, "scan exploded"));
        assert!(!ends.fail(query, "a later error"));
        assert!(!ends.ended_by_fe(query));
        assert_eq!(
            ends.cancel(query, "query cancelled: the user cancelled the query"),
            1
        );
        assert_eq!(ends.cancel(query, "again"), 2);
        assert_eq!(
            ends.cause(query).as_deref(),
            Some("scan exploded"),
            "the first cause is kept"
        );
        assert!(ends.ended_by_fe(query));
        assert_eq!(ends.cause(twin), None, "the record is the query's alone");
        assert!(!ends.ended_by_fe(twin));
        assert_eq!(ends.cancels(twin), 0);
        assert!(ends.fail_unless_ended(twin, "query timed out after 1 s on this CN"));

        let delivered = FragmentInstanceId::from_halves(10, 2);
        ends.delivered(delivered);
        assert!(ends.ended_by_fe(delivered));
        assert_eq!(
            ends.cause(delivered),
            None,
            "a delivered query is not refused"
        );
    }
}
