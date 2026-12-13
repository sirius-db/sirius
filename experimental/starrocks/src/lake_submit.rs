//! Declared scans handed to the engine: a submission, its completion, and the bounds of the
//! worker that runs it.
//!
//! A plan without declared scans is executed as before ([`FragmentExecutor::execute`]). A plan
//! with declared scans is a [`Submission`]: the plan, its declarations and the checked set of
//! stores, tagged with the attempt it belongs to. The worker takes a reservation for everything
//! it keeps on behalf of a submission before it keeps it, and a submission that finds a bound
//! reached is refused before it is accepted.
//!
//! [`FragmentExecutor::execute`]: crate::FragmentExecutor::execute

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use sha2::{Digest, Sha256};
use starrocks_plan_translator::{
    CnReason, LakeClassKind, LakeColumnDecl, LakeDeleteDecl, LakeFileDecl, LakeOutcome, LakeRanges,
    LakeScanDecl, ReasonCode, RedactedStore, StoreProperties, TranslatedPlan,
};

use crate::fragment_executor::FragmentResult;

/// The engine's numbers of `lake_disabled` and `lake_executor`. The lane that links the engine
/// checks them against the engine's catalog.
pub const ENGINE_LAKE_DISABLED: u16 = 45;
pub(crate) const ENGINE_LAKE_EXECUTOR: u16 = 33;

/// The version of the engine's lake-scan interface this compute node speaks.
pub(crate) const LAKE_ABI: u32 = 1;

/// One attempt of a query.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AttemptId {
    pub query_hi: i64,
    pub query_lo: i64,
    pub epoch: u64,
}

/// One fragment instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InstanceId {
    pub hi: i64,
    pub lo: i64,
}

#[cfg(all(feature = "testing", feature = "sirius-engine"))]
thread_local! {
    static FACTORY_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How often the factory ran on the calling thread: for the worker's witness.
#[cfg(all(feature = "testing", feature = "sirius-engine"))]
pub(crate) fn factory_calls_on_this_thread() -> usize {
    FACTORY_CALLS.with(std::cell::Cell::get)
}

/// The stores a submission's declared scans may read from, checked once. It shows the stores
/// as they may be shown; the settings themselves are in the engine's set, when the engine is
/// linked, and nowhere else.
pub struct StoreSetHandle {
    stores: Vec<RedactedStore>,
    /// What the set keeps of the settings it was made of, in bytes.
    retained_bytes: usize,
    /// A digest of the settings of its stores, in the order of their prefixes: what tells two
    /// sets apart that were made independently. It is never shown.
    fingerprint: [u8; 32],
    #[cfg(feature = "sirius-engine")]
    checked: sirius_ffi::ObjectStoreSet,
}

/// What a set of stores is charged for one store beside its strings: the engine's settings and
/// IO configuration, their owners, and the store as it is shown.
const STORE_FIXED_BYTES: usize = 1024;

/// Why a set of stores was not made.
#[derive(Debug)]
pub(crate) enum SetRefusal {
    /// The properties are malformed, or two stores claim one prefix.
    Invalid(String),
    /// The factory failed for a reason that is not the properties.
    #[cfg_attr(not(feature = "sirius-engine"), allow(dead_code))]
    Failed(String),
}

/// Whether `endpoint` is `http://host[:port]` or `https://host[:port]`: a host name of letters,
/// digits, `.` and `-`, or an IPv6 address in brackets, and a decimal port from 1 to 65535. No
/// user information, path, query or fragment. The engine accepts every such endpoint.
fn is_origin(endpoint: &str) -> bool {
    let Some(rest) = endpoint
        .strip_prefix("http://")
        .or_else(|| endpoint.strip_prefix("https://"))
    else {
        return false;
    };
    let (host, port) = match rest.strip_prefix('[') {
        Some(literal) => {
            let Some((address, after)) = literal.split_once(']') else {
                return false;
            };
            if address.parse::<std::net::Ipv6Addr>().is_err() {
                return false;
            }
            match after.strip_prefix(':') {
                Some(port) => (address, Some(port)),
                None if after.is_empty() => (address, None),
                None => return false,
            }
        }
        None => {
            let (host, port) = match rest.split_once(':') {
                Some((host, port)) => (host, Some(port)),
                None => (rest, None),
            };
            let name = |byte: u8| byte.is_ascii_alphanumeric() || byte == b'.' || byte == b'-';
            if !host.bytes().all(name) {
                return false;
            }
            (host, port)
        }
    };
    !host.is_empty()
        && port.is_none_or(|port| {
            !port.is_empty()
                && port.len() <= 5
                && port.bytes().all(|byte| byte.is_ascii_digit())
                && matches!(port.parse::<u32>(), Ok(1..=65535))
        })
}

/// Whether `prefix` is empty, `s3://bucket/` or `s3://bucket/prefix/`: a bucket of letters,
/// digits, `.`, `_` and `-` that is not `.` or `..`, a trailing slash, and no segment that is
/// empty, `.` or `..` or holds `%`, `?`, `#`, a space or a control byte. The engine accepts
/// every such prefix.
fn is_scope(prefix: &str) -> bool {
    if prefix.is_empty() {
        return true;
    }
    let Some(rest) = prefix
        .strip_prefix("s3://")
        .and_then(|rest| rest.strip_suffix('/'))
    else {
        return false;
    };
    let mut segments = rest.split('/');
    let bucket = segments.next().unwrap_or("");
    let named = |byte: u8| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-');
    !bucket.is_empty()
        && bucket != "."
        && bucket != ".."
        && bucket.bytes().all(named)
        && segments.all(|segment| {
            !segment.is_empty()
                && segment != "."
                && segment != ".."
                && segment
                    .bytes()
                    .all(|byte| byte > 0x20 && byte != 0x7f && !matches!(byte, b'%' | b'?' | b'#'))
        })
}

impl StoreSetHandle {
    /// Checks the properties and returns the set: the one place the engine's factory runs.
    /// With and without the engine the same sets pass: a store needs its endpoint, region and
    /// both keys, the endpoint is `http://host[:port]` or `https://host[:port]`, the prefix is
    /// empty or `s3://bucket/[prefix/]`, equal stores of one prefix are one, and different
    /// stores of one prefix are refused. Every set that passes here passes the engine's own
    /// check of these fields. The error names a field, never a value.
    pub fn checked(properties: &[StoreProperties]) -> Result<Arc<Self>, String> {
        Self::check(properties).map_err(|refusal| match refusal {
            SetRefusal::Invalid(text) | SetRefusal::Failed(text) => text,
        })
    }

    /// As [`StoreSetHandle::checked`], and tells properties that are refused from a factory
    /// that failed for another reason.
    pub(crate) fn check(properties: &[StoreProperties]) -> Result<Arc<Self>, SetRefusal> {
        #[cfg(all(feature = "testing", feature = "sirius-engine"))]
        FACTORY_CALLS.with(|calls| calls.set(calls.get() + 1));
        let invalid = |what: &str| SetRefusal::Invalid(format!("store properties: {what}"));
        let mut kept: Vec<&StoreProperties> = Vec::new();
        let mut by_prefix: HashMap<&str, &StoreProperties> = HashMap::new();
        for store in properties {
            let settings = store.factory_settings();
            for (field, value) in [
                ("endpoint is empty", settings.endpoint),
                ("region is empty", settings.region),
                ("access_key is empty", settings.access_key),
                ("secret_key is empty", settings.secret_key),
            ] {
                if value.is_empty() {
                    return Err(invalid(field));
                }
            }
            if !is_origin(settings.endpoint) {
                return Err(invalid("endpoint is not http(s)://host[:port]"));
            }
            if !is_scope(settings.uri_prefix) {
                return Err(invalid("uri_prefix is not s3://bucket/[prefix/]"));
            }
            match by_prefix.get(settings.uri_prefix) {
                Some(known) if *known == store => {}
                Some(_) => return Err(invalid("two stores for one uri_prefix")),
                None => {
                    by_prefix.insert(settings.uri_prefix, store);
                    kept.push(store);
                }
            }
        }
        // What the set is charged for each store, with and without the engine: the strings of
        // its settings three times — as they are shown, and in the engine's settings and its
        // IO configuration — and a fixed amount for the structures around them.
        let retained_bytes = kept.iter().fold(0usize, |bytes, store| {
            bytes
                .saturating_add(STORE_FIXED_BYTES)
                .saturating_add(store.retained_bytes().saturating_mul(3))
        });
        #[cfg(feature = "sirius-engine")]
        let checked = {
            // A library that is older than the lake-scan interface has no factory to call.
            if sirius_ffi::lake_abi_version_if_present() != Some(LAKE_ABI) {
                return Err(SetRefusal::Failed(
                    "the engine library has no lake-scan interface".to_string(),
                ));
            }
            let configs: Vec<sirius_ffi::ObjectStoreConfigArgs> = kept
                .iter()
                .map(|store| {
                    let settings = store.factory_settings();
                    sirius_ffi::ObjectStoreConfigArgs {
                        endpoint: settings.endpoint.to_owned(),
                        region: settings.region.to_owned(),
                        access_key: settings.access_key.to_owned(),
                        secret_key: settings.secret_key.to_owned(),
                        session_token: settings.session_token.to_owned(),
                        uri_prefix: settings.uri_prefix.to_owned(),
                        ..Default::default()
                    }
                })
                .collect();
            sirius_ffi::ObjectStoreSet::new_checked(&configs).map_err(|err| match err {
                sirius_ffi::StoreSetError::Refused(err) => SetRefusal::Invalid(err.to_string()),
                // What the engine says of a failure that is not a configuration is not repeated.
                sirius_ffi::StoreSetError::Failed(_) => {
                    SetRefusal::Failed("the engine could not make the set of stores".to_string())
                }
            })?
        };
        let mut ordered = kept.clone();
        ordered.sort_by_key(|store| store.factory_settings().uri_prefix);
        let mut digest = Sha256::new();
        for store in ordered {
            let settings = store.factory_settings();
            for field in [
                settings.endpoint,
                settings.region,
                settings.access_key,
                settings.secret_key,
                settings.session_token,
                settings.uri_prefix,
            ] {
                // Each field with its length, so that no two lists of fields read alike.
                digest.update((field.len() as u64).to_le_bytes());
                digest.update(field.as_bytes());
            }
        }
        Ok(Arc::new(Self {
            stores: kept.iter().map(|store| store.redacted()).collect(),
            retained_bytes,
            fingerprint: digest.finalize().into(),
            #[cfg(feature = "sirius-engine")]
            checked,
        }))
    }

    /// What the set keeps of the settings it was made of, in bytes.
    pub(crate) fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    /// The stores of the set, as they may be shown.
    pub fn stores(&self) -> &[RedactedStore] {
        &self.stores
    }

    /// Whether `other` is a set of the same stores with the same settings, however and
    /// whenever it was made.
    pub fn same_stores(&self, other: &Self) -> bool {
        #[cfg(feature = "sirius-engine")]
        if !self.checked.same_stores(&other.checked) {
            return false;
        }
        self.fingerprint == other.fingerprint
    }

    /// The engine's checked set.
    #[cfg(feature = "sirius-engine")]
    pub(crate) fn engine_set(&self) -> &sirius_ffi::ObjectStoreSet {
        &self.checked
    }
}

impl std::fmt::Debug for StoreSetHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StoreSetHandle")
            .field("stores", &self.stores)
            .finish_non_exhaustive()
    }
}

/// A plan with declared scans, for one attempt.
#[derive(Clone, Debug)]
pub struct Submission {
    pub attempt: AttemptId,
    pub instance: InstanceId,
    pub plan: Arc<TranslatedPlan>,
    pub stores: Option<Arc<StoreSetHandle>>,
}

/// How a submission ended. A submission is accepted when it was admitted and the build of its
/// fragment was committed: a refusal before that is [`Completion::Refused`], any failure after
/// it is [`Completion::AcceptedFailure`]. Both carry the outcome as it was reported.
#[derive(Clone, Debug)]
pub enum Completion {
    Refused(LakeOutcome),
    AcceptedFailure(LakeOutcome),
    Done(FragmentResult),
}

/// The bounds of the worker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueLimits {
    /// Submissions that wait or are being worked on.
    pub submissions: usize,
    /// The bytes of their plans and declarations.
    pub submission_bytes: usize,
    /// Fragments that are built and have not run.
    pub built_unrun: usize,
    /// The bytes of results that wait to be delivered.
    pub parked_bytes: usize,
}

impl Default for QueueLimits {
    /// Provisional.
    fn default() -> Self {
        Self {
            submissions: 64,
            submission_bytes: 256 << 20,
            built_unrun: 16,
            parked_bytes: 1 << 30,
        }
    }
}

/// What the worker holds now, in the units of [`QueueLimits`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueueUsage {
    pub submissions: usize,
    pub submission_bytes: usize,
    pub built_unrun: usize,
    pub parked_bytes: usize,
}

/// How far a submission has come.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Stage {
    Admitted,
    /// The build of the fragment was committed: the submission is accepted.
    BuildCommitted,
    Prepared,
    Ran,
    Delivered,
}

/// What the linked engine library offers.
pub trait EngineCapability: Send + Sync {
    /// The version of its lake-scan interface; `None` when the library has no such interface.
    fn lake_abi(&self) -> Option<u32>;

    /// Whether the engine itself has declared scans turned on.
    fn lake_enabled(&self) -> bool {
        true
    }
}

/// A library without the lake-scan interface: what a compute node without an engine has.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NoLakeCapability;

impl EngineCapability for NoLakeCapability {
    fn lake_abi(&self) -> Option<u32> {
        None
    }
}

/// What an executor tells of a submission while it works on it. The calls come from the
/// executor's own threads, and an observer must not wait for the executor in them. The two
/// notices are not ordered: `admitted` can arrive after `accepted`, or while it runs. An
/// observer derives no state from their order.
pub trait SubmissionObserver: Send + Sync {
    /// The submission was handed to the worker's queue. A notice for counting.
    fn admitted(&self, _attempt: &AttemptId, _instance: &InstanceId) {}

    /// The build of the submission's fragment was committed: the submission is accepted, with
    /// the set of stores it is bound to. The call comes before the fragment is prepared or run.
    fn accepted(
        &self,
        attempt: &AttemptId,
        instance: &InstanceId,
        stores: Option<&Arc<StoreSetHandle>>,
    );
}

/// An observer that takes no notice.
#[cfg_attr(not(feature = "sirius-engine"), allow(dead_code))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Unobserved;

impl SubmissionObserver for Unobserved {
    fn accepted(&self, _: &AttemptId, _: &InstanceId, _: Option<&Arc<StoreSetHandle>>) {}
}

/// The outcome of the gate: declared scans are not accepted here.
pub(crate) fn lake_disabled() -> LakeOutcome {
    LakeOutcome {
        class: LakeClassKind::Unsupported,
        reason: ReasonCode::Engine(ENGINE_LAKE_DISABLED),
        phase: LakeOutcome::PHASE_CONSTRUCTION,
    }
}

/// A bound of the worker was reached while a reservation was taken in `phase`.
#[cfg_attr(not(feature = "sirius-engine"), allow(dead_code))]
pub(crate) fn process_limit(phase: u8) -> LakeOutcome {
    LakeOutcome {
        class: LakeClassKind::Failed,
        reason: ReasonCode::Cn(CnReason::PROCESS_LIMIT),
        phase,
    }
}

/// A failure of a submission that neither the engine nor this compute node classified,
/// observed in `phase`: the executor's.
pub(crate) fn unclassified(phase: u8) -> LakeOutcome {
    LakeOutcome {
        class: LakeClassKind::Failed,
        reason: ReasonCode::Engine(ENGINE_LAKE_EXECUTOR),
        phase,
    }
}

/// A plan with declared scans in a fragment that is not the root of a result.
pub(crate) fn unsupported_topology() -> LakeOutcome {
    LakeOutcome {
        class: LakeClassKind::Unsupported,
        reason: ReasonCode::Cn(CnReason::UNSUPPORTED_TOPOLOGY),
        phase: LakeOutcome::PHASE_VALIDATION,
    }
}

/// The stores of a plan did not pass [`StoreSetHandle::checked`].
pub(crate) fn invalid_store() -> LakeOutcome {
    LakeOutcome {
        class: LakeClassKind::Invalid,
        reason: ReasonCode::Cn(CnReason::INVALID_STORE),
        phase: LakeOutcome::PHASE_CONSTRUCTION,
    }
}

/// An instance was dispatched again while its dispatch was being worked on.
pub(crate) fn duplicate_instance() -> LakeOutcome {
    LakeOutcome {
        class: LakeClassKind::Invalid,
        reason: ReasonCode::Cn(CnReason::DUPLICATE_INSTANCE),
        phase: LakeOutcome::PHASE_CONSTRUCTION,
    }
}

/// The compute node could not encode a result it received.
pub(crate) fn result_encoding() -> LakeOutcome {
    LakeOutcome {
        class: LakeClassKind::Failed,
        reason: ReasonCode::Cn(CnReason::RESULT_ENCODING),
        phase: LakeOutcome::PHASE_EXECUTION,
    }
}

/// The transport reported that a result was not delivered.
pub(crate) fn result_delivery() -> LakeOutcome {
    LakeOutcome {
        class: LakeClassKind::Failed,
        reason: ReasonCode::Cn(CnReason::RESULT_DELIVERY),
        phase: LakeOutcome::PHASE_EXECUTION,
    }
}

/// What the queue keeps of a submission while it waits and is worked on: its plan as the bytes
/// the build is given, its declarations and its stores. The decoded plan is not kept.
#[cfg_attr(not(feature = "sirius-engine"), allow(dead_code))]
pub(crate) struct Queued {
    pub(crate) attempt: AttemptId,
    pub(crate) instance: InstanceId,
    /// The Substrait plan, encoded.
    pub(crate) plan: Vec<u8>,
    pub(crate) scans: Vec<LakeScanDecl>,
    pub(crate) stores: Option<Arc<StoreSetHandle>>,
}

#[cfg_attr(not(feature = "sirius-engine"), allow(dead_code))]
impl Queued {
    /// What the queued form of `submission` weighs, by the capacity of what it keeps: the
    /// encoded plan; the declarations, twice, because the worker converts them into the
    /// engine's form beside the ones it was handed; and what the set of stores keeps of its
    /// settings. `None` when the weight does not fit a `usize`.
    pub(crate) fn weight(submission: &Submission) -> Option<usize> {
        use prost::Message;
        use std::mem::size_of;
        let plan = &submission.plan;
        let mut weight = Some(size_of::<Self>());
        let mut add = |bytes: usize| weight = weight.and_then(|weight| weight.checked_add(bytes));
        let list = |items: usize, each: usize| items.saturating_mul(each);
        let text = |text: &Option<String>| text.as_ref().map_or(0, String::capacity);
        add(plan.plan.encoded_len());
        for _ in 0..2 {
            add(list(plan.lake_scans.capacity(), size_of::<LakeScanDecl>()));
            for scan in &plan.lake_scans {
                add(list(scan.columns.capacity(), size_of::<LakeColumnDecl>()));
                for column in &scan.columns {
                    add(column.name.capacity());
                }
                add(list(
                    scan.delete_files.capacity(),
                    size_of::<LakeDeleteDecl>(),
                ));
                for file in &scan.delete_files {
                    add(file.location.capacity());
                    add(text(&file.strong_etag));
                }
                add(list(scan.files.capacity(), size_of::<LakeFileDecl>()));
                for file in &scan.files {
                    add(file.location.capacity());
                    add(text(&file.strong_etag));
                    add(text(&file.delete_key));
                    add(list(file.deletes.capacity(), size_of::<u32>()));
                    if let LakeRanges::Ranged(ranges) = &file.ranges {
                        add(list(ranges.capacity(), size_of::<(u64, u64)>()));
                    }
                }
            }
        }
        if let Some(stores) = &submission.stores {
            add(size_of::<StoreSetHandle>());
            add(stores.retained_bytes());
        }
        weight
    }

    /// The queued form of `submission`. The plan is encoded into exactly the bytes its weight
    /// counted. The declarations are moved out of the plan when the submission is its only
    /// owner, and copied otherwise. The submission's share of the decoded plan ends here.
    pub(crate) fn of(submission: Submission) -> Self {
        let Submission {
            attempt,
            instance,
            plan,
            stores,
        } = submission;
        let encoded = plan.to_substrait_bytes();
        let scans = match Arc::try_unwrap(plan) {
            Ok(plan) => plan.lake_scans,
            Err(shared) => shared.lake_scans.clone(),
        };
        Self {
            attempt,
            instance,
            plan: encoded,
            scans,
            stores,
        }
    }
}

/// Whether declared scans may be submitted: the switch is on, the library speaks the version
/// this compute node speaks, and the engine has declared scans turned on. Checked before
/// anything is declared or enqueued.
pub(crate) fn gate(capability: &dyn EngineCapability, enabled: bool) -> Result<(), LakeOutcome> {
    if enabled && capability.lake_abi() == Some(LAKE_ABI) && capability.lake_enabled() {
        Ok(())
    } else {
        Err(lake_disabled())
    }
}

/// The ledger of the worker's bounds. A reservation is taken before the thing it stands for
/// is enqueued or kept, and is released when it is dropped.
#[cfg_attr(not(feature = "sirius-engine"), allow(dead_code))]
#[derive(Debug)]
pub(crate) struct Ledger {
    limits: QueueLimits,
    used: Mutex<QueueUsage>,
}

/// A share of the ledger. Dropping it gives the share back.
#[derive(Debug)]
pub(crate) struct Reservation {
    ledger: Arc<Ledger>,
    held: QueueUsage,
}

#[cfg_attr(not(feature = "sirius-engine"), allow(dead_code))]
impl Ledger {
    pub(crate) fn new(limits: QueueLimits) -> Arc<Self> {
        Arc::new(Self {
            limits,
            used: Mutex::new(QueueUsage::default()),
        })
    }

    pub(crate) fn usage(&self) -> QueueUsage {
        *self.used.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the results that wait to be delivered have reached their bound.
    pub(crate) fn parked_full(&self) -> bool {
        self.usage().parked_bytes >= self.limits.parked_bytes
    }

    /// Whether the fragments that are built and have not run have reached their bound.
    pub(crate) fn built_full(&self) -> bool {
        self.usage().built_unrun >= self.limits.built_unrun
    }

    /// A submission of `bytes` that waits or is being worked on.
    pub(crate) fn reserve_submission(self: &Arc<Self>, bytes: usize) -> Option<Reservation> {
        self.reserve(QueueUsage {
            submissions: 1,
            submission_bytes: bytes,
            ..QueueUsage::default()
        })
    }

    /// A fragment that is built and has not run.
    pub(crate) fn reserve_built(self: &Arc<Self>) -> Option<Reservation> {
        self.reserve(QueueUsage {
            built_unrun: 1,
            ..QueueUsage::default()
        })
    }

    /// A result of `bytes` that waits to be delivered.
    pub(crate) fn reserve_parked(self: &Arc<Self>, bytes: usize) -> Option<Reservation> {
        self.reserve(QueueUsage {
            parked_bytes: bytes,
            ..QueueUsage::default()
        })
    }

    fn reserve(self: &Arc<Self>, wanted: QueueUsage) -> Option<Reservation> {
        let fits = |used: usize, more: usize, limit: usize| {
            used.checked_add(more).filter(|total| *total <= limit)
        };
        let mut used = self.used.lock().unwrap_or_else(PoisonError::into_inner);
        let next = QueueUsage {
            submissions: fits(
                used.submissions,
                wanted.submissions,
                self.limits.submissions,
            )?,
            submission_bytes: fits(
                used.submission_bytes,
                wanted.submission_bytes,
                self.limits.submission_bytes,
            )?,
            built_unrun: fits(
                used.built_unrun,
                wanted.built_unrun,
                self.limits.built_unrun,
            )?,
            parked_bytes: fits(
                used.parked_bytes,
                wanted.parked_bytes,
                self.limits.parked_bytes,
            )?,
        };
        *used = next;
        Some(Reservation {
            ledger: Arc::clone(self),
            held: wanted,
        })
    }
}

impl Reservation {
    /// The ledger the share is of.
    pub(crate) fn ledger(&self) -> &Arc<Ledger> {
        &self.ledger
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut used = self
            .ledger
            .used
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        used.submissions -= self.held.submissions;
        used.submission_bytes -= self.held.submission_bytes;
        used.built_unrun -= self.held.built_unrun;
        used.parked_bytes -= self.held.parked_bytes;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Library(Option<u32>, bool);
    impl EngineCapability for Library {
        fn lake_abi(&self) -> Option<u32> {
            self.0
        }
        fn lake_enabled(&self) -> bool {
            self.1
        }
    }

    #[test]
    fn the_gate_needs_the_switch_the_known_version_and_the_engines_setting() {
        assert!(gate(&Library(Some(LAKE_ABI), true), true).is_ok());
        for (library, enabled) in [
            (Library(None, true), true),
            (Library(Some(LAKE_ABI + 1), true), true),
            (Library(Some(LAKE_ABI), true), false),
            (Library(Some(LAKE_ABI), false), true),
        ] {
            assert_eq!(gate(&library, enabled), Err(lake_disabled()));
        }
    }

    #[test]
    fn a_set_is_checked_the_same_way_without_the_engine() {
        let store = |endpoint: &str, prefix: &str| {
            StoreProperties::new(endpoint, "region", "access", "secret", prefix)
        };
        let refused = [
            store("stores.example:9000", "s3://depot-x/"),
            store("ftp://stores.example:9000", "s3://depot-x/"),
            store("http://holder@stores.example:9000", "s3://depot-x/"),
            store("http://stores.example:9000/path", "s3://depot-x/"),
            store("http://stores.example:9000", "depot-x/"),
            store("http://stores.example:9000", "s3:///key-y"),
            store("http://stores.example:9000", "s3://depot-x/?marker-y"),
            store("http://stores.example:65536", "s3://depot-x/"),
            store("http://stores.example:0", "s3://depot-x/"),
            store("http://stores.example:port", "s3://depot-x/"),
            store("http://[::1", "s3://depot-x/"),
            store("http://[:::]:9000", "s3://depot-x/"),
            store("http://[1.2.3.4]:9000", "s3://depot-x/"),
            store("http://[beef]", "s3://depot-x/"),
            store("http://stores.example:9000", "s3://depot-x/prefix"),
            store("http://stores.example:9000", "s3://depot-x//"),
            store("http://stores.example:9000", "s3://depot-x/../"),
            store("http://stores.example:9000", "s3://depot-x/a%20b/"),
        ];
        for store in refused {
            let err = StoreSetHandle::checked(&[store]).unwrap_err();
            for value in [
                "access",
                "secret",
                "stores.example",
                "holder",
                "depot-x",
                "-y",
            ] {
                assert!(!err.contains(value), "{value} is repeated in {err}");
            }
        }
        for accepted in [
            store("https://stores.example", ""),
            store("http://[::1]:9000", "s3://depot_1.x/"),
            store("https://[2001:db8::1]", "s3://depot-x/"),
            store("http://stores.example:65535", "s3://depot-x/a/b/"),
        ] {
            assert!(StoreSetHandle::checked(&[accepted]).is_ok());
        }
        let one = store("http://127.0.0.1:9000", "s3://bucket/a/");
        let other = store("http://127.0.0.1:9001", "s3://bucket/a/");
        let set = StoreSetHandle::checked(&[one.clone(), one.clone()]).unwrap();
        assert_eq!(set.stores().len(), 1);
        assert!(StoreSetHandle::checked(&[one, other]).is_err());
    }

    #[test]
    fn a_submission_weighs_what_it_keeps() {
        use starrocks_plan_translator::{
            LakeFileDecl, LakeProfileKind, LakeScanDecl, LakeVisibilityKind,
        };
        let submission = |etag: Option<String>| Submission {
            attempt: AttemptId {
                query_hi: 1,
                query_lo: 2,
                epoch: 3,
            },
            instance: InstanceId { hi: 4, lo: 5 },
            plan: Arc::new(TranslatedPlan {
                // One relation without content: two bytes when it is encoded.
                plan: prost::Message::decode(&[0x1a, 0x00][..]).unwrap(),
                output_names: vec!["a".to_string()],
                output_partition_columns: None,
                stream_inputs: Vec::new(),
                lake_scans: vec![LakeScanDecl {
                    scan_id: 1,
                    profile: LakeProfileKind::ParquetFiles,
                    columns: Vec::new(),
                    delete_files: Vec::new(),
                    files: vec![LakeFileDecl {
                        location: "s3://bucket/key".to_string(),
                        size: 1,
                        strong_etag: etag,
                        ranges: LakeRanges::Whole,
                        row_count: None,
                        delete_key: None,
                        visibility: LakeVisibilityKind::NotDeclared,
                        deletes: Vec::new(),
                    }],
                }],
                store_properties: Vec::new(),
                raw_ranges: Vec::new(),
                output_stream: None,
            }),
            stores: None,
        };
        let plain = Queued::weight(&submission(None)).unwrap();
        let tagged = Queued::weight(&submission(Some("x".repeat(100)))).unwrap();
        assert!(tagged >= plain + 200, "{tagged} against {plain}");
        // The queue keeps the plan encoded and the declarations it was handed. Room the
        // decoded plan holds beyond its content weighs nothing, because none of it is kept; a
        // submission that is the only owner of its plan is not copied.
        let mut only = submission(Some("x".repeat(100)));
        let decoded = &mut Arc::get_mut(&mut only.plan).unwrap().plan;
        decoded.relations.reserve(4096);
        assert_eq!(Queued::weight(&only).unwrap(), tagged);
        let files = only.plan.lake_scans[0].files.as_ptr();
        let queued = Queued::of(only);
        assert_eq!(queued.plan, [0x1a, 0x00]);
        assert_eq!(queued.plan.capacity(), 2);
        assert_eq!(queued.scans[0].files.as_ptr(), files);
        // A plan that has another owner stays that owner's: the queue holds no share of it.
        let shared = submission(None);
        let theirs = Arc::clone(&shared.plan);
        let queued = Queued::of(shared);
        assert_eq!(Arc::strong_count(&theirs), 1);
        assert_eq!(queued.scans, theirs.lake_scans);
        // A set that is handed in beside the plan weighs what it keeps of its settings.
        let mut with_set = submission(None);
        with_set.stores = StoreSetHandle::checked(&[StoreProperties::new(
            "http://127.0.0.1:9000",
            "region",
            &"k".repeat(300),
            "secret",
            "s3://depot/",
        )])
        .ok();
        #[cfg(not(feature = "sirius-engine"))]
        assert!(Queued::weight(&with_set).unwrap() >= plain + 600);
        #[cfg(feature = "sirius-engine")]
        let _ = with_set;
    }

    #[test]
    fn a_reservation_is_refused_at_the_bound_and_given_back_on_drop() {
        let ledger = Ledger::new(QueueLimits {
            submissions: 2,
            submission_bytes: 10,
            built_unrun: 1,
            parked_bytes: 5,
        });
        let first = ledger.reserve_submission(6).unwrap();
        assert!(ledger.reserve_submission(5).is_none(), "the byte bound");
        let second = ledger.reserve_submission(4).unwrap();
        assert!(ledger.reserve_submission(0).is_none(), "the count bound");
        let built = ledger.reserve_built().unwrap();
        assert!(ledger.reserve_built().is_none());
        let parked = ledger.reserve_parked(5).unwrap();
        assert!(ledger.reserve_parked(1).is_none());
        assert_eq!(
            ledger.usage(),
            QueueUsage {
                submissions: 2,
                submission_bytes: 10,
                built_unrun: 1,
                parked_bytes: 5
            }
        );
        drop((first, second, built, parked));
        assert_eq!(ledger.usage(), QueueUsage::default());
        assert!(ledger.reserve_submission(10).is_some());
    }

    #[test]
    fn a_reservation_that_overflows_is_refused() {
        let ledger = Ledger::new(QueueLimits {
            submissions: usize::MAX,
            submission_bytes: usize::MAX,
            built_unrun: 1,
            parked_bytes: 1,
        });
        let _held = ledger.reserve_submission(usize::MAX).unwrap();
        assert!(ledger.reserve_submission(1).is_none());
    }

    #[test]
    fn a_set_names_the_empty_field_and_no_value() {
        let store = StoreProperties::new("http://host:9000", "", "access", "secret", "");
        let err = StoreSetHandle::checked(&[store]).unwrap_err();
        assert!(err.contains("region"));
        assert!(!err.contains("access") && !err.contains("secret") && !err.contains("host"));
    }

    #[cfg(feature = "sirius-engine")]
    #[test]
    fn the_engine_numbers_this_crate_writes_are_the_engines() {
        assert_eq!(
            sirius_ffi::LakeReason(ENGINE_LAKE_DISABLED).name(),
            Some("lake_disabled")
        );
        assert_eq!(
            sirius_ffi::LakeReason(ENGINE_LAKE_EXECUTOR).name(),
            Some("lake_executor")
        );
        assert_eq!(sirius_ffi::lake_abi_version(), LAKE_ABI);
    }
}
