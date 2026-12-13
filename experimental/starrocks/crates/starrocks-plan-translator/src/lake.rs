//! Declared lake scans as the compute node carries them from the translator to the engine: what
//! to read, the stores it may be read from, and the outcome of a declared scan.
//!
//! The values mirror the engine's request by name. The translator fills them; this crate has no
//! engine dependency, so the lanes with and without the engine share them.

use std::fmt;

use serde::{Deserialize, Serialize};

/// What kind of table a scan reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LakeProfileKind {
    ParquetFiles,
    Iceberg,
}

/// The type of a declared column. In a receipt's manifest it is its name in snake case.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LakeTypeKind {
    Boolean,
    TinyInt,
    SmallInt,
    Integer,
    BigInt,
    UTinyInt,
    USmallInt,
    UInteger,
    UBigInt,
    Float,
    Double,
    Varchar,
}

/// What a scan does about a declared column that a file does not have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LakeMissingKind {
    Required,
    NullIfAbsent,
}

/// The kind of a delete file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LakeDeleteKindKind {
    Position,
    Equality,
    DeletionVector,
}

/// What a declaration says about the deletes of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LakeVisibilityKind {
    NotDeclared,
    ProvedEmpty,
    Listed,
}

/// One declared column. A field id is a positive number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeColumnDecl {
    pub name: String,
    pub ty: LakeTypeKind,
    pub nullable: bool,
    pub field_id: Option<i32>,
    pub missing: LakeMissingKind,
}

/// One delete file. A file names it by its index in [`LakeScanDecl::delete_files`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeDeleteDecl {
    pub kind: LakeDeleteKindKind,
    pub location: String,
    /// The exact size of the object.
    pub size: u64,
    pub strong_etag: Option<String>,
}

/// The bytes of a file that a scan reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LakeRanges {
    Whole,
    /// `(start, length)` pairs; an empty list is refused by the engine.
    Ranged(Vec<(u64, u64)>),
}

/// One data file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeFileDecl {
    pub location: String,
    /// The exact size of the object.
    pub size: u64,
    pub strong_etag: Option<String>,
    pub ranges: LakeRanges,
    /// Advisory.
    pub row_count: Option<u64>,
    /// The key a position delete names the file by, when it is not its location.
    pub delete_key: Option<String>,
    pub visibility: LakeVisibilityKind,
    /// Indices into [`LakeScanDecl::delete_files`].
    pub deletes: Vec<u32>,
}

/// One scan of a fragment. The fragment's plan reads it by the name the engine gives `scan_id`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeScanDecl {
    pub scan_id: u64,
    pub profile: LakeProfileKind,
    pub columns: Vec<LakeColumnDecl>,
    pub delete_files: Vec<LakeDeleteDecl>,
    pub files: Vec<LakeFileDecl>,
}

/// The settings of one object store a fragment's declared scans may read from. `Debug` shows
/// what [`StoreProperties::redacted`] shows: never a key.
#[derive(Clone, PartialEq, Eq)]
pub struct StoreProperties {
    endpoint: String,
    region: String,
    access_key: String,
    secret_key: String,
    session_token: String,
    uri_prefix: String,
}

/// What may be shown of a store: the host of its endpoint, its region and its prefix without
/// user information, query or fragment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RedactedStore {
    pub endpoint_host: String,
    pub region: String,
    pub uri_prefix: String,
}

/// The settings of a store as the engine's factory takes them. It is for the one place that
/// makes the checked set of stores; `Debug` shows what [`StoreProperties::redacted`] shows.
pub struct FactorySettings<'a> {
    pub endpoint: &'a str,
    pub region: &'a str,
    pub access_key: &'a str,
    pub secret_key: &'a str,
    /// Empty when the credentials have no session token.
    pub session_token: &'a str,
    pub uri_prefix: &'a str,
}

impl fmt::Debug for FactorySettings<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FactorySettings")
            .field("endpoint_host", &authority_host(self.endpoint))
            .field("region", &self.region)
            .field("uri_prefix", &without_secrets(self.uri_prefix))
            .finish_non_exhaustive()
    }
}

/// What stands for text that is not shown.
const NOT_SHOWN: &str = "<redacted>";

/// The parts of a URI that may be shown: its scheme with `://`, when it starts with one, its
/// host and its path. A query and a fragment are never shown, and neither is user information.
/// `None` when the text does not tell user information from the rest: an `@` behind a `/`, `?`
/// or `#` — user information may hold any of them — or an `@` in a text without a scheme.
/// Only a scheme at the start of the text is a scheme: a `://` further in is not.
fn shown(uri: &str) -> Option<(&str, &str, &str)> {
    let scheme = uri.find("://").filter(|end| {
        let mut name = uri[..*end].bytes();
        name.next().is_some_and(|first| first.is_ascii_alphabetic())
            && name.all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'))
    });
    let (scheme, rest) = uri.split_at(scheme.map_or(0, |end| end + 3));
    let (authority, behind) = rest.split_at(rest.find(['/', '?', '#']).unwrap_or(rest.len()));
    if behind.contains('@') {
        return None;
    }
    let path = &behind[..behind.find(['?', '#']).unwrap_or(behind.len())];
    match authority.rfind('@') {
        None => Some((scheme, authority, path)),
        Some(_) if scheme.is_empty() => None,
        Some(at) => Some((scheme, &authority[at + 1..], path)),
    }
}

/// The host and port of a URI's authority: no user information, path, query or fragment.
fn authority_host(uri: &str) -> &str {
    shown(uri).map_or(NOT_SHOWN, |(_, host, _)| host)
}

/// A URI without its user information, query and fragment.
fn without_secrets(uri: &str) -> String {
    match shown(uri) {
        Some((scheme, host, path)) => format!("{scheme}{host}{path}"),
        None => NOT_SHOWN.to_owned(),
    }
}

impl StoreProperties {
    pub fn new(
        endpoint: &str,
        region: &str,
        access_key: &str,
        secret_key: &str,
        uri_prefix: &str,
    ) -> Self {
        Self {
            endpoint: endpoint.to_owned(),
            region: region.to_owned(),
            access_key: access_key.to_owned(),
            secret_key: secret_key.to_owned(),
            session_token: String::new(),
            uri_prefix: uri_prefix.to_owned(),
        }
    }

    /// The same settings with the session token of temporary credentials.
    pub fn with_session_token(mut self, session_token: &str) -> Self {
        self.session_token = session_token.to_owned();
        self
    }

    /// What may be shown of the store. An endpoint or a prefix can carry user information, a
    /// query or a fragment: none of them is shown, and of the endpoint no path either. A text
    /// that does not tell its user information from the rest is not shown at all, so a prefix
    /// with an `@` in its key is shown as `<redacted>`.
    pub fn redacted(&self) -> RedactedStore {
        RedactedStore {
            endpoint_host: authority_host(&self.endpoint).to_owned(),
            region: self.region.clone(),
            uri_prefix: without_secrets(&self.uri_prefix),
        }
    }

    /// The settings as they were given, keys included. The properties are plain data of
    /// whoever built them, and whoever holds them can read them here: it is not an access
    /// control. What is promised is that nothing that shows, logs or reports a store does —
    /// `Debug`, [`StoreProperties::redacted`], the checked set's stores and the messages for
    /// the frontend hold no key.
    pub fn factory_settings(&self) -> FactorySettings<'_> {
        FactorySettings {
            endpoint: &self.endpoint,
            region: &self.region,
            access_key: &self.access_key,
            secret_key: &self.secret_key,
            session_token: &self.session_token,
            uri_prefix: &self.uri_prefix,
        }
    }

    /// The bytes the settings hold: the capacity of their strings.
    pub fn retained_bytes(&self) -> usize {
        self.endpoint.capacity()
            + self.region.capacity()
            + self.access_key.capacity()
            + self.secret_key.capacity()
            + self.session_token.capacity()
            + self.uri_prefix.capacity()
    }
}

impl fmt::Debug for StoreProperties {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shown = self.redacted();
        f.debug_struct("StoreProperties")
            .field("endpoint_host", &shown.endpoint_host)
            .field("region", &shown.region)
            .field("uri_prefix", &shown.uri_prefix)
            .finish_non_exhaustive()
    }
}

/// The class of an outcome, as it was reported.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LakeClassKind {
    Invalid,
    Unsupported,
    Failed,
    Cancelled,
    /// A class this crate does not know, with its number.
    Unknown(u8),
}

impl LakeClassKind {
    /// The class a number of the engine names. An unknown number is kept.
    pub fn from_engine(number: u8) -> Self {
        match number {
            0 => Self::Invalid,
            1 => Self::Unsupported,
            2 => Self::Failed,
            3 => Self::Cancelled,
            other => Self::Unknown(other),
        }
    }
}

/// A reason that originates in the compute node, by its stable name. These reasons are not
/// numbers of the engine's catalog and do not extend it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CnReason(pub &'static str);

impl CnReason {
    /// The compute node could not encode a result it received.
    pub const RESULT_ENCODING: CnReason = CnReason("cn_result_encoding");
    /// The transport reported that a result was not delivered.
    pub const RESULT_DELIVERY: CnReason = CnReason("cn_result_delivery");
    /// A bound of the compute node's own queue was reached.
    pub const PROCESS_LIMIT: CnReason = CnReason("lake_process_limit");
    /// The tuple, table, range or delete data of a scan contradict each other or the evidence
    /// of the attempt, or one setting has two values.
    pub const INVALID_ASSIGNMENT: CnReason = CnReason("cn_lake_invalid_assignment");
    /// A well-formed assignment lacks the evidence that a declared scan needs.
    pub const MISSING_EVIDENCE: CnReason = CnReason("cn_lake_missing_evidence");
    /// The scan is of a kind that a declared scan does not serve.
    pub const UNSUPPORTED_SCAN: CnReason = CnReason("cn_lake_unsupported_scan");
    /// The store is set up in a way that a declared scan does not serve.
    pub const UNSUPPORTED_STORE: CnReason = CnReason("cn_lake_unsupported_store");
    /// The fragment is part of a topology that a declared scan does not serve.
    pub const UNSUPPORTED_TOPOLOGY: CnReason = CnReason("cn_lake_unsupported_topology");
    /// The settings of a store are malformed, or two stores claim one prefix.
    pub const INVALID_STORE: CnReason = CnReason("cn_lake_invalid_store");
    /// The instance is dispatched again while its dispatch is being worked on.
    pub const DUPLICATE_INSTANCE: CnReason = CnReason("cn_lake_duplicate_instance");
    /// A later scanning member of an attempt supplies a set of stores that is not the bound one.
    pub const STORE_SET_MISMATCH: CnReason = CnReason("lake_store_set_mismatch");
    /// An instance arrives for an attempt that closed with success.
    pub const GROUP_CLOSED: CnReason = CnReason("group_closed");
    /// An expected sender of an attempt did not arrive in time.
    pub const MISSING_SENDER: CnReason = CnReason("missing_sender");
    /// The root of an attempt did not arrive in time.
    pub const MISSING_ROOT: CnReason = CnReason("missing_root");
    /// The deadline of the query passed.
    pub const DEADLINE: CnReason = CnReason("deadline");
    /// A member of the attempt failed without a cause of its own.
    pub const PEER_FAILURE: CnReason = CnReason("peer_failure");
    /// The frontend cancelled the attempt.
    pub const CANCELLED: CnReason = CnReason("cancelled");

    /// The reasons this crate defines.
    const LISTED: [CnReason; 17] = [
        Self::RESULT_ENCODING,
        Self::RESULT_DELIVERY,
        Self::PROCESS_LIMIT,
        Self::INVALID_ASSIGNMENT,
        Self::MISSING_EVIDENCE,
        Self::UNSUPPORTED_SCAN,
        Self::UNSUPPORTED_STORE,
        Self::UNSUPPORTED_TOPOLOGY,
        Self::INVALID_STORE,
        Self::DUPLICATE_INSTANCE,
        Self::STORE_SET_MISMATCH,
        Self::GROUP_CLOSED,
        Self::MISSING_SENDER,
        Self::MISSING_ROOT,
        Self::DEADLINE,
        Self::PEER_FAILURE,
        Self::CANCELLED,
    ];

    /// What a message for the frontend may say of the reason: its name when it is one of the
    /// reasons this crate defines, and a fixed word otherwise. A reason is an open value; its
    /// text is not copied to the frontend.
    pub fn wire_token(self) -> &'static str {
        match Self::LISTED.iter().find(|listed| **listed == self) {
            Some(listed) => listed.0,
            None => "cn_reason_unlisted",
        }
    }
}

/// The reason of an outcome: the engine's number, unchanged, or a reason of the compute node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReasonCode {
    Engine(u16),
    Cn(CnReason),
}

/// The outcome of a declared scan as the compute node carries it: the class and the phase as
/// they were reported, and the reason with its origin. It is data inside the compute node; the
/// frontend gets a status code and a message without it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LakeOutcome {
    pub class: LakeClassKind,
    pub reason: ReasonCode,
    /// The phase in which the outcome arose, as the engine numbers it: 1 construction,
    /// 2 validation, 3 preparation, 4 execution.
    pub phase: u8,
}

impl LakeOutcome {
    /// Construction: a declaring call, or the gate before a submission.
    pub const PHASE_CONSTRUCTION: u8 = 1;
    /// Validation: the build of the fragment.
    pub const PHASE_VALIDATION: u8 = 2;
    /// Preparation.
    pub const PHASE_PREPARATION: u8 = 3;
    /// Execution: the run, the export and the delivery of the result.
    pub const PHASE_EXECUTION: u8 = 4;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_store_shows_its_host_and_never_a_key() {
        let store = StoreProperties::new(
            "https://user:pass@host.example:9000/path?signed=secret",
            "region-1",
            "access-key-value",
            "secret-key-value",
            "s3://holder:token@bucket/prefix/?marker=private#part",
        );
        let store = store.with_session_token("session-token-value");
        let shown = store.redacted();
        assert_eq!(shown.endpoint_host, "host.example:9000");
        assert_eq!(shown.uri_prefix, "s3://bucket/prefix/");
        for text in [
            format!("{store:?}"),
            format!("{:?}", store.factory_settings()),
        ] {
            for hidden in [
                "user",
                "pass",
                "signed",
                "access-key-value",
                "secret-key-value",
                "session-token-value",
                "holder",
                "token",
                "private",
                "part",
            ] {
                assert!(!text.contains(hidden), "{hidden} is shown in {text}");
            }
            assert!(text.contains("host.example:9000") && text.contains("s3://bucket/prefix/"));
        }
        assert_eq!(store.factory_settings().secret_key, "secret-key-value");
        assert_eq!(
            store.factory_settings().session_token,
            "session-token-value"
        );
    }

    #[test]
    fn a_malformed_store_shows_nothing_of_its_query_or_user_information() {
        // The properties are shown before they are checked, so they can hold anything.
        for (endpoint, prefix, host, shown_prefix) in [
            // A `://` that is not at the start is not a scheme: what follows it stays a query.
            (
                "node?next=x://hidden",
                "depot/p?next=x://hidden",
                "node",
                "depot/p",
            ),
            (
                "no de://hidden@h",
                "s3 ://holder:token@depot/",
                "<redacted>",
                "<redacted>",
            ),
            // User information that holds a `/`, a `?` or a `#`.
            (
                "http://holder:to/ken@node",
                "s3://holder:to/ken@depot/k/",
                "<redacted>",
                "<redacted>",
            ),
            (
                "http://holder:to?ken@node",
                "s3://holder:to#ken@depot/k/",
                "<redacted>",
                "<redacted>",
            ),
            // An `@` without a scheme, and one in a key.
            (
                "holder:token@node:9000",
                "s3://depot/a@b/",
                "<redacted>",
                "<redacted>",
            ),
            (
                "http://holder:to@ken@node:9000",
                "s3://holder@depot/k/",
                "node:9000",
                "s3://depot/k/",
            ),
        ] {
            let store = StoreProperties::new(endpoint, "region-1", "access", "secret", prefix);
            let shown = store.redacted();
            assert_eq!(shown.endpoint_host, host, "{endpoint}");
            assert_eq!(shown.uri_prefix, shown_prefix, "{prefix}");
            for text in [
                format!("{store:?}"),
                format!("{:?}", store.factory_settings()),
            ] {
                for hidden in [
                    "hidden", "holder", "token", "to/ken", "to?ken", "to#ken", "ken",
                ] {
                    assert!(!text.contains(hidden), "{hidden} is shown in {text}");
                }
            }
        }
    }

    #[test]
    fn only_a_listed_reason_is_named_to_the_frontend() {
        assert_eq!(CnReason::PROCESS_LIMIT.wire_token(), "lake_process_limit");
        assert_eq!(CnReason("private text").wire_token(), "cn_reason_unlisted");
    }

    #[test]
    fn an_unknown_class_number_is_kept() {
        assert_eq!(LakeClassKind::from_engine(2), LakeClassKind::Failed);
        assert_eq!(LakeClassKind::from_engine(200), LakeClassKind::Unknown(200));
    }
}
