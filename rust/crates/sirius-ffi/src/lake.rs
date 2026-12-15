//! Declared lake scans: what a host declares on a [`Fragment`], and how a call reports the
//! outcome of a declared scan.
//!
//! A fragment declares the scans its plan reads, each under an id of its own choice, and its
//! plan reads scan `id` as the named table [`lake_scan_name`]`(id)`. The calls of this module
//! report a failure that the engine classified as a [`LakeOutcome`]: its class, its reason and
//! the phase in which it arose. Any other failure is the error the call without a status
//! returns.

use arrow_array::RecordBatchReader;
use arrow_array::ffi_stream::{FFI_ArrowArrayStream, RecordBatchStreamReader};
use cxx::{Exception, UniquePtr, let_cxx_string};
use std::pin::Pin;
use std::sync::Arc;

use crate::bridge::{self, ObjectStoreConfigArgs, RawLakeStatus};
use crate::{Fragment, SiriusError, SubstraitResult};

/// What kind of table a scan reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LakeProfile {
    ParquetFiles,
    Iceberg,
}

/// The type of a declared column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LakeType {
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
pub enum LakeMissing {
    Required,
    NullIfAbsent,
}

/// What the value of a [`LakeVersion`] is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LakeVersionKind {
    StrongEtag,
    ObjectVersionId,
}

/// The kind of a delete file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LakeDeleteKind {
    Position,
    Equality,
    DeletionVector,
}

/// What a declaration says about the deletes of a file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LakeVisibility {
    NotDeclared,
    ProvedEmpty,
    Listed,
}

// The numbers of the engine's enumerations, which the bridge carries. The reason table below is
// checked against the linked library by `lake_compiled_reasons`.
impl LakeProfile {
    fn wire(self) -> u8 {
        match self {
            Self::ParquetFiles => 0,
            Self::Iceberg => 1,
        }
    }
}

impl LakeType {
    fn wire(self) -> u8 {
        match self {
            Self::Boolean => 2,
            Self::TinyInt => 3,
            Self::SmallInt => 4,
            Self::Integer => 5,
            Self::BigInt => 6,
            Self::UTinyInt => 8,
            Self::USmallInt => 9,
            Self::UInteger => 10,
            Self::UBigInt => 11,
            Self::Float => 13,
            Self::Double => 14,
            Self::Varchar => 20,
        }
    }
}

impl LakeMissing {
    fn wire(self) -> u8 {
        match self {
            Self::Required => 0,
            Self::NullIfAbsent => 1,
        }
    }
}

impl LakeVersionKind {
    fn wire(self) -> u8 {
        match self {
            Self::StrongEtag => 0,
            Self::ObjectVersionId => 1,
        }
    }
}

impl LakeDeleteKind {
    fn wire(self) -> u8 {
        match self {
            Self::Position => 0,
            Self::Equality => 1,
            Self::DeletionVector => 2,
        }
    }
}

impl LakeVisibility {
    fn wire(self) -> u8 {
        match self {
            Self::NotDeclared => 0,
            Self::ProvedEmpty => 1,
            Self::Listed => 2,
        }
    }
}

/// One declared column. A field id is a positive number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeColumn {
    pub name: String,
    pub ty: LakeType,
    pub nullable: bool,
    pub field_id: Option<i32>,
    pub missing: LakeMissing,
}

/// The version of an object that a file declares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeVersion {
    pub kind: LakeVersionKind,
    pub value: String,
}

/// One delete file. A [`LakeFile`] names it by its index in [`LakeScan::delete_files`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeDeleteFile {
    pub kind: LakeDeleteKind,
    pub location: String,
    pub size: u64,
    pub version: Option<LakeVersion>,
}

/// One data file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeFile {
    pub location: String,
    /// The exact size of the object.
    pub size: u64,
    pub version: Option<LakeVersion>,
    /// Byte ranges as `(start, length)`. `None` is the whole file; `Some` of an empty list is
    /// refused.
    pub ranges: Option<Vec<(u64, u64)>>,
    /// Advisory.
    pub row_count: Option<u64>,
    /// The key a position delete names the file by, when it is not its location.
    pub delete_key: Option<String>,
    pub visibility: LakeVisibility,
    /// Indices into [`LakeScan::delete_files`].
    pub deletes: Vec<u32>,
}

/// One scan: what to read, never how to reach it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeScan {
    pub profile: LakeProfile,
    pub profile_version: u32,
    pub selector: String,
    pub label: String,
    pub columns: Vec<LakeColumn>,
    pub delete_files: Vec<LakeDeleteFile>,
    pub files: Vec<LakeFile>,
}

/// A file of a declaration as the engine normalized it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeFileShape {
    /// Sorted, with adjacent ranges merged.
    pub ranges: Option<Vec<(u64, u64)>>,
    pub deletes: Vec<u32>,
}

/// A declaration as the engine normalized it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeScanShape {
    /// In the order of the declaration.
    pub files: Vec<LakeFileShape>,
    /// The size of the declaration's canonical identity.
    pub identity_bytes: u64,
}

/// The class of an outcome, as the engine reported it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LakeClass {
    Invalid,
    Unsupported,
    Failed,
    Cancelled,
    /// A class this crate does not know, with its number.
    Unknown(u8),
}

/// The phase in which an outcome arose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LakePhase {
    Construction,
    Validation,
    Preparation,
    Execution,
    /// A phase this crate does not know, with its number.
    Unknown(u8),
}

/// The reason of an outcome, by its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LakeReason(pub u16);

/// The reasons this crate knows: number, name and class. A library that is newer than this
/// crate can report a reason that is not here; [`lake_compiled_reasons`] lists what the linked
/// library was compiled with.
pub const LAKE_KNOWN_REASONS: &[(u16, &str, LakeClass)] = &[
    (1, "lake_structural_limit", LakeClass::Invalid),
    (2, "lake_invalid_field", LakeClass::Invalid),
    (3, "lake_invalid_schema", LakeClass::Invalid),
    (4, "lake_invalid_range", LakeClass::Invalid),
    (5, "lake_duplicate_file", LakeClass::Invalid),
    (6, "lake_invalid_reference", LakeClass::Invalid),
    (7, "lake_invalid_visibility", LakeClass::Invalid),
    (8, "lake_request_version", LakeClass::Unsupported),
    (9, "lake_profile_version", LakeClass::Unsupported),
    (10, "lake_profile", LakeClass::Unsupported),
    (11, "lake_column_type", LakeClass::Unsupported),
    (12, "lake_missing_policy", LakeClass::Unsupported),
    (13, "lake_position_deletes", LakeClass::Unsupported),
    (
        14,
        "lake_range_with_positional_deletes",
        LakeClass::Unsupported,
    ),
    (15, "lake_equality_deletes", LakeClass::Unsupported),
    (16, "lake_deletion_vectors", LakeClass::Unsupported),
    (17, "lake_request_limit", LakeClass::Unsupported),
    (18, "lake_statement_limit", LakeClass::Unsupported),
    (19, "lake_allocation", LakeClass::Failed),
    (20, "lake_internal", LakeClass::Failed),
    (21, "lake_scan_undeclared", LakeClass::Invalid),
    (22, "lake_duplicate_scan", LakeClass::Invalid),
    (23, "lake_store_unconfigured", LakeClass::Unsupported),
    (24, "lake_location_scheme", LakeClass::Unsupported),
    (25, "lake_version_local", LakeClass::Unsupported),
    (26, "lake_missing_evidence", LakeClass::Unsupported),
    (27, "lake_object_size", LakeClass::Failed),
    (28, "lake_file_schema", LakeClass::Failed),
    (29, "lake_data_corrupt", LakeClass::Failed),
    (30, "lake_physical_encoding", LakeClass::Failed),
    (31, "lake_certificate_mismatch", LakeClass::Failed),
    (32, "lake_opened_identity", LakeClass::Failed),
    (33, "lake_executor", LakeClass::Failed),
    (34, "lake_prepared_statement", LakeClass::Unsupported),
    (35, "lake_location_out_of_scope", LakeClass::Unsupported),
    (36, "lake_location_unmatchable", LakeClass::Unsupported),
    (37, "lake_route_unavailable", LakeClass::Unsupported),
    (38, "lake_version_weak_validator", LakeClass::Unsupported),
    (39, "lake_version_id_unserved", LakeClass::Unsupported),
    (40, "lake_object_version", LakeClass::Failed),
    (41, "lake_object_changed", LakeClass::Failed),
    (42, "lake_credentials", LakeClass::Failed),
    (43, "lake_io", LakeClass::Failed),
    (44, "lake_cancelled", LakeClass::Cancelled),
    (45, "lake_disabled", LakeClass::Unsupported),
    (46, "lake_reserved_read", LakeClass::Invalid),
    (47, "lake_occurrence", LakeClass::Invalid),
    (48, "lake_call_order", LakeClass::Invalid),
    (49, "lake_namespace_collision", LakeClass::Failed),
    (50, "lake_commit", LakeClass::Failed),
    (51, "lake_export", LakeClass::Failed),
    (52, "lake_arrow_import", LakeClass::Failed),
    (53, "lake_arrow_drain", LakeClass::Failed),
    (54, "lake_runtime_unavailable", LakeClass::Failed),
    (55, "lake_position_budget", LakeClass::Unsupported),
    (56, "lake_reservation_denied", LakeClass::Failed),
    (57, "lake_position_file_format", LakeClass::Failed),
    (58, "lake_position_file_corrupt", LakeClass::Failed),
    (59, "lake_position_file_schema", LakeClass::Failed),
    (60, "lake_position_null_path", LakeClass::Failed),
    (61, "lake_position_null_pos", LakeClass::Failed),
    (62, "lake_position_negative", LakeClass::Failed),
    (63, "lake_position_bounds", LakeClass::Failed),
    (64, "lake_preparation_shape", LakeClass::Unsupported),
];

const LAKE_ARROW_IMPORT: LakeReason = LakeReason(52);
const LAKE_ARROW_DRAIN: LakeReason = LakeReason(53);

impl LakeClass {
    /// The number of the class, as the engine reported it.
    pub fn number(self) -> u8 {
        match self {
            Self::Invalid => 0,
            Self::Unsupported => 1,
            Self::Failed => 2,
            Self::Cancelled => 3,
            Self::Unknown(number) => number,
        }
    }

    fn from_wire(number: u8) -> Self {
        match number {
            0 => Self::Invalid,
            1 => Self::Unsupported,
            2 => Self::Failed,
            3 => Self::Cancelled,
            other => Self::Unknown(other),
        }
    }
}

impl LakePhase {
    /// The number of the phase, as the engine reported it.
    pub fn number(self) -> u8 {
        match self {
            Self::Construction => 1,
            Self::Validation => 2,
            Self::Preparation => 3,
            Self::Execution => 4,
            Self::Unknown(number) => number,
        }
    }

    fn from_wire(number: u8) -> Self {
        match number {
            1 => Self::Construction,
            2 => Self::Validation,
            3 => Self::Preparation,
            4 => Self::Execution,
            other => Self::Unknown(other),
        }
    }
}

impl LakeReason {
    fn known(self) -> Option<&'static (u16, &'static str, LakeClass)> {
        LAKE_KNOWN_REASONS.iter().find(|row| row.0 == self.0)
    }

    /// The name of the reason; `None` for a number this crate does not know.
    pub fn name(self) -> Option<&'static str> {
        self.known().map(|row| row.1)
    }

    /// The class this crate knows the reason to have; `None` for a number it does not know.
    /// The class of an outcome is the one the engine reported, never this one.
    pub fn known_class(self) -> Option<LakeClass> {
        self.known().map(|row| row.2)
    }
}

/// What the linked library was compiled with: number, name and the number of the class.
pub fn lake_compiled_reasons() -> Vec<(u16, String, u8)> {
    bridge::lake_compiled_reasons()
        .into_iter()
        .map(|row| (row.number, row.name, row.cls))
        .collect()
}

/// The version of the lake-scan ABI of the linked library.
pub fn lake_abi_version() -> u32 {
    bridge::lake_abi_version()
}

/// The version of the lake-scan ABI of the library that is loaded, or `None` when that library
/// has no lake-scan entry. The symbol is looked up when this is called, so a caller that uses
/// nothing else of the lake-scan interface also runs against a library that is older than it.
pub fn lake_abi_version_if_present() -> Option<u32> {
    #[cfg(target_os = "linux")]
    {
        use std::ffi::{c_char, c_void};
        unsafe extern "C" {
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }
        // SAFETY: a null handle is the default search order of glibc and musl, and the name is
        // a NUL-terminated string.
        let symbol = unsafe { dlsym(std::ptr::null_mut(), c"sirius_lake_abi_version_v1".as_ptr()) };
        if symbol.is_null() {
            return None;
        }
        // SAFETY: the library declares the symbol as `uint32_t sirius_lake_abi_version_v1()
        // noexcept` with C linkage.
        let probe: unsafe extern "C" fn() -> u32 = unsafe { std::mem::transmute(symbol) };
        // SAFETY: the function takes nothing and reads a constant.
        Some(unsafe { probe() })
    }
    #[cfg(not(target_os = "linux"))]
    {
        Some(lake_abi_version())
    }
}

/// The outcome of a declared scan: its class as the engine reported it, its reason and the
/// phase in which it arose. `detail` is for people and may be empty.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LakeOutcome {
    pub class: LakeClass,
    pub reason: LakeReason,
    pub phase: LakePhase,
    pub detail: String,
}

impl std::fmt::Display for LakeOutcome {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.reason.name() {
            Some(name) => write!(f, "{name}")?,
            None => write!(f, "lake reason {}", self.reason.0)?,
        }
        if !self.detail.is_empty() {
            write!(f, ": {}", self.detail)?;
        }
        Ok(())
    }
}

/// The error of a call that reports lake outcomes.
#[derive(Debug)]
pub enum LakeCallError {
    /// The engine classified the failure.
    Outcome(LakeOutcome),
    /// Any other failure: the error the call without a status returns.
    Other(SiriusError),
}

impl std::fmt::Display for LakeCallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Outcome(outcome) => write!(f, "lake scan: {outcome}"),
            Self::Other(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for LakeCallError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Outcome(_) => None,
            Self::Other(err) => Some(err),
        }
    }
}

/// The decoder of every call: the numbers are kept as they were reported.
pub(crate) fn decode(cls: u8, reason: u16, phase: u8, detail: String) -> LakeOutcome {
    LakeOutcome {
        class: LakeClass::from_wire(cls),
        reason: LakeReason(reason),
        phase: LakePhase::from_wire(phase),
        detail,
    }
}

/// What a call that took a status returned. An error of the engine has the reason's name as
/// its text when it has no detail.
fn finish<T>(result: Result<T, Exception>, status: RawLakeStatus) -> Result<T, LakeCallError> {
    match result {
        Ok(value) => Ok(value),
        Err(err) if status.present => {
            let mut detail = err.what().to_owned();
            if LakeReason(status.reason).name() == Some(detail.as_str()) {
                detail.clear();
            }
            Err(LakeCallError::Outcome(decode(
                status.cls,
                status.reason,
                status.phase,
                detail,
            )))
        }
        Err(err) => Err(LakeCallError::Other(SiriusError::Engine(err))),
    }
}

fn other(err: Exception) -> LakeCallError {
    LakeCallError::Other(SiriusError::Engine(err))
}

/// The name of the table a plan reads to consume declared scan `scan_id`. An id above
/// `i64::MAX` is refused: a plan cannot name it.
pub fn lake_scan_name(scan_id: u64) -> Result<String, LakeCallError> {
    let mut status = RawLakeStatus::default();
    let name = bridge::lake_scan_name_raw(scan_id, &mut status);
    Ok(finish(name, status)?.to_string_lossy().into_owned())
}

/// The object stores a host authorizes for the declared scans of its fragments: checked once,
/// immutable, shared.
pub struct ObjectStoreSet(UniquePtr<bridge::ObjectStoreSetHandle>);

// SAFETY: the handle owns a share of an immutable set. The C++ object has no thread affinity
// and nothing mutates it after it is made.
unsafe impl Send for ObjectStoreSet {}
// SAFETY: as above; every use of the set reads it.
unsafe impl Sync for ObjectStoreSet {}

impl ObjectStoreSet {
    /// Checks every configuration, without network access, and returns the set. Equal
    /// configurations of one prefix collapse; conflicting ones are refused. The error names
    /// the refused field, never its value.
    pub fn new(configs: &[ObjectStoreConfigArgs]) -> Result<Self, SiriusError> {
        bridge::make_object_store_set_handle(configs)
            .map(Self)
            .map_err(SiriusError::Engine)
    }

    /// As [`ObjectStoreSet::new`], and tells a configuration the factory refused from any
    /// other failure of the factory. It does not read the text of the error to do so.
    pub fn new_checked(configs: &[ObjectStoreConfigArgs]) -> Result<Self, StoreSetError> {
        let mut refused = false;
        bridge::make_object_store_set_handle_checked(configs, &mut refused)
            .map(Self)
            .map_err(|err| {
                if refused {
                    StoreSetError::Refused(SiriusError::Engine(err))
                } else {
                    StoreSetError::Failed(SiriusError::Engine(err))
                }
            })
    }

    /// Whether the two sets authorize the same stores with the same settings.
    pub fn same_stores(&self, other: &Self) -> bool {
        match (self.0.as_ref(), other.0.as_ref()) {
            (Some(a), Some(b)) => bridge::object_store_set_handles_equal(a, b),
            _ => false,
        }
    }
}

/// Why [`ObjectStoreSet::new_checked`] made no set.
#[derive(Debug)]
pub enum StoreSetError {
    /// A configuration was refused. The error names the field, never its value.
    Refused(SiriusError),
    /// The factory failed for a reason that is not a configuration.
    Failed(SiriusError),
}

impl std::fmt::Debug for ObjectStoreSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ObjectStoreSet(<redacted>)")
    }
}

/// Where the parts of a scan go: a fragment's scan, or a declaration that is never declared.
trait ScanSink {
    fn begin(&mut self, scan: &LakeScan, status: &mut RawLakeStatus) -> Result<(), Exception>;
    fn add_column(
        &mut self,
        column: &LakeColumn,
        status: &mut RawLakeStatus,
    ) -> Result<(), Exception>;
    fn add_delete_file(
        &mut self,
        file: &LakeDeleteFile,
        status: &mut RawLakeStatus,
    ) -> Result<u32, Exception>;
    fn add_file(
        &mut self,
        file: &LakeFile,
        starts: &[u64],
        lengths: &[u64],
        status: &mut RawLakeStatus,
    ) -> Result<(), Exception>;
    fn end(&mut self, status: &mut RawLakeStatus) -> Result<(), Exception>;
}

/// The parts of a version as the bridge carries them.
fn version_parts(version: &Option<LakeVersion>) -> (bool, u8, &str) {
    match version {
        Some(version) => (true, version.kind.wire(), version.value.as_str()),
        None => (false, 0, ""),
    }
}

struct FragmentScan<'a> {
    fragment: Pin<&'a mut bridge::Fragment>,
    scan_id: u64,
}

impl ScanSink for FragmentScan<'_> {
    fn begin(&mut self, scan: &LakeScan, status: &mut RawLakeStatus) -> Result<(), Exception> {
        bridge::fragment_scan_begin(
            self.fragment.as_mut(),
            self.scan_id,
            scan.profile.wire(),
            scan.profile_version,
            &scan.selector,
            &scan.label,
            status,
        )
    }

    fn add_column(
        &mut self,
        column: &LakeColumn,
        status: &mut RawLakeStatus,
    ) -> Result<(), Exception> {
        bridge::fragment_scan_add_column(
            self.fragment.as_mut(),
            self.scan_id,
            &column.name,
            column.ty.wire(),
            column.nullable,
            column.field_id.is_some(),
            column.field_id.unwrap_or(0),
            column.missing.wire(),
            status,
        )
    }

    fn add_delete_file(
        &mut self,
        file: &LakeDeleteFile,
        status: &mut RawLakeStatus,
    ) -> Result<u32, Exception> {
        let (has_version, version_kind, version) = version_parts(&file.version);
        bridge::fragment_scan_add_delete_file(
            self.fragment.as_mut(),
            self.scan_id,
            file.kind.wire(),
            &file.location,
            file.size,
            has_version,
            version_kind,
            version,
            status,
        )
    }

    fn add_file(
        &mut self,
        file: &LakeFile,
        starts: &[u64],
        lengths: &[u64],
        status: &mut RawLakeStatus,
    ) -> Result<(), Exception> {
        let (has_version, version_kind, version) = version_parts(&file.version);
        bridge::fragment_scan_add_file(
            self.fragment.as_mut(),
            self.scan_id,
            &file.location,
            file.size,
            has_version,
            version_kind,
            version,
            file.ranges.is_some(),
            starts,
            lengths,
            file.row_count.is_some(),
            file.row_count.unwrap_or(0),
            file.delete_key.as_deref().unwrap_or(""),
            file.visibility.wire(),
            &file.deletes,
            status,
        )
    }

    fn end(&mut self, status: &mut RawLakeStatus) -> Result<(), Exception> {
        bridge::fragment_scan_end(self.fragment.as_mut(), self.scan_id, status)
    }
}

struct DraftScan<'a>(Pin<&'a mut bridge::LakeScanDraft>);

impl ScanSink for DraftScan<'_> {
    fn begin(&mut self, scan: &LakeScan, status: &mut RawLakeStatus) -> Result<(), Exception> {
        bridge::draft_begin(
            self.0.as_mut(),
            scan.profile.wire(),
            scan.profile_version,
            &scan.selector,
            &scan.label,
            status,
        )
    }

    fn add_column(
        &mut self,
        column: &LakeColumn,
        status: &mut RawLakeStatus,
    ) -> Result<(), Exception> {
        bridge::draft_add_column(
            self.0.as_mut(),
            &column.name,
            column.ty.wire(),
            column.nullable,
            column.field_id.is_some(),
            column.field_id.unwrap_or(0),
            column.missing.wire(),
            status,
        )
    }

    fn add_delete_file(
        &mut self,
        file: &LakeDeleteFile,
        status: &mut RawLakeStatus,
    ) -> Result<u32, Exception> {
        let (has_version, version_kind, version) = version_parts(&file.version);
        bridge::draft_add_delete_file(
            self.0.as_mut(),
            file.kind.wire(),
            &file.location,
            file.size,
            has_version,
            version_kind,
            version,
            status,
        )
    }

    fn add_file(
        &mut self,
        file: &LakeFile,
        starts: &[u64],
        lengths: &[u64],
        status: &mut RawLakeStatus,
    ) -> Result<(), Exception> {
        let (has_version, version_kind, version) = version_parts(&file.version);
        bridge::draft_add_file(
            self.0.as_mut(),
            &file.location,
            file.size,
            has_version,
            version_kind,
            version,
            file.ranges.is_some(),
            starts,
            lengths,
            file.row_count.is_some(),
            file.row_count.unwrap_or(0),
            file.delete_key.as_deref().unwrap_or(""),
            file.visibility.wire(),
            &file.deletes,
            status,
        )
    }

    fn end(&mut self, status: &mut RawLakeStatus) -> Result<(), Exception> {
        bridge::draft_end(self.0.as_mut(), status)
    }
}

/// Gives a scan to a sink, part by part, and stops at the first part that is refused. The
/// delete files go before the files that refer to them.
fn feed(sink: &mut impl ScanSink, scan: &LakeScan) -> Result<(), LakeCallError> {
    let mut status = RawLakeStatus::default();
    let begun = sink.begin(scan, &mut status);
    finish(begun, status)?;
    for column in &scan.columns {
        let added = sink.add_column(column, &mut status);
        finish(added, status)?;
    }
    for file in &scan.delete_files {
        let added = sink.add_delete_file(file, &mut status);
        finish(added, status)?;
    }
    for (index, file) in scan.files.iter().enumerate() {
        // The engine takes the ranges as two lists, which the wrapper has to make. Everything
        // the engine checks of the file on the caller's memory is checked first, on the pairs
        // as they are: nothing of a file that is refused for it is copied.
        let (has_version, version_kind, version) = version_parts(&file.version);
        let admitted = bridge::lake_check_file(
            index,
            &file.location,
            file.size,
            has_version,
            version_kind,
            version,
            file.ranges.is_some(),
            file.ranges.as_ref().map_or(0, Vec::len),
            file.delete_key.as_deref().unwrap_or(""),
            file.visibility.wire(),
            file.deletes.len(),
            &mut status,
        );
        finish(admitted, status)?;
        let mut previous: Option<(u64, u64)> = None;
        for &(start, length) in file.ranges.iter().flatten() {
            let (previous_start, previous_end) = previous.unwrap_or((0, 0));
            let checked = bridge::lake_check_file_range(
                file.size,
                start,
                length,
                previous.is_some(),
                previous_start,
                previous_end,
                &mut status,
            );
            finish(checked, status)?;
            // The check refused a range whose end is beyond the largest offset.
            previous = Some((start, start + length));
        }
        let (starts, lengths): (Vec<u64>, Vec<u64>) = file.ranges.iter().flatten().copied().unzip();
        let added = sink.add_file(file, &starts, &lengths, &mut status);
        finish(added, status)?;
    }
    let ended = sink.end(&mut status);
    finish(ended, status)
}

/// What the engine normalizes `scan` to: built by the constructor that
/// [`Fragment::declare_scan`] uses, and never declared. It checks construction only; whether
/// an engine reads the scan is decided when a fragment that declares it is built.
pub fn lake_scan_shape(scan: &LakeScan) -> Result<LakeScanShape, LakeCallError> {
    let mut draft = bridge::make_lake_scan_draft().map_err(other)?;
    feed(&mut DraftScan(draft.pin_mut()), scan)?;
    let draft = draft
        .as_ref()
        .expect("make_lake_scan_draft returns a draft");
    let count = draft.file_count().map_err(other)?;
    let mut files = Vec::with_capacity(count);
    for file in 0..count {
        let ranges = if draft.file_ranged(file).map_err(other)? {
            let ranges = draft.file_range_count(file).map_err(other)?;
            let mut list = Vec::with_capacity(ranges);
            for range in 0..ranges {
                list.push((
                    draft.file_range_start(file, range).map_err(other)?,
                    draft.file_range_length(file, range).map_err(other)?,
                ));
            }
            Some(list)
        } else {
            None
        };
        files.push(LakeFileShape {
            ranges,
            deletes: bridge::draft_file_delete_refs(draft, file).map_err(other)?,
        });
    }
    Ok(LakeScanShape {
        files,
        identity_bytes: draft.identity_bytes().map_err(other)?,
    })
}

#[cfg(feature = "testing")]
fn injected(flag: &std::sync::atomic::AtomicBool) -> bool {
    flag.swap(false, std::sync::atomic::Ordering::SeqCst)
}

/// A failure at a boundary of this wrapper, which the engine does not see.
fn wrapper_failure(reason: LakeReason, detail: &str) -> LakeCallError {
    LakeCallError::Outcome(LakeOutcome {
        class: LakeClass::Failed,
        reason,
        phase: LakePhase::Execution,
        detail: detail.to_owned(),
    })
}

impl Fragment {
    /// Declares scan `scan_id` of this fragment: the plan reads it as the named table
    /// [`lake_scan_name`]`(scan_id)`, exactly once. Before `build_typed`, once per id. While
    /// the engine's `lake_scan.enabled` is off the call fails as `lake_disabled`.
    ///
    /// After a refusal nothing of the scan can be built: declare it on a new fragment.
    pub fn declare_scan(&mut self, scan_id: u64, scan: &LakeScan) -> Result<(), LakeCallError> {
        let _engine = self.engine.lock();
        feed(
            &mut FragmentScan {
                fragment: self.inner.0.pin_mut(),
                scan_id,
            },
            scan,
        )?;
        self.declared_scans = true;
        Ok(())
    }

    /// Designates the stores of the declared scans' `s3://` locations for the next build. At
    /// most once per build attempt: an attempt takes the set, and a failed one keeps nothing
    /// of it. The object stores published on the context never serve a declared scan.
    pub fn bind_object_stores(&mut self, set: &ObjectStoreSet) -> Result<(), LakeCallError> {
        let handle = set.0.as_ref().expect("an ObjectStoreSet holds a set");
        let mut status = RawLakeStatus::default();
        let _engine = self.engine.lock();
        let bound =
            bridge::fragment_bind_object_stores(self.inner.0.pin_mut(), handle, &mut status);
        finish(bound, status)
    }

    /// As [`Fragment::build`], reporting a lake outcome. A failed build leaves the fragment
    /// unbuilt and its complete declarations declared, so it may be called again.
    pub fn build_typed(&mut self, substrait_plan: &[u8]) -> Result<(), LakeCallError> {
        let_cxx_string!(plan = substrait_plan);
        let mut status = RawLakeStatus::default();
        let _engine = self.engine.lock();
        let built = bridge::fragment_build_typed(self.inner.0.pin_mut(), &plan, &mut status);
        finish(built, status)
    }

    /// Prepares what the declared scans need before they run. Nothing of this version needs
    /// it: a built fragment may run without it, and the call starts nothing.
    pub fn prepare(&mut self) -> Result<(), LakeCallError> {
        let mut status = RawLakeStatus::default();
        let _engine = self.engine.lock();
        let prepared = bridge::fragment_prepare(self.inner.0.pin_mut(), &mut status);
        finish(prepared, status)
    }

    /// As [`Fragment::run`], reporting a lake outcome. A run that was not entered fails as
    /// `lake_call_order` and leaves the fragment runnable. A run that failed, or whose commit
    /// failed, ends the fragment: every later call that would expose its rows fails with the
    /// cause of that failure.
    pub fn run_typed(&mut self) -> Result<(), LakeCallError> {
        let mut status = RawLakeStatus::default();
        let _engine = self.engine.lock();
        let ran = bridge::fragment_run_typed(self.inner.0.pin_mut(), &mut status);
        finish(ran, status)
    }

    /// As [`Fragment::relay_from`], reporting a lake outcome: a source that failed gives the
    /// cause of its failure.
    pub fn relay_from_typed(
        &mut self,
        source: &mut Fragment,
        source_stream_id: u64,
        input_stream_id: u64,
        sender_id: u32,
    ) -> Result<usize, LakeCallError> {
        if !Arc::ptr_eq(&self.engine, &source.engine) {
            return Err(LakeCallError::Other(SiriusError::InvalidInput(
                "relay_from: the source fragment belongs to another context".to_owned(),
            )));
        }
        let mut status = RawLakeStatus::default();
        let _engine = self.engine.lock();
        let moved = bridge::fragment_relay_from_typed(
            self.inner.0.pin_mut(),
            source.inner.0.pin_mut(),
            source_stream_id,
            input_stream_id,
            sender_id,
            &mut status,
        );
        finish(moved, status)
    }

    /// As [`Fragment::result_to_arrow`], reporting a lake outcome. For a fragment that declares
    /// scans, a failure of this wrapper to import or to drain the Arrow stream is the outcome
    /// `lake_arrow_import` or `lake_arrow_drain`; for any other fragment it is the error
    /// `result_to_arrow` returns.
    pub fn result_to_arrow_typed(&mut self) -> Result<SubstraitResult, LakeCallError> {
        let mut stream = FFI_ArrowArrayStream::empty();
        let out_stream_addr = std::ptr::addr_of_mut!(stream) as usize;
        let mut status = RawLakeStatus::default();
        let _engine = self.engine.lock();
        // SAFETY: `out_stream_addr` is the address of `stream`, a live, writable
        // `FFI_ArrowArrayStream` owned by this stack frame for the call's duration.
        let exported = unsafe {
            bridge::fragment_result_to_arrow_typed(
                self.inner.0.pin_mut(),
                out_stream_addr,
                &mut status,
            )
        };
        finish(exported, status)?;
        let lake = self.declared_scans;
        let import_failed = |err: arrow_schema::ArrowError| {
            if lake {
                wrapper_failure(
                    LAKE_ARROW_IMPORT,
                    "the Arrow stream of the result could not be imported",
                )
            } else {
                LakeCallError::Other(SiriusError::Arrow(err))
            }
        };
        let drain_failed = |err: arrow_schema::ArrowError| {
            if lake {
                wrapper_failure(
                    LAKE_ARROW_DRAIN,
                    "the Arrow stream of the result could not be drained",
                )
            } else {
                LakeCallError::Other(SiriusError::Arrow(err))
            }
        };
        #[cfg(feature = "testing")]
        if injected(&crate::testing::FAIL_ARROW_IMPORT) {
            return Err(import_failed(arrow_schema::ArrowError::CDataInterface(
                "injected".to_owned(),
            )));
        }
        // Drained under the engine's lock: the conversion dereferences the context.
        let reader = RecordBatchStreamReader::try_new(stream).map_err(import_failed)?;
        let schema = reader.schema();
        #[cfg(feature = "testing")]
        if injected(&crate::testing::FAIL_ARROW_DRAIN) {
            return Err(drain_failed(arrow_schema::ArrowError::CDataInterface(
                "injected".to_owned(),
            )));
        }
        let batches = reader
            .collect::<Result<Vec<_>, _>>()
            .map_err(drain_failed)?;
        Ok(SubstraitResult { schema, batches })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reasons_of_the_wrapper_have_their_names() {
        assert_eq!(LAKE_ARROW_IMPORT.name(), Some("lake_arrow_import"));
        assert_eq!(LAKE_ARROW_DRAIN.name(), Some("lake_arrow_drain"));
        assert_eq!(LAKE_ARROW_IMPORT.known_class(), Some(LakeClass::Failed));
    }

    #[test]
    fn known_reasons_are_numbered_from_one_without_a_gap() {
        for (index, row) in LAKE_KNOWN_REASONS.iter().enumerate() {
            assert_eq!(usize::from(row.0), index + 1);
        }
    }
}
