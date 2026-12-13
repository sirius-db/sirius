//! What the host gives this compute node for scans of lake tables: where declared scans may
//! read, the epoch of the attempts this node works on, and the evidence of each attempt.
//!
//! The compute node selects the ticket of a dispatch on its own: the query id of the request
//! and the epoch the host chose. It asks the host's [`ReceiptSource`] for the receipt of that
//! ticket and hands both to the translation, which checks the receipt against the ticket and
//! against the fragment. Without a receipt a fragment that scans a lake table is refused.

use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

use starrocks_plan_translator::{AssignmentReceipt, HostConfig};
use starrocks_thrift::internal_service::TExecPlanFragmentParams;
use uuid::Uuid;

use crate::lake_submit::AttemptId;

/// The host's authority for the evidence of an attempt.
pub trait ReceiptSource: Send + Sync {
    /// The receipt of `attempt`, when the host has one. `params` is the request the ticket
    /// was selected for: a host may look at it to find its evidence, and the translation
    /// checks what it returns against the ticket and the fragment.
    fn receipt_for(
        &self,
        attempt: &AttemptId,
        params: &TExecPlanFragmentParams,
    ) -> Option<Arc<AssignmentReceipt>>;
}

/// A host that has no receipt for any attempt.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoReceipts;

impl ReceiptSource for NoReceipts {
    fn receipt_for(
        &self,
        _: &AttemptId,
        _: &TExecPlanFragmentParams,
    ) -> Option<Arc<AssignmentReceipt>> {
        None
    }
}

/// A directory that holds one manifest per attempt, as
/// [`AssignmentReceipt::from_manifest`] reads it. The file of an attempt is named by
/// [`ReceiptDirectory::manifest_name`]. A manifest is read when its attempt is dispatched, so
/// it has to be there before the frontend sends the fragment.
#[derive(Clone, Debug)]
pub struct ReceiptDirectory {
    directory: PathBuf,
}

impl ReceiptDirectory {
    pub fn new(directory: impl Into<PathBuf>) -> Self {
        Self {
            directory: directory.into(),
        }
    }

    /// The file name of the manifest of `attempt`: the query id as the frontend prints it,
    /// the epoch, and `.json` — `7c1d8d68-bbbe-11ec-af65-00163e1e238f-1.json`.
    pub fn manifest_name(attempt: &AttemptId) -> String {
        let query = Uuid::from_u64_pair(attempt.query_hi as u64, attempt.query_lo as u64);
        format!("{query}-{}.json", attempt.epoch)
    }
}

impl ReceiptSource for ReceiptDirectory {
    fn receipt_for(
        &self,
        attempt: &AttemptId,
        _params: &TExecPlanFragmentParams,
    ) -> Option<Arc<AssignmentReceipt>> {
        self.read(attempt)
    }
}

impl ReceiptDirectory {
    /// Reads the manifest of `attempt`.
    fn read(&self, attempt: &AttemptId) -> Option<Arc<AssignmentReceipt>> {
        let name = Self::manifest_name(attempt);
        let text = match std::fs::read_to_string(self.directory.join(&name)) {
            Ok(text) => text,
            // An attempt without a manifest has no receipt: that is not a fault to report.
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return None,
            Err(err) => {
                tracing::warn!(manifest = %name, error = %err.kind(), "a receipt manifest cannot be read");
                return None;
            }
        };
        match AssignmentReceipt::from_manifest(&text) {
            Ok(receipt) => Some(Arc::new(receipt)),
            // The error names a position in the manifest and repeats nothing of its content.
            Err(err) => {
                tracing::warn!(manifest = %name, error = %err, "a receipt manifest is refused");
                None
            }
        }
    }
}

/// What the host designates for scans of lake tables on this compute node.
#[derive(Clone)]
pub struct LakeHost {
    /// Where declared scans may read.
    pub config: HostConfig,
    /// The epoch of the attempts this compute node works on. With the query id of a request
    /// it is the ticket of the dispatch.
    pub epoch: u64,
    /// The evidence of the attempts. Without a source no attempt has a receipt.
    pub receipts: Option<Arc<dyn ReceiptSource>>,
}

impl fmt::Debug for LakeHost {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LakeHost")
            .field("config", &self.config)
            .field("epoch", &self.epoch)
            .field("receipts", &self.receipts.is_some())
            .finish()
    }
}

impl Default for LakeHost {
    /// No designated prefix, epoch 1 and no source of receipts: every scan of a lake table is
    /// refused.
    fn default() -> Self {
        Self {
            config: HostConfig::default(),
            epoch: 1,
            receipts: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_manifest_is_named_by_the_query_as_the_frontend_prints_it_and_the_epoch() {
        let attempt = AttemptId {
            query_hi: 0x7c1d_8d68_bbbe_11ec,
            query_lo: 0xaf65_0016_3e1e_238f_u64 as i64,
            epoch: 3,
        };
        assert_eq!(
            ReceiptDirectory::manifest_name(&attempt),
            "7c1d8d68-bbbe-11ec-af65-00163e1e238f-3.json"
        );
    }

    #[test]
    fn a_directory_gives_the_receipt_of_its_attempt_and_none_for_a_bad_manifest() {
        let directory = tempfile::tempdir().unwrap();
        let source = ReceiptDirectory::new(directory.path());
        let attempt = AttemptId {
            query_hi: 7,
            query_lo: 9,
            epoch: 1,
        };
        assert!(source.read(&attempt).is_none());
        let manifest = r#"{
            "attempt": {"query_hi": 7, "query_lo": 9, "epoch": 1},
            "producer": {"fe_build": "build", "catalog_kind": "file_table",
                         "incremental_scan_ranges": false,
                         "iceberg_identity_column_optimize": false},
            "members": [],
            "scans": []
        }"#;
        let path = directory
            .path()
            .join(ReceiptDirectory::manifest_name(&attempt));
        std::fs::write(&path, manifest).unwrap();
        let receipt = source.read(&attempt).unwrap();
        let read = receipt.attempt;
        assert_eq!((read.query_hi, read.query_lo, read.epoch), (7, 9, 1));
        // A manifest that is not one gives no receipt.
        std::fs::write(&path, "{\"attempt\": 1").unwrap();
        assert!(source.read(&attempt).is_none());
        // Another attempt of the query has a manifest of its own.
        let later = AttemptId {
            epoch: 2,
            ..attempt
        };
        assert!(source.read(&later).is_none());
    }
}
