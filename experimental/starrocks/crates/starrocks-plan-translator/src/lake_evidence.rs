//! The host's configuration and the evidence of one attempt, on which the translation of an
//! `HDFS_SCAN_NODE` into a declared lake scan relies.
//!
//! The translator never derives evidence from the fragment it judges. The host or the
//! coordinator makes a receipt, or it is loaded from a manifest that was frozen before the run.
//! Every type here is plain public data, so a host can build a receipt directly.
//!
//! # The manifest
//!
//! [`AssignmentReceipt::from_manifest`] reads one JSON object with the fields of
//! [`AssignmentReceipt`] under their names. A field that is not known is an error. A field of
//! an `Option` type may be `null` or left out. A pair of numbers is an array of two, and an
//! address is a string. A variant without fields is its name in snake case: `"file_table"`,
//! `"root"`, `"position"`, `"null_when_absent"`, `"big_int"`. A [`ScanSource`] is an object
//! with the one key `"plain_files"` or `"iceberg"`:
//!
//! ```json
//! {
//!   "attempt": {"query_hi": 7, "query_lo": 9, "epoch": 1},
//!   "producer": {"fe_build": "8a8e18642450fba09149c8a3f149abefa043c2b7",
//!                "catalog_kind": "file_table",
//!                "incremental_scan_ranges": false,
//!                "iceberg_identity_column_optimize": false},
//!   "members": [{"instance": [7, 10], "address": "192.0.2.81:8060", "role": "root",
//!                "sends_to": null, "exchange_id": null, "required_services": ["brpc"]}],
//!   "scans": [{"node_id": 0, "instance": [7, 10], "complete_once": true,
//!              "ranges": [{"location": "s3://bucket/t/a.parquet", "offset": 0, "length": 436}],
//!              "source": {"plain_files": {
//!                "immutable": true,
//!                "inventory": [{"location": "s3://bucket/t/a.parquet", "size": 436,
//!                               "strong_etag": null}],
//!                "exact_names": ["id", "flag"]}}}]
//! }
//! ```

use std::net::SocketAddr;

use serde::{Deserialize, Serialize};

use crate::lake::LakeTypeKind;

/// The frontend build whose scan assignments this translation is qualified for: the StarRocks
/// commit the Thrift definitions of this workspace are generated from.
pub const QUALIFIED_FE_BUILD: &str = "8a8e18642450fba09149c8a3f149abefa043c2b7";

/// What the host designates for this compute node. It says nothing about a query.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostConfig {
    /// The `s3://` prefixes declared scans may read under.
    pub authorized_prefixes: Vec<String>,
}

/// One attempt of a query.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttemptKey {
    pub query_hi: i64,
    pub query_lo: i64,
    pub epoch: u64,
}

/// The evidence of one attempt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssignmentReceipt {
    pub attempt: AttemptKey,
    pub producer: ProducerEvidence,
    /// Every instance of the attempt.
    pub members: Vec<MemberEvidence>,
    /// Every scan of a lake table in the attempt, per instance.
    pub scans: Vec<ScanEvidence>,
}

/// The frontend that planned the attempt, and the settings that change what it sends.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProducerEvidence {
    /// The commit of the frontend's build.
    pub fe_build: String,
    pub catalog_kind: CatalogKind,
    /// Whether the frontend delivers scan ranges incrementally.
    pub incremental_scan_ranges: bool,
    /// Whether the frontend replaces identity partition columns by their partition values.
    pub iceberg_identity_column_optimize: bool,
}

/// The kind of catalog the scanned tables are in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CatalogKind {
    /// File external tables.
    FileTable,
    Iceberg,
}

/// One instance of the attempt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MemberEvidence {
    /// The fragment instance id, high and low half.
    pub instance: (i64, i64),
    /// The compute node the instance is assigned to.
    pub address: SocketAddr,
    pub role: MemberRole,
    /// The instance a sender sends its rows to.
    pub sends_to: Option<(i64, i64)>,
    /// The exchange of the receiver that a sender feeds.
    pub exchange_id: Option<i32>,
    /// The services of the compute node that the instance needs.
    pub required_services: Vec<String>,
}

/// What an instance does with its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemberRole {
    /// It holds the result sink of the query.
    Root,
    /// It sends its rows to another instance.
    Sender,
}

/// The assignment of one scan node to one instance.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScanEvidence {
    pub node_id: i32,
    /// The fragment instance id, high and low half.
    pub instance: (i64, i64),
    /// Whether `ranges` is the whole assignment of the instance, each range once.
    pub complete_once: bool,
    /// The host's exact assignment of raw ranges to the instance.
    pub ranges: Vec<RangeEvidence>,
    pub source: ScanSource,
}

/// One assigned range of a data file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RangeEvidence {
    pub location: String,
    pub offset: i64,
    pub length: i64,
}

/// What a scan reads, and what is known of it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ScanSource {
    /// A file external table.
    PlainFiles {
        /// Whether the files cannot change while the attempt runs.
        immutable: bool,
        /// Exactly the files that are assigned.
        inventory: Vec<FileEvidence>,
        /// The column names that are the exact, case-sensitive names in the files.
        exact_names: Vec<String>,
    },
    /// One snapshot of an Iceberg table.
    Iceberg {
        /// Whether the files cannot change while the attempt runs.
        immutable: bool,
        snapshot_id: i64,
        metadata_location: String,
        /// Exactly the data files that are assigned.
        inventory: Vec<FileEvidence>,
        /// The delete files that apply to them.
        sidecars: Vec<FileEvidence>,
        /// The kinds of delete the snapshot has for the assigned files.
        delete_kinds: Vec<DeleteKindEvidence>,
        /// Which delete file applies to which data file.
        edges: Vec<EdgeEvidence>,
        /// The current fields of the table's schema that the scan reads.
        fields: Vec<FieldEvidence>,
    },
}

/// One object. A strong entity tag makes its version enforceable.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileEvidence {
    pub location: String,
    pub size: u64,
    pub strong_etag: Option<String>,
}

/// A kind of delete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DeleteKindEvidence {
    Position,
    Equality,
    DeletionVector,
}

/// One delete file that applies to one data file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EdgeEvidence {
    pub data_file: String,
    pub sidecar: String,
    pub sidecar_size: u64,
    /// The key by which the delete file names the data file.
    pub target_key: String,
}

/// One field of an Iceberg schema.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldEvidence {
    pub field_id: i32,
    pub ty: LakeTypeKind,
    pub source: FieldSource,
}

/// Where the value of a field comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldSource {
    /// It is read from the files. A file without it fails the scan.
    Physical,
    /// For this attempt, table, field, type and the complete set of assigned files: whenever
    /// the field is absent from a file, its value is a typed NULL. No partition supplies it
    /// and it has no initial default that is not NULL. This does not say that the field is
    /// absent from every file: a value that is present is read.
    NullWhenAbsent,
    /// The value comes from elsewhere: a partition, a constant.
    External,
    Unknown,
}

impl AssignmentReceipt {
    /// Reads a receipt from its manifest. The error says where the manifest is wrong and
    /// repeats nothing of its content.
    pub fn from_manifest(json: &str) -> Result<Self, String> {
        serde_json::from_str(json).map_err(|err| {
            let kind = match err.classify() {
                serde_json::error::Category::Io => "cannot be read",
                serde_json::error::Category::Syntax => "is not JSON",
                serde_json::error::Category::Data => "has a wrong or missing value",
                serde_json::error::Category::Eof => "ends early",
            };
            format!(
                "the receipt manifest {kind} at line {}, column {}",
                err.line(),
                err.column()
            )
        })
    }

    /// Writes the receipt as a manifest that [`AssignmentReceipt::from_manifest`] reads.
    pub fn to_manifest(&self) -> String {
        serde_json::to_string_pretty(self).expect("a receipt holds only values JSON can represent")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn receipt() -> AssignmentReceipt {
        AssignmentReceipt {
            attempt: AttemptKey {
                query_hi: 117_738_666_484_529_917,
                query_lo: -6_669_763_041_159_617_625,
                epoch: 1,
            },
            producer: ProducerEvidence {
                fe_build: QUALIFIED_FE_BUILD.to_owned(),
                catalog_kind: CatalogKind::Iceberg,
                incremental_scan_ranges: false,
                iceberg_identity_column_optimize: false,
            },
            members: vec![MemberEvidence {
                instance: (7, -10),
                address: "192.0.2.81:8060".parse().unwrap(),
                role: MemberRole::Root,
                sends_to: None,
                exchange_id: None,
                required_services: vec!["brpc".to_owned()],
            }],
            scans: vec![ScanEvidence {
                node_id: 0,
                instance: (7, -10),
                complete_once: true,
                ranges: vec![RangeEvidence {
                    location: "s3://bucket/t/data/a.parquet".to_owned(),
                    offset: 4,
                    length: 100,
                }],
                source: ScanSource::Iceberg {
                    immutable: true,
                    snapshot_id: 7_126_270_503_378_544_383,
                    metadata_location: "s3://bucket/t/metadata/v2.json".to_owned(),
                    inventory: vec![FileEvidence {
                        location: "s3://bucket/t/data/a.parquet".to_owned(),
                        size: 104,
                        strong_etag: Some("\"tag\"".to_owned()),
                    }],
                    sidecars: vec![FileEvidence {
                        location: "s3://bucket/t/data/d.parquet".to_owned(),
                        size: 9,
                        strong_etag: None,
                    }],
                    delete_kinds: vec![DeleteKindEvidence::Position],
                    edges: vec![EdgeEvidence {
                        data_file: "s3://bucket/t/data/a.parquet".to_owned(),
                        sidecar: "s3://bucket/t/data/d.parquet".to_owned(),
                        sidecar_size: 9,
                        target_key: "s3://bucket/t/data/a.parquet".to_owned(),
                    }],
                    fields: vec![FieldEvidence {
                        field_id: 1,
                        ty: LakeTypeKind::BigInt,
                        source: FieldSource::NullWhenAbsent,
                    }],
                },
            }],
        }
    }

    #[test]
    fn a_manifest_reads_back_as_the_receipt_it_was_written_from() {
        let receipt = receipt();
        let manifest = receipt.to_manifest();
        for spelled in [
            "\"iceberg\"",
            "\"root\"",
            "\"position\"",
            "\"null_when_absent\"",
            "\"big_int\"",
            "\"192.0.2.81:8060\"",
            "-6669763041159617625",
        ] {
            assert!(manifest.contains(spelled), "{spelled} is not in {manifest}");
        }
        assert_eq!(AssignmentReceipt::from_manifest(&manifest), Ok(receipt));
    }

    #[test]
    fn the_documented_manifest_is_read() {
        let manifest = r#"{
          "attempt": {"query_hi": 7, "query_lo": 9, "epoch": 1},
          "producer": {"fe_build": "8a8e18642450fba09149c8a3f149abefa043c2b7",
                       "catalog_kind": "file_table",
                       "incremental_scan_ranges": false,
                       "iceberg_identity_column_optimize": false},
          "members": [{"instance": [7, 10], "address": "192.0.2.81:8060", "role": "root",
                       "sends_to": null, "exchange_id": null, "required_services": ["brpc"]}],
          "scans": [{"node_id": 0, "instance": [7, 10], "complete_once": true,
                     "ranges": [{"location": "s3://bucket/t/a.parquet", "offset": 0, "length": 436}],
                     "source": {"plain_files": {
                       "immutable": true,
                       "inventory": [{"location": "s3://bucket/t/a.parquet", "size": 436,
                                      "strong_etag": null}],
                       "exact_names": ["id", "flag"]}}}]
        }"#;
        let receipt = AssignmentReceipt::from_manifest(manifest).unwrap();
        assert_eq!(receipt.producer.catalog_kind, CatalogKind::FileTable);
        assert!(matches!(
            &receipt.scans[0].source,
            ScanSource::PlainFiles { immutable: true, inventory, exact_names }
                if inventory[0].size == 436 && exact_names.len() == 2
        ));
    }

    #[test]
    fn a_wrong_manifest_is_refused_without_repeating_it() {
        let manifest = receipt().to_manifest();
        let unknown_field = manifest.replacen("\"epoch\"", "\"private_sentinel\"", 1);
        let unknown_variant = manifest.replacen("\"root\"", "\"private_sentinel\"", 1);
        for wrong in [unknown_field.as_str(), unknown_variant.as_str(), "{", "[]"] {
            let err = AssignmentReceipt::from_manifest(wrong).unwrap_err();
            assert!(err.starts_with("the receipt manifest "), "{err}");
            assert!(!err.contains("private_sentinel"), "{err}");
        }
    }
}
