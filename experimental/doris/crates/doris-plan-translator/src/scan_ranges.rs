//! The parquet files a fragment's `FILE_SCAN_NODE`s read, collected from the dispatch's scan
//! ranges and validated fail-closed.
//!
//! The FE assigns each scan node its ranges per fragment instance
//! (`TPipelineFragmentParams.local_params[i].per_node_scan_ranges[node_id]`), each range a
//! `TFileRangeDesc` with a path and a byte window, and the per-node scan parameters
//! (`file_scan_params[node_id]`: format, destination tuple, required slots) in the first
//! fragment of the batch. A `local()` TVF over parquet produces one range per file, or several
//! per file once the FE splits large files (`file_split_size_on_fe`).
//!
//! What is accepted, and why the rest is refused rather than approximated:
//! - exactly one fragment instance: the ranges of several instances would have to be merged,
//!   and a single Substrait plan runs the scan once (`parallel_pipeline_task_num=1`);
//! - parquet only, with every window of a file inside the file and no two overlapping.
//!   Windows that tile the whole file collapse to a whole-file read, so a backend that gets
//!   every split of a file (all a single backend ever gets) sends the same plan as if the FE
//!   had not split it. What is left becomes `LocalFiles` `start`/`length`. The engine assigns a
//!   row group to the range holding its first byte, while a Doris BE uses the row group's
//!   midpoint, so the two must never read different splits of one file;
//! - a file read by byte range is read by no other scan of the plan: the engine attributes a
//!   file's ranges to its only read (`src/planner/substrait_scan_ranges.cpp`) and fails the
//!   plan otherwise, which self-joins would hit;
//! - no splits delivered in batches (`TFileScanRange.split_source`, the FE's batch mode): the
//!   plan needs every range up front;
//! - no `columns_from_path` (hive partition columns synthesized from the path) and only file
//!   slots in `required_slots`: the read's schema is the destination tuple's columns by name.
//!
//! `TFileRangeDesc.target_split_size` is a hint for the BE to cut a range further and is
//! ignored.

use std::collections::{BTreeMap, HashMap, HashSet};

use doris_thrift::palo_internal_service::TPipelineFragmentParams;
use doris_thrift::plan_nodes::{TFileFormatType, TFileScanRangeParams};

use crate::error::{Result, TranslateError};

/// One parquet file, or one byte window of it, that a scan node reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScanFile {
    /// The file's path, as the FE sent it.
    pub path: String,
    /// `Some((start, length))` for part of the file, `None` for all of it. A range is never
    /// `(0, 0)`: that is how Substrait's `LocalFiles` encodes a whole-file read.
    pub range: Option<(u64, u64)>,
}

impl ScanFile {
    fn whole(path: String) -> Self {
        Self { path, range: None }
    }
}

/// One `TFileRangeDesc` window, as the FE sent it.
#[derive(Clone, Copy, Debug)]
struct Window {
    start: i64,
    /// `-1` reads to the end of the file.
    size: i64,
    /// `None` when the FE left it unset (`-1`).
    file_size: Option<i64>,
}

/// Parquet files per scan node, in range order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScanRanges {
    /// Files keyed by scan node id.
    files: BTreeMap<i32, Vec<ScanFile>>,
}

impl ScanRanges {
    /// Collects and validates the scan ranges of every scan node in the fragment.
    pub fn from_params(params: &TPipelineFragmentParams) -> Result<Self> {
        let instances = params.local_params.as_deref().unwrap_or_default();
        let Some(instance) = instances.first() else {
            return Ok(Self::default());
        };
        if instances.len() != 1 {
            return Err(TranslateError::malformed(format!(
                "fragment has {} instances; one Substrait plan can only run one",
                instances.len()
            )));
        }
        let mut files = BTreeMap::new();
        for (node_id, ranges) in &instance.per_node_scan_ranges {
            let node_id = *node_id;
            let shared_params = params
                .file_scan_params
                .as_ref()
                .and_then(|by_node| by_node.get(&node_id));
            if let Some(scan_params) = shared_params {
                validate_scan_params(node_id, scan_params)?;
            }
            // Every window of every file, the files in the order the ranges first name them.
            let mut windows: Vec<(String, Vec<Window>)> = Vec::new();
            let mut file_index: HashMap<String, usize> = HashMap::new();
            for range in ranges {
                let file_range = range
                    .scan_range
                    .ext_scan_range
                    .as_ref()
                    .and_then(|ext| ext.file_scan_range.as_ref())
                    .ok_or_else(|| unsupported(node_id, "scan range is not a file scan range"))?;
                if file_range.split_source.is_some() {
                    return Err(unsupported(
                        node_id,
                        "splits delivered in batches (batch mode) are not supported; the plan \
                         needs every range up front",
                    ));
                }
                // Older FEs ship the parameters inside every range instead of once per node.
                let range_params = file_range.params.as_ref().or(shared_params);
                if let Some(scan_params) = file_range.params.as_ref() {
                    validate_scan_params(node_id, scan_params)?;
                }
                for desc in file_range.ranges.iter().flatten() {
                    let format = desc
                        .format_type
                        .or(range_params.and_then(|p| p.format_type));
                    if format != Some(TFileFormatType::FORMAT_PARQUET) {
                        return Err(unsupported(node_id, "only parquet files are supported"));
                    }
                    if desc
                        .columns_from_path
                        .as_ref()
                        .is_some_and(|columns| !columns.is_empty())
                    {
                        return Err(unsupported(
                            node_id,
                            "columns synthesized from the file path are not supported",
                        ));
                    }
                    let path = desc.path.as_deref().filter(|path| !path.is_empty()).ok_or(
                        TranslateError::MissingField {
                            context: "TFileRangeDesc",
                            field: "path",
                        },
                    )?;
                    let window = Window {
                        start: desc.start_offset.unwrap_or(0),
                        size: desc.size.ok_or(TranslateError::MissingField {
                            context: "TFileRangeDesc",
                            field: "size",
                        })?,
                        file_size: desc.file_size.filter(|size| *size != -1),
                    };
                    match file_index.get(path) {
                        Some(&index) => windows[index].1.push(window),
                        None => {
                            file_index.insert(path.to_string(), windows.len());
                            windows.push((path.to_string(), vec![window]));
                        }
                    }
                }
            }
            let mut node_files = Vec::new();
            for (path, file_windows) in windows {
                resolve(node_id, path, &file_windows, &mut node_files)?;
            }
            files.insert(node_id, node_files);
        }
        refuse_ranged_files_read_twice(&files)?;
        Ok(Self { files })
    }

    /// Builds whole-file reads directly from paths (fixtures and tests).
    pub fn from_paths(paths: impl IntoIterator<Item = (i32, Vec<String>)>) -> Self {
        Self {
            files: paths
                .into_iter()
                .map(|(node_id, paths)| (node_id, paths.into_iter().map(ScanFile::whole).collect()))
                .collect(),
        }
    }

    /// Builds ranges directly from resolved files (tests).
    #[cfg(test)]
    pub(crate) fn from_files(files: impl IntoIterator<Item = (i32, Vec<ScanFile>)>) -> Self {
        Self {
            files: files.into_iter().collect(),
        }
    }

    /// The parquet files of a scan node; empty when the node has no ranges on this instance.
    pub fn for_node(&self, node_id: i32) -> &[ScanFile] {
        self.files
            .get(&node_id)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    /// Scan node ids that have ranges.
    pub fn node_ids(&self) -> impl Iterator<Item = i32> + '_ {
        self.files.keys().copied()
    }
}

fn unsupported(node_id: i32, reason: &'static str) -> TranslateError {
    TranslateError::UnsupportedScanRange { node_id, reason }
}

/// Turns one file's windows into the [`ScanFile`]s its scan reads.
///
/// Windows that tile the file collapse to a whole-file read and adjacent windows coalesce.
/// Overlapping windows are refused (they have no single meaning: either reader would claim
/// some row groups twice), and so are windows past the end of the file or files whose windows
/// disagree on its size. One window from 0 to the end (`size == -1`) needs no file size.
fn resolve(node_id: i32, path: String, windows: &[Window], out: &mut Vec<ScanFile>) -> Result<()> {
    if windows.len() == 1 && windows[0].start == 0 && windows[0].size == -1 {
        out.push(ScanFile::whole(path));
        return Ok(());
    }
    // Asked over every window before "do they agree", so a missing size is not reported as a
    // disagreement.
    let Some(file_size) = windows
        .first()
        .and_then(|window| window.file_size)
        .filter(|_| windows.iter().all(|window| window.file_size.is_some()))
    else {
        return Err(unsupported(
            node_id,
            "scan range is missing the parquet file size",
        ));
    };
    if windows
        .iter()
        .any(|window| window.file_size != Some(file_size))
    {
        return Err(unsupported(
            node_id,
            "scan ranges disagree on the parquet file size",
        ));
    }
    if file_size <= 0 {
        return Err(unsupported(
            node_id,
            "scan range reports an empty or negative parquet file size",
        ));
    }
    let file_size = file_size as u64;

    let mut intervals = Vec::with_capacity(windows.len());
    for window in windows {
        if window.start < 0 {
            return Err(unsupported(
                node_id,
                "scan range has a negative start offset",
            ));
        }
        let start = window.start as u64;
        let end = match window.size {
            -1 => file_size,
            size if size >= 0 => start.saturating_add(size as u64),
            _ => return Err(unsupported(node_id, "scan range has a negative size")),
        };
        if end > file_size {
            return Err(unsupported(
                node_id,
                "byte range extends past the end of the parquet file",
            ));
        }
        // An empty window (size 0, or -1 starting at the end) owns nothing.
        if start < end {
            intervals.push((start, end));
        }
    }
    intervals.sort_unstable();

    let mut coalesced: Vec<(u64, u64)> = Vec::new();
    for (start, end) in intervals {
        if let Some(last) = coalesced.last_mut() {
            if start < last.1 {
                return Err(unsupported(
                    node_id,
                    "byte ranges of one parquet file overlap",
                ));
            }
            if start == last.1 {
                last.1 = end;
                continue;
            }
        }
        coalesced.push((start, end));
    }
    // Refused per file, so it cannot quietly drop out of a scan that reads other files.
    if coalesced.is_empty() {
        return Err(unsupported(
            node_id,
            "every byte range of a parquet file is empty",
        ));
    }
    if coalesced == [(0, file_size)] {
        out.push(ScanFile::whole(path));
    } else {
        for (start, end) in coalesced {
            out.push(ScanFile {
                path: path.clone(),
                range: Some((start, end - start)),
            });
        }
    }
    Ok(())
}

/// Refuses a file read by byte range when another scan of the plan reads it as well. The
/// engine attributes a file's ranges to its only read and fails the plan otherwise
/// (`src/planner/substrait_scan_ranges.cpp`), so this reports it at translation instead. A
/// single backend never gets here: every split of a file collapses back to a whole-file read.
fn refuse_ranged_files_read_twice(files: &BTreeMap<i32, Vec<ScanFile>>) -> Result<()> {
    let mut reads: HashMap<&str, usize> = HashMap::new();
    for node_files in files.values() {
        let paths: HashSet<&str> = node_files.iter().map(|file| file.path.as_str()).collect();
        for path in paths {
            *reads.entry(path).or_default() += 1;
        }
    }
    for (node_id, node_files) in files {
        if node_files
            .iter()
            .any(|file| file.range.is_some() && reads[file.path.as_str()] > 1)
        {
            return Err(unsupported(
                *node_id,
                "a parquet file read by byte range is read by another scan of the plan too; \
                 the engine can only attribute ranges to a file's only read",
            ));
        }
    }
    Ok(())
}

/// Refuses scan parameters whose column mapping is not "destination slots by file column name".
fn validate_scan_params(node_id: i32, scan_params: &TFileScanRangeParams) -> Result<()> {
    if scan_params
        .format_type
        .is_some_and(|format| format != TFileFormatType::FORMAT_PARQUET)
    {
        return Err(unsupported(node_id, "only parquet files are supported"));
    }
    for slot in scan_params.required_slots.iter().flatten() {
        if slot.is_file_slot == Some(false) {
            return Err(unsupported(
                node_id,
                "required slot is not a file column (partition or virtual column)",
            ));
        }
    }
    if scan_params.pre_filter_exprs.is_some()
        || scan_params
            .pre_filter_exprs_list
            .as_ref()
            .is_some_and(|exprs| !exprs.is_empty())
    {
        return Err(unsupported(
            node_id,
            "pre-filter expressions on the source tuple are not supported",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use doris_thrift::palo_internal_service::{TPipelineInstanceParams, TScanRangeParams};
    use doris_thrift::plan_nodes::{
        TExternalScanRange, TFileRangeDesc, TFileScanRange, TFileScanSlotInfo, TScanRange,
        TSplitSource,
    };
    use doris_thrift::types::TUniqueId;

    use super::*;

    fn range(path: &str, start: i64, size: i64, file_size: i64) -> TFileRangeDesc {
        TFileRangeDesc {
            path: Some(path.to_string()),
            start_offset: Some(start),
            size: Some(size),
            file_size: Some(file_size),
            format_type: Some(TFileFormatType::FORMAT_PARQUET),
            ..Default::default()
        }
    }

    fn scan_range(file_range: TFileScanRange) -> TScanRangeParams {
        TScanRangeParams {
            scan_range: TScanRange {
                ext_scan_range: Some(TExternalScanRange {
                    file_scan_range: Some(file_range),
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    fn instance(per_node: Vec<(i32, Vec<TFileRangeDesc>)>) -> TPipelineInstanceParams {
        TPipelineInstanceParams {
            fragment_instance_id: TUniqueId::new(1, 1),
            per_node_scan_ranges: per_node
                .into_iter()
                .map(|(node_id, ranges)| {
                    (
                        node_id,
                        vec![scan_range(TFileScanRange {
                            ranges: Some(ranges),
                            ..Default::default()
                        })],
                    )
                })
                .collect(),
            ..Default::default()
        }
    }

    fn params(instances: Vec<TPipelineInstanceParams>) -> TPipelineFragmentParams {
        TPipelineFragmentParams {
            query_id: TUniqueId::new(1, 2),
            local_params: Some(instances),
            ..Default::default()
        }
    }

    fn files_of(ranges: Vec<TFileRangeDesc>) -> Result<Vec<ScanFile>> {
        ScanRanges::from_params(&params(vec![instance(vec![(0, ranges)])]))
            .map(|ranges| ranges.for_node(0).to_vec())
    }

    fn whole(path: &str) -> ScanFile {
        ScanFile::whole(path.to_string())
    }

    fn part(path: &str, start: u64, length: u64) -> ScanFile {
        ScanFile {
            path: path.to_string(),
            range: Some((start, length)),
        }
    }

    fn refusal(result: Result<Vec<ScanFile>>) -> &'static str {
        match result {
            Err(TranslateError::UnsupportedScanRange { node_id: 0, reason }) => reason,
            other => panic!("expected an unsupported scan range, got {other:?}"),
        }
    }

    #[test]
    fn collects_whole_file_parquet_ranges_per_node() {
        let params = params(vec![instance(vec![
            (
                0,
                vec![
                    range("/data/lineitem/part.0.parquet", 0, 100, 100),
                    range("/data/lineitem/part.1.parquet", 0, 7, 7),
                ],
            ),
            (2, vec![range("/data/orders.parquet", 0, 5, 5)]),
        ])]);
        let ranges = ScanRanges::from_params(&params).unwrap();
        assert_eq!(
            ranges.for_node(0),
            [
                whole("/data/lineitem/part.0.parquet"),
                whole("/data/lineitem/part.1.parquet")
            ]
        );
        assert_eq!(ranges.for_node(2), [whole("/data/orders.parquet")]);
        assert!(ranges.for_node(9).is_empty());
        assert_eq!(ranges.node_ids().collect::<Vec<_>>(), vec![0, 2]);
    }

    #[test]
    fn splits_that_tile_a_file_read_it_whole() {
        // Out of order, the last one "to end of file", spread over two scan ranges of the node.
        let mut params = params(vec![instance(vec![(
            0,
            vec![
                range("/f.parquet", 60, -1, 100),
                range("/g.parquet", 0, 9, 9),
                range("/f.parquet", 0, 25, 100),
            ],
        )])]);
        let instance = &mut params.local_params.as_mut().unwrap()[0];
        instance
            .per_node_scan_ranges
            .get_mut(&0)
            .unwrap()
            .push(scan_range(TFileScanRange {
                ranges: Some(vec![range("/f.parquet", 25, 35, 100)]),
                ..Default::default()
            }));
        let ranges = ScanRanges::from_params(&params).unwrap();
        assert_eq!(
            ranges.for_node(0),
            [whole("/f.parquet"), whole("/g.parquet")]
        );
    }

    #[test]
    fn partial_windows_coalesce_into_byte_ranges() {
        assert_eq!(
            files_of(vec![
                range("/f.parquet", 50, 10, 100),
                range("/f.parquet", 0, 10, 100),
                range("/f.parquet", 10, 20, 100),
                range("/f.parquet", 70, 0, 100),
            ])
            .unwrap(),
            [part("/f.parquet", 0, 30), part("/f.parquet", 50, 10)]
        );
        assert_eq!(
            files_of(vec![range("/f.parquet", 40, -1, 100)]).unwrap(),
            [part("/f.parquet", 40, 60)]
        );
    }

    #[test]
    fn a_whole_file_window_needs_no_file_size() {
        assert_eq!(
            files_of(vec![range("/f.parquet", 0, -1, -1)]).unwrap(),
            [whole("/f.parquet")]
        );
    }

    #[test]
    fn inconsistent_windows_are_refused() {
        assert!(
            refusal(files_of(vec![
                range("/f.parquet", 0, 60, 100),
                range("/f.parquet", 50, 50, 100),
            ]))
            .contains("overlap")
        );
        assert!(refusal(files_of(vec![range("/f.parquet", 50, 60, 100)])).contains("past the end"));
        assert!(refusal(files_of(vec![range("/f.parquet", 0, 50, -1)])).contains("file size"));
        assert!(
            refusal(files_of(vec![
                range("/f.parquet", 0, 50, 100),
                range("/f.parquet", 50, 50, 120),
            ]))
            .contains("disagree")
        );
        assert!(refusal(files_of(vec![range("/f.parquet", -5, 10, 100)])).contains("negative"));
        assert!(refusal(files_of(vec![range("/f.parquet", 0, -2, 100)])).contains("negative"));
        assert!(refusal(files_of(vec![range("/f.parquet", 10, 0, 100)])).contains("empty"));
        assert!(refusal(files_of(vec![range("/f.parquet", 0, 10, 0)])).contains("empty"));
        let mut no_size = range("/f.parquet", 0, 10, 10);
        no_size.size = None;
        assert!(matches!(
            files_of(vec![no_size]).unwrap_err(),
            TranslateError::MissingField { field: "size", .. }
        ));
    }

    #[test]
    fn batch_mode_splits_are_refused() {
        let mut params = params(vec![]);
        let mut batch = instance(vec![]);
        batch.per_node_scan_ranges.insert(
            0,
            vec![scan_range(TFileScanRange {
                split_source: Some(TSplitSource {
                    split_source_id: Some(7),
                    num_splits: Some(3),
                }),
                ..Default::default()
            })],
        );
        params.local_params = Some(vec![batch]);
        assert!(matches!(
            ScanRanges::from_params(&params).unwrap_err(),
            TranslateError::UnsupportedScanRange { node_id: 0, reason } if reason.contains("batch mode")
        ));
    }

    #[test]
    fn a_file_read_by_range_cannot_be_read_by_another_scan() {
        // A self-join over whole files is fine; with a byte range the engine could not tell
        // which read owns it.
        let self_join = params(vec![instance(vec![
            (0, vec![range("/f.parquet", 0, 100, 100)]),
            (1, vec![range("/f.parquet", 0, 100, 100)]),
        ])]);
        assert!(ScanRanges::from_params(&self_join).is_ok());
        let ranged = params(vec![instance(vec![
            (0, vec![range("/f.parquet", 0, 50, 100)]),
            (1, vec![range("/f.parquet", 0, 100, 100)]),
        ])]);
        assert!(matches!(
            ScanRanges::from_params(&ranged).unwrap_err(),
            TranslateError::UnsupportedScanRange { node_id: 0, reason } if reason.contains("another scan")
        ));
    }

    #[test]
    fn no_instances_means_no_ranges() {
        let params = params(vec![]);
        assert_eq!(
            ScanRanges::from_params(&params).unwrap(),
            ScanRanges::default()
        );
    }

    #[test]
    fn several_instances_are_rejected() {
        let params = params(vec![instance(vec![]), instance(vec![])]);
        assert!(matches!(
            ScanRanges::from_params(&params).unwrap_err(),
            TranslateError::MalformedPlan(_)
        ));
    }

    #[test]
    fn non_parquet_and_path_columns_are_rejected() {
        let mut csv = range("/f.csv", 0, 10, 10);
        csv.format_type = Some(TFileFormatType::FORMAT_CSV_PLAIN);
        assert!(refusal(files_of(vec![csv])).contains("parquet"));
        let mut partitioned = range("/dt=2024/f.parquet", 0, 10, 10);
        partitioned.columns_from_path = Some(vec!["2024".to_string()]);
        assert!(refusal(files_of(vec![partitioned])).contains("path"));
    }

    #[test]
    fn scan_params_must_map_file_columns_only() {
        let mut params = params(vec![instance(vec![(
            0,
            vec![range("/f.parquet", 0, 10, 10)],
        )])]);
        params.file_scan_params = Some(
            [(
                0,
                TFileScanRangeParams {
                    format_type: Some(TFileFormatType::FORMAT_PARQUET),
                    required_slots: Some(vec![TFileScanSlotInfo {
                        slot_id: Some(4),
                        is_file_slot: Some(false),
                        ..Default::default()
                    }]),
                    ..Default::default()
                },
            )]
            .into_iter()
            .collect(),
        );
        assert!(matches!(
            ScanRanges::from_params(&params).unwrap_err(),
            TranslateError::UnsupportedScanRange { reason, .. } if reason.contains("file column")
        ));
    }
}
