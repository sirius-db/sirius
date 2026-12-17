//! Local Parquet scan and its FE assignment.
use sirius::{Field, PlanNode, Schema};
use starrocks_thrift::exprs::TExprNodeType;
use starrocks_thrift::internal_service::TScanRangeParams;
use starrocks_thrift::plan_nodes::TPlanNode;

use super::super::NativeDescriptors;
use super::{ConvertOperator, ConvertedRelation, FragmentConverter, Result, unsupported};
use crate::error::{Result as TranslationResult, TranslateError};
use crate::row_layout::RowLayout;
use crate::scan_paths::{ScanFile, ScanFilePaths};

pub(super) struct FileScan<'a> {
    pub(super) fragment: &'a FragmentConverter<'a>,
}

impl ConvertOperator for FileScan<'_> {
    const CHILDREN: i32 = 0;

    fn build(self, scan: &TPlanNode) -> Result<ConvertedRelation> {
        let file = scan
            .file_scan_node
            .as_ref()
            .ok_or_else(|| TranslateError::malformed("missing FILE_SCAN_NODE payload"))?;
        if file.partition_exprs.as_ref().is_some_and(|v| !v.is_empty())
            || file.partition_infos.as_ref().is_some_and(|v| !v.is_empty())
        {
            return Err(unsupported(scan, "partitioned file scans are unsupported").into());
        }
        let tuple_id = file.tuple_id;
        let desc = &self.fragment.descriptors;
        let ids = desc.materialized_slot_ids(tuple_id)?;
        let fields = ids
            .iter()
            .map(|id| {
                let slot = desc.slot(tuple_id, *id)?;
                let (data_type, nullable) = slot
                    .slot_type
                    .ok_or_else(|| TranslateError::descriptor("missing scan column type"))?;
                Ok(Field {
                    name: &slot.col_name,
                    data_type,
                    nullable,
                })
            })
            .collect::<TranslationResult<Vec<_>>>()?;
        let schema = Schema::new(&fields)?;
        let assignment = FileAssignment {
            node_id: scan.node_id,
            desc,
            tuple: tuple_id,
            slot_ids: &ids,
        };
        let paths =
            ScanFilePaths::from_fragment_checked(self.fragment.params, desc, |id, ranges| {
                if id != scan.node_id && !ranges.is_empty() {
                    return Err(TranslateError::malformed(format!(
                        "unexpected scan assignment for node {id}"
                    )));
                }
                assignment.check(ranges)
            })?;
        let [ScanFile { path, range: None }] = paths.for_node(scan.node_id) else {
            return Err(unsupported(
                scan,
                "expected one complete local Parquet file; partial or multi-file scans are unsupported",
            )
            .into());
        };
        ConvertedRelation {
            root: PlanNode::scan_parquet(local_path(path)?, &schema)?,
            layout: RowLayout::from_tuples(desc, &[tuple_id])?,
            tuple_id,
        }
        .apply_conjuncts(scan)
    }
}

// ScanFilePaths already checks direct FILES_QUERY access, format, local authority,
// passthrough expressions, file size, overlaps and complete coverage. Verify that
// this particular scan also preserves the file column order and types.
struct FileAssignment<'a> {
    node_id: i32,
    desc: &'a NativeDescriptors,
    tuple: i32,
    slot_ids: &'a [i32],
}

impl FileAssignment<'_> {
    fn unsupported(&self, reason: &'static str) -> TranslateError {
        TranslateError::UnsupportedScanRange {
            node_id: self.node_id,
            reason,
        }
    }

    fn check(&self, ranges: &[TScanRangeParams]) -> TranslationResult<()> {
        for range in ranges.iter().filter(|range| range.empty != Some(true)) {
            let broker = range
                .scan_range
                .broker_scan_range
                .as_ref()
                .ok_or_else(|| self.unsupported("expected a FILES() broker scan range"))?;
            let mapping = &broker.params;
            if mapping.dest_tuple_id != self.tuple {
                return Err(TranslateError::malformed(
                    "file assignment targets a different tuple than its scan",
                ));
            }
            if mapping.src_slot_ids.len() != self.slot_ids.len()
                || broker.ranges.iter().any(|file| {
                    file.num_of_columns_from_file.is_some_and(|count| {
                        usize::try_from(count).ok() != Some(self.slot_ids.len())
                    })
                })
            {
                return Err(self.unsupported("file assignment must preserve the scan column count"));
            }
            for (dest, src) in self.slot_ids.iter().zip(&mapping.src_slot_ids) {
                let dest_slot = self.desc.slot(self.tuple, *dest)?;
                let src_slot = self.desc.slot(mapping.src_tuple_id, *src)?;
                let passthrough = mapping
                    .dest_sid_to_src_sid_without_trans
                    .as_ref()
                    .and_then(|slots| slots.get(dest));
                if let Some(exprs) = &mapping.expr_of_dest_slot {
                    let expr = exprs.get(dest).ok_or_else(|| {
                        self.unsupported("scan column requires a default or non-positional mapping")
                    })?;
                    let [node] = expr.nodes.as_slice() else {
                        if expr.nodes.is_empty() {
                            return Err(TranslateError::malformed("empty scan column expression"));
                        }
                        return Err(self.unsupported("computed scan column mapping"));
                    };
                    if node.node_type != TExprNodeType::SLOT_REF {
                        return Err(self.unsupported("computed scan column mapping"));
                    }
                    let bound = node
                        .slot_ref
                        .as_ref()
                        .filter(|_| node.num_children == 0)
                        .ok_or_else(|| {
                            TranslateError::malformed("invalid slot reference in scan mapping")
                        })?;
                    self.desc.slot(bound.tuple_id, bound.slot_id)?;
                    if passthrough.is_some_and(|id| {
                        *id != bound.slot_id || bound.tuple_id != mapping.src_tuple_id
                    }) {
                        return Err(TranslateError::malformed(
                            "scan passthrough mapping contradicts its slot expression",
                        ));
                    }
                    if bound.tuple_id != mapping.src_tuple_id || bound.slot_id != *src {
                        return Err(self.unsupported(
                            "scan column order differs from the assigned file slots",
                        ));
                    }
                }
                if let Some(id) = passthrough {
                    self.desc.slot(mapping.src_tuple_id, *id)?;
                    if id != src {
                        return Err(
                            self.unsupported("scan passthrough reorders the assigned file slots")
                        );
                    }
                }
                if dest_slot.col_name != src_slot.col_name
                    || dest_slot.slot_type.map(|v| v.0) != src_slot.slot_type.map(|v| v.0)
                {
                    return Err(self
                        .unsupported("scan column mapping changes the file column order or type"));
                }
            }
        }
        Ok(())
    }
}

/// Strip the validated local file scheme before passing native path bytes to libSirius.
fn local_path(path: &str) -> TranslationResult<&str> {
    if let Some((scheme, rest)) = path.split_once(':')
        && scheme.eq_ignore_ascii_case("file")
    {
        let path = match rest.strip_prefix("//") {
            Some(authority_and_path) => authority_and_path
                .find('/')
                .map(|i| &authority_and_path[i..]),
            None => Some(rest),
        };
        return path
            .filter(|p| p.starts_with('/'))
            .ok_or_else(|| TranslateError::malformed("file URI must have an absolute path"));
    }
    Ok(path)
}
