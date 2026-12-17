//! Operator dispatch for StarRocks' preorder list of plan nodes.
mod scan;
mod select;

use sirius::PlanNode;
use starrocks_thrift::plan_nodes::{TPlanNode, TPlanNodeType};

use super::{FragmentConverter, Result, expression::ExpressionConverter};
use crate::error::{Result as TranslationResult, TranslateError};
use crate::row_layout::RowLayout;
use scan::FileScan;
use select::Select;

/// A native operator and the StarRocks column bindings visible to its parent.
pub(super) struct ConvertedRelation {
    pub(super) root: PlanNode,
    pub(super) layout: RowLayout,
    tuple_id: i32,
}

/// Concrete operators receive the input their arity requires. Both scan and SELECT
/// can carry row predicates, which must bind against the output of that operator.
trait ConvertOperator: Sized {
    const CHILDREN: i32;

    fn convert(self, node: &TPlanNode) -> Result<ConvertedRelation> {
        if node.num_children != Self::CHILDREN {
            return Err(TranslateError::malformed(format!(
                "invalid child count for {:?} at node {}",
                node.node_type, node.node_id
            ))
            .into());
        }
        self.build(node)
    }

    fn build(self, node: &TPlanNode) -> Result<ConvertedRelation>;
}

impl FragmentConverter<'_> {
    pub(super) fn convert_nodes(&self, nodes: &[TPlanNode]) -> Result<ConvertedRelation> {
        // Inspect ancestors first so an unsupported join is identified before its
        // second scan can be mistaken for a disconnected child.
        let (scan, filters) = nodes
            .split_last()
            .ok_or_else(|| TranslateError::malformed("empty plan"))?;
        for node in filters {
            match node.node_type {
                TPlanNodeType::SELECT_NODE => (),
                TPlanNodeType::FILE_SCAN_NODE => {
                    return Err(
                        TranslateError::malformed("unexpected input to FILE_SCAN_NODE").into(),
                    );
                }
                _ => return Err(unsupported(node, "unsupported native plan operator").into()),
            }
        }
        let mut relation = match scan.node_type {
            TPlanNodeType::FILE_SCAN_NODE => FileScan { fragment: self }.convert(scan)?,
            TPlanNodeType::SELECT_NODE => {
                return Err(TranslateError::malformed("SELECT requires exactly one input").into());
            }
            _ => return Err(unsupported(scan, "unsupported native plan operator").into()),
        };
        for node in filters.iter().rev() {
            relation = Select { input: relation }.convert(node)?;
        }
        Ok(relation)
    }
}

impl ConvertedRelation {
    /// Bind each conjunct to the most recent filter, including conjuncts attached directly to scans.
    fn apply_conjuncts(mut self, node: &TPlanNode) -> Result<Self> {
        self.check_filter_node(node)?;
        for conjunct in node.conjuncts.iter().flatten() {
            let predicate = ExpressionConverter::new(&self.root, &self.layout).convert(conjunct)?;
            self.root = self.root.filter(&predicate)?;
        }
        Ok(self)
    }

    fn check_filter_node(&self, node: &TPlanNode) -> TranslationResult<()> {
        if node.limit != -1 {
            return Err(unsupported(node, "row limit is unsupported"));
        }
        if node.row_tuples != [self.tuple_id] || node.nullable_tuples != [false] {
            return Err(unsupported(node, "expected the scan's row tuple"));
        }
        if node
            .common
            .as_ref()
            .and_then(|common| common.heavy_exprs.as_ref())
            .is_some_and(|exprs| !exprs.is_empty())
            || node
                .select_node
                .as_ref()
                .and_then(|select| select.common_slot_map.as_ref())
                .is_some_and(|slots| !slots.is_empty())
        {
            return Err(unsupported(node, "computed slots are unsupported"));
        }
        if node
            .filter_null_value_columns
            .as_ref()
            .is_some_and(|cols| !cols.is_empty())
            || node
                .probe_runtime_filters
                .as_ref()
                .is_some_and(|filters| !filters.is_empty())
        {
            return Err(unsupported(
                node,
                "null-column and runtime filters are unsupported",
            ));
        }
        Ok(())
    }
}

fn unsupported(node: &TPlanNode, reason: &'static str) -> TranslateError {
    TranslateError::UnsupportedPlanNode {
        node_id: node.node_id,
        node_type: node.node_type,
        reason,
    }
}
