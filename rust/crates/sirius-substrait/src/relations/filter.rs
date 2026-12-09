//! Translation of Substrait filter relations.

use super::*;
use crate::expression::ComparisonPredicate;

/// Translate the input before parsing the condition so input errors are reported first.
impl ConsumeRelation for p::FilterRel {
    fn common(&self) -> Option<&p::RelCommon> {
        self.common.as_ref()
    }

    fn consume_body(&self, traversal: &RelationTraversal<'_>) -> Result<PlanNode, Error> {
        Error::require(
            self.advanced_extension.is_none(),
            "Filter extensions are unsupported",
        )?;
        let relation = traversal.consume_input(
            self.input
                .as_ref()
                .ok_or(Error::Unsupported("Missing filter input"))?,
        )?;
        ComparisonPredicate::parse(
            self.condition
                .as_ref()
                .ok_or(Error::Unsupported("Missing filter condition"))?,
            traversal.functions,
        )?
        .apply(relation)
    }
}
