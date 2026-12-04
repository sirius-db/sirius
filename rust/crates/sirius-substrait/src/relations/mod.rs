//! Relation dispatch and shared checks for supported operators.

mod filter;
mod read;
mod root;

use crate::{Error, SubstraitConsumer};
use sirius_plan_builder::PlanNode;
use substrait::proto as p;

/// Translates a concrete Substrait relation into a Sirius plan node.
///
/// [`Self::consume`] checks metadata shared by all relations before calling
/// [`Self::consume_body`]. Implementations translate their inputs through
/// [`SubstraitConsumer::consume_relation`] so each child receives the same checks.
trait ConsumeRelation {
    /// Borrow the optional metadata that controls hints, extensions, anchors and output mapping.
    fn common(&self) -> Option<&p::RelCommon>;

    /// Reject hints, extensions, anchors and output remapping before building the operator.
    fn consume(&self, consumer: &SubstraitConsumer, depth: usize) -> Result<PlanNode, Error> {
        if let Some(common) = self.common() {
            Error::require(
                common.hint.is_none()
                    && common.advanced_extension.is_none()
                    && common.rel_anchor.is_none(),
                "Relation hints, extensions and anchors are unsupported",
            )?;
            Error::require(
                matches!(
                    common.emit_kind,
                    None | Some(p::rel_common::EmitKind::Direct(_))
                ),
                "Emit remapping is unsupported",
            )?;
        }
        self.consume_body(consumer, depth)
    }

    /// Build this operator after the shared checks. Pass `depth + 1` when translating a child.
    fn consume_body(&self, consumer: &SubstraitConsumer, depth: usize) -> Result<PlanNode, Error>;
}

impl SubstraitConsumer {
    /// Dispatch a read or filter after checking the nesting limit. The root input has depth zero.
    pub(crate) fn consume_relation(&self, rel: &p::Rel, depth: usize) -> Result<PlanNode, Error> {
        Error::require(depth < 64, "Relation nesting exceeds 64")?;
        match &rel.rel_type {
            Some(p::rel::RelType::Read(read)) => read.consume(self, depth),
            Some(p::rel::RelType::Filter(filter)) => filter.consume(self, depth),
            _ => Err(Error::Unsupported(
                "Only ReadRel and FilterRel are supported",
            )),
        }
    }
}
