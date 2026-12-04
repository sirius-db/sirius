//! Relation dispatch and shared checks for supported operators.

mod filter;
mod read;
mod root;

use crate::{Error, SubstraitConsumer, extensions::FunctionRegistry};
use sirius_plan_builder::PlanNode;
use substrait::proto as p;

/// Translates a concrete Substrait relation into a Sirius plan node.
///
/// [`Self::consume`] checks metadata shared by all relations before calling
/// [`Self::consume_body`]. Implementations translate their inputs through
/// [`RelationTraversal::consume_input`] so each child receives the same checks.
trait ConsumeRelation {
    /// Borrow the optional metadata that controls hints, extensions, anchors and output mapping.
    fn common(&self) -> Option<&p::RelCommon>;

    /// Reject hints, extensions, anchors and output remapping before building the operator.
    fn consume(&self, traversal: &RelationTraversal<'_>) -> Result<PlanNode, Error> {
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
        self.consume_body(traversal)
    }

    /// Build this operator after the shared checks.
    fn consume_body(&self, traversal: &RelationTraversal<'_>) -> Result<PlanNode, Error>;
}

/// Context shared by operators along one path from the plan root.
struct RelationTraversal<'a> {
    /// Function anchors declared by the plan.
    functions: &'a FunctionRegistry,
    /// Number of additional relations allowed on this path.
    remaining: usize,
}

impl<'a> RelationTraversal<'a> {
    /// Start a traversal at the root's input.
    fn new(functions: &'a FunctionRegistry) -> Self {
        Self {
            functions,
            remaining: 64,
        }
    }

    /// Translate one input using its own remaining nesting budget.
    fn consume_input(&self, rel: &p::Rel) -> Result<PlanNode, Error> {
        let remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(Error::Unsupported("Relation nesting exceeds 64"))?;
        let child = Self { remaining, ..*self };
        match &rel.rel_type {
            Some(p::rel::RelType::Read(read)) => read.consume(&child),
            Some(p::rel::RelType::Filter(filter)) => filter.consume(&child),
            _ => Err(Error::Unsupported(
                "Only ReadRel and FilterRel are supported",
            )),
        }
    }
}
