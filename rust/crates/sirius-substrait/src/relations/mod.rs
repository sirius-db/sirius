mod filter;
mod read;
mod root;

use crate::{Error, SubstraitConsumer};
use sirius_plan_builder::PlanNode;
use substrait::proto as p;

trait ConsumeRelation {
    fn common(&self) -> Option<&p::RelCommon>;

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

    fn consume_body(&self, consumer: &SubstraitConsumer, depth: usize) -> Result<PlanNode, Error>;
}

impl SubstraitConsumer {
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
