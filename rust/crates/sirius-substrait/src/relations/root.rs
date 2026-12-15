//! Translation of the root relation into a finished plan.

use super::*;
use sirius_plan_builder::Plan;

impl SubstraitConsumer {
    /// Finish the plan after checking that the root names match the input schema in order.
    pub(crate) fn consume_root(&self, root: &p::RelRoot) -> Result<Plan, Error> {
        let relation = RelationTraversal::new(&self.functions).consume_input(
            root.input
                .as_ref()
                .ok_or(Error::Unsupported("Missing root input"))?,
        )?;
        let schema = relation.schema();
        Error::require(
            root.names.len() == schema.field_count(),
            "Root names must match the scan schema",
        )?;
        for (index, name) in root.names.iter().enumerate() {
            Error::require(
                name == schema.field(index)?.name,
                "Root renaming is not supported; names must match the scan schema",
            )?;
        }
        Ok(Plan::from_root(&relation)?)
    }
}
