use super::*;
use sirius_plan_builder::Plan;

impl SubstraitConsumer {
    pub(crate) fn consume_root(&self, root: &p::RelRoot) -> Result<Plan, Error> {
        let relation = self.consume_relation(
            root.input
                .as_ref()
                .ok_or(Error::Unsupported("Missing root input"))?,
            0,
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
