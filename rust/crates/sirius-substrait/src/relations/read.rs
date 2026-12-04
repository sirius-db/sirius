//! Translation of Substrait local Parquet reads.

use super::*;
use crate::{expression::ComparisonPredicate, local_file::LocalFilePath, schema::ScanSchema};

/// Build a whole-file Parquet scan using the declared schema.
impl ConsumeRelation for p::ReadRel {
    fn common(&self) -> Option<&p::RelCommon> {
        self.common.as_ref()
    }

    fn consume_body(&self, consumer: &SubstraitConsumer, _depth: usize) -> Result<PlanNode, Error> {
        Error::require(
            self.projection.is_none() && self.advanced_extension.is_none(),
            "Read projection/extensions are unsupported",
        )?;
        let schema = self
            .base_schema
            .as_ref()
            .ok_or(Error::Unsupported("Read requires an explicit schema"))?;
        let schema = ScanSchema::try_from(schema)?;
        let Some(p::read_rel::ReadType::LocalFiles(files)) = &self.read_type else {
            return Err(Error::Unsupported("Only local_files reads are supported"));
        };
        let path = LocalFilePath::try_from(files)?;
        let scan = PlanNode::scan_parquet(path.as_ref(), &schema.to_native()?)?;
        // Only `filter` affects correctness. Substrait permits the reader to skip `best_effort_filter`.
        if let Some(predicate) = &self.filter {
            return ComparisonPredicate::parse(predicate, &consumer.functions)?.apply(scan);
        }
        Ok(scan)
    }
}
