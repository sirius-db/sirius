use super::*;
use crate::{expression::ComparisonPredicate, local_file::LocalFilePath};
use sirius_plan_builder::{DataType, Field, Schema};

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
        let structure = schema
            .r#struct
            .as_ref()
            .ok_or(Error::Unsupported("Missing schema struct"))?;
        Error::require(
            structure.type_variation_reference == 0
                && structure.nullability == p::r#type::Nullability::Required as i32
                && structure.types.len() == schema.names.len(),
            "Unsupported schema variation or names",
        )?;
        let mut fields = Vec::new();
        for (name, ty) in schema.names.iter().zip(&structure.types) {
            let Some(p::r#type::Kind::I64(ty)) = &ty.kind else {
                return Err(Error::Unsupported(
                    "Only nullable i64 columns are supported",
                ));
            };
            Error::require(
                ty.type_variation_reference == 0
                    && ty.nullability == p::r#type::Nullability::Nullable as i32,
                "Only nullable default-variation i64 columns are supported",
            )?;
            fields.push(Field {
                name,
                data_type: DataType::Int64,
                nullable: true,
            });
        }
        let Some(p::read_rel::ReadType::LocalFiles(files)) = &self.read_type else {
            return Err(Error::Unsupported("Only local_files reads are supported"));
        };
        Error::require(
            files.items.len() == 1 && files.advanced_extension.is_none(),
            "Exactly one local file without extensions is supported",
        )?;
        let file = &files.items[0];
        Error::require(
            file.start == 0 && file.length == 0 && file.partition_index == 0,
            "Byte ranges and partitioned reads are unsupported",
        )?;
        use p::read_rel::local_files::file_or_files::{FileFormat, PathType};
        Error::require(
            matches!(file.file_format, Some(FileFormat::Parquet(_))),
            "Only Parquet is supported",
        )?;
        let Some(PathType::UriFile(uri)) = &file.path_type else {
            return Err(Error::Unsupported("Expected uri_file"));
        };
        let path = LocalFilePath::try_from(uri.as_str())?;
        let schema = Schema::new(&fields)?;
        let mut relation = PlanNode::scan_parquet(path.as_ref(), &schema)?;
        if let Some(predicate) = &self.filter {
            relation = ComparisonPredicate::parse(predicate, consumer)?.apply(relation)?;
        }
        // A best-effort filter is optional by definition; correctness depends only on filter.
        Ok(relation)
    }
}
