//! Conversion of Substrait read schemas into Sirius plan-builder fields.

use crate::Error;
use sirius_plan_builder::{DataType, Field, Schema};
use substrait::proto as p;

/// Fields of a required, flat Substrait struct of nullable default-variation i64s.
pub(crate) struct ScanSchema<'a>(Vec<Field<'a>>);

impl ScanSchema<'_> {
    /// Build the native schema, which checks and owns the field names.
    pub(crate) fn to_native(&self) -> Result<Schema, Error> {
        Ok(Schema::new(&self.0)?)
    }
}

impl<'a> TryFrom<&'a p::NamedStruct> for ScanSchema<'a> {
    type Error = Error;

    fn try_from(schema: &'a p::NamedStruct) -> Result<Self, Error> {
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
        Ok(Self(fields))
    }
}
