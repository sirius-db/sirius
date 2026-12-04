//! Lookup of comparison functions declared by a Substrait plan.

use crate::{Error, SubstraitPlan};
use sirius_plan_builder::Comparison;
use std::collections::HashMap;
use substrait::proto as p;

/// Comparison functions resolved from this plan's extension declarations.
pub(crate) struct FunctionRegistry(HashMap<u32, Comparison>);

impl FunctionRegistry {
    /// Look up the comparison operator named by a scalar call's function anchor.
    pub(crate) fn resolve(&self, anchor: u32) -> Result<Comparison, Error> {
        self.0
            .get(&anchor)
            .copied()
            .ok_or(Error::Unsupported("Unknown comparison anchor"))
    }
}

/// Resolve function declarations against the plan's comparison extension URN.
impl TryFrom<&SubstraitPlan> for FunctionRegistry {
    type Error = Error;

    fn try_from(plan: &SubstraitPlan) -> Result<Self, Error> {
        let mut urns = HashMap::new();
        for urn in &plan.extension_urns {
            Error::require(
                urns.insert(urn.extension_urn_anchor, urn.urn.as_str())
                    .is_none(),
                "Duplicate extension URN anchor",
            )?;
        }
        let mut functions = HashMap::new();
        for extension in &plan.extensions {
            let Some(p::extensions::simple_extension_declaration::MappingType::ExtensionFunction(
                function,
            )) = &extension.mapping_type
            else {
                return Err(Error::Unsupported(
                    "Only comparison function extensions are supported",
                ));
            };
            Error::require(
                urns.get(&function.extension_urn_reference)
                    == Some(&"extension:io.substrait:functions_comparison"),
                "Unsupported function namespace",
            )?;
            let name = match function.name.split_once(':') {
                None => function.name.as_str(),
                Some((name, "i64_i64" | "any_any")) => name,
                Some(_) => return Err(Error::Unsupported("Unsupported comparison signature")),
            };
            let op = match name {
                "equal" => Comparison::Equal,
                "not_equal" => Comparison::NotEqual,
                "lt" => Comparison::Less,
                "lte" => Comparison::LessEqual,
                "gt" => Comparison::Greater,
                "gte" => Comparison::GreaterEqual,
                _ => return Err(Error::Unsupported("Unsupported comparison function")),
            };
            Error::require(
                functions.insert(function.function_anchor, op).is_none(),
                "Duplicate function anchor",
            )?;
        }
        Ok(Self(functions))
    }
}
