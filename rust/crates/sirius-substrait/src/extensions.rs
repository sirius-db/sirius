//! Lookup of comparison functions declared by a Substrait plan.

use crate::{Error, SubstraitPlan};
use sirius_plan_builder::Comparison;
use std::collections::HashMap;
use substrait::proto as p;

use p::extensions::simple_extension_declaration::{ExtensionFunction, MappingType};

/// Function and namespace declarations indexed by their plan-local anchors.
pub(crate) struct FunctionRegistry {
    /// Namespace URNs keyed by extension URN anchor.
    urns: HashMap<u32, String>,
    /// Function declarations keyed by function anchor.
    functions: HashMap<u32, ExtensionFunction>,
}

impl FunctionRegistry {
    /// Resolve a scalar call when its predicate is translated.
    pub(crate) fn resolve(&self, anchor: u32) -> Result<Comparison, Error> {
        let function = self
            .functions
            .get(&anchor)
            .ok_or(Error::Unsupported("Unknown comparison anchor"))?;
        Error::require(
            self.urns
                .get(&function.extension_urn_reference)
                .map(String::as_str)
                == Some("extension:io.substrait:functions_comparison"),
            "Unsupported function namespace",
        )?;
        let name = match function.name.split_once(':') {
            None => function.name.as_str(),
            Some((name, "i64_i64" | "any_any")) => name,
            Some(_) => return Err(Error::Unsupported("Unsupported comparison signature")),
        };
        match name {
            "equal" => Ok(Comparison::Equal),
            "not_equal" => Ok(Comparison::NotEqual),
            "lt" => Ok(Comparison::Less),
            "lte" => Ok(Comparison::LessEqual),
            "gt" => Ok(Comparison::Greater),
            "gte" => Ok(Comparison::GreaterEqual),
            _ => Err(Error::Unsupported("Unsupported comparison function")),
        }
    }
}

/// Index declarations up front so duplicate anchors are rejected even if unused.
impl TryFrom<&SubstraitPlan> for FunctionRegistry {
    type Error = Error;

    fn try_from(plan: &SubstraitPlan) -> Result<Self, Error> {
        let mut urns = HashMap::new();
        for urn in &plan.extension_urns {
            Error::require(
                urns.insert(urn.extension_urn_anchor, urn.urn.clone())
                    .is_none(),
                "Duplicate extension URN anchor",
            )?;
        }
        let mut functions = HashMap::new();
        for extension in &plan.extensions {
            let Some(MappingType::ExtensionFunction(function)) = &extension.mapping_type else {
                return Err(Error::Unsupported(
                    "Only comparison function extensions are supported",
                ));
            };
            Error::require(
                functions
                    .insert(function.function_anchor, function.clone())
                    .is_none(),
                "Duplicate function anchor",
            )?;
        }
        Ok(Self { urns, functions })
    }
}
