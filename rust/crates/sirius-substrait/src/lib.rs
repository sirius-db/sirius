//! Substrait consumption through Sirius's public plan builder.
//!
//! Supports one local Parquet file, nullable i64 columns, and filters comparing
//! an input column on the left with an i64 literal on the right.
//! Unsupported relations, projections, and types return errors. Function support is
//! checked when translating a required expression.
//! The supported expressions contain no execution-context variables, so translation
//! ignores the plan's variable evaluation mode, including when it is absent.
//! Translation constructs an immutable, Send + Sync plan without opening the file
//! or initializing a GPU.

mod decode;
mod decode_schema;
mod error;
mod expression;
mod extensions;
mod local_file;
mod relations;
mod schema;

pub use error::Error;

use decode::DecodeBudget;
use extensions::FunctionRegistry;
use sirius_plan_builder::Plan;
use substrait::proto as p;

/// Decoded protobuf plan accepted by [`SubstraitConsumer::from_plan`].
pub use substrait::proto::Plan as SubstraitPlan;

/// Translates supported Substrait relations using plan-local function anchors.
///
/// Each translation owns its context and returns a context-independent Sirius plan.
pub struct SubstraitConsumer {
    /// Function anchors declared by the plan being translated.
    functions: FunctionRegistry,
}

impl SubstraitConsumer {
    /// Maximum encoded plan size accepted by [`Self::from_bytes`].
    pub const MAX_PLAN_BYTES: usize = 16 * 1024 * 1024;

    /// Decode a binary Substrait plan into an owned, context-independent Sirius plan.
    ///
    /// Borrows bytes only during the call; failure releases all construction handles.
    /// Independent calls may run concurrently. Input size is limited to 16 MiB and
    /// relation depth to 64. More than 100 nested protobuf messages or a
    /// conservative decoder storage estimate above 64 MiB returns
    /// [`Error::Unsupported`] before protobuf decoding.
    ///
    /// ```no_run
    /// # fn translate(bytes: &[u8]) -> Result<sirius_plan_builder::Plan, sirius_substrait::Error> {
    /// sirius_substrait::SubstraitConsumer::from_bytes(bytes)
    /// # }
    /// ```
    pub fn from_bytes(bytes: &[u8]) -> Result<Plan, Error> {
        Error::require(
            bytes.len() <= Self::MAX_PLAN_BYTES,
            "Substrait plan exceeds 16 MiB",
        )?;
        let plan = DecodeBudget::new(DecodeBudget::LIMIT).decode(bytes)?;
        Self::from_plan(&plan)
    }

    /// Translate an already decoded plan. Does not retain the protobuf or perform I/O.
    /// Has the same thread/ownership contract as [`Self::from_bytes`].
    pub fn from_plan(plan: &SubstraitPlan) -> Result<Plan, Error> {
        let version = plan
            .version
            .as_ref()
            .ok_or(Error::Unsupported("Plan version is required"))?;
        Error::require(
            version.major_number == substrait::version::SUBSTRAIT_MAJOR_VERSION
                && version.minor_number <= substrait::version::SUBSTRAIT_MINOR_VERSION,
            "Unsupported Substrait version",
        )?;
        Error::require(
            plan.relations.len() == 1,
            "Exactly one plan root is supported",
        )?;
        Error::require(
            plan.advanced_extensions.is_none()
                && plan.parameter_bindings.is_empty()
                && plan.type_aliases.is_empty()
                && plan.expected_type_urls.is_empty(),
            "Plan extensions/parameters are unsupported",
        )?;
        let functions = FunctionRegistry::try_from(plan)?;
        let Some(p::plan_rel::RelType::Root(root)) = &plan.relations[0].rel_type else {
            return Err(Error::Unsupported("Expected RelRoot"));
        };
        Self { functions }.consume_root(root)
    }
}

#[cfg(test)]
mod tests;
