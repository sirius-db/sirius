use crate::{Error, SubstraitConsumer};
use sirius_plan_builder::{Comparison, Expression, PlanNode};
use substrait::proto as p;

/// A supported comparison with a nonnegative input column and an i64 literal.
pub(crate) struct ComparisonPredicate {
    column: usize,
    comparison: Comparison,
    value: i64,
}

impl ComparisonPredicate {
    pub(crate) fn parse(
        expression: &p::Expression,
        consumer: &SubstraitConsumer,
    ) -> Result<Self, Error> {
        use p::expression::{
            RexType,
            field_reference::{ReferenceType, RootType},
            reference_segment::ReferenceType as Segment,
        };
        let Some(RexType::ScalarFunction(call)) = &expression.rex_type else {
            return Err(Error::Unsupported("Expected a comparison function"));
        };
        Error::require(
            call.arguments.len() == 2 && call.options.is_empty(),
            "Comparison requires two value arguments and no options",
        )?;
        let Some(p::r#type::Kind::Bool(output)) =
            call.output_type.as_ref().and_then(|t| t.kind.as_ref())
        else {
            return Err(Error::Unsupported("Comparison must return boolean"));
        };
        Error::require(
            output.type_variation_reference == 0
                && output.nullability == p::r#type::Nullability::Nullable as i32,
            "Comparison output must be nullable boolean",
        )?;
        let op = consumer.functions.resolve(call.function_reference)?;
        let Some(p::function_argument::ArgType::Value(left)) = &call.arguments[0].arg_type else {
            return Err(Error::Unsupported("Expected column argument"));
        };
        let Some(RexType::Selection(field)) = &left.rex_type else {
            return Err(Error::Unsupported(
                "Left comparison argument must be an input column",
            ));
        };
        Error::require(
            matches!(field.root_type, Some(RootType::RootReference(_))),
            "Only input-root field references are supported",
        )?;
        let Some(ReferenceType::DirectReference(segment)) = &field.reference_type else {
            return Err(Error::Unsupported("Expected direct field reference"));
        };
        let Some(Segment::StructField(field)) = &segment.reference_type else {
            return Err(Error::Unsupported("Expected struct field"));
        };
        Error::require(
            field.field >= 0 && field.child.is_none(),
            "Nested or negative field references are unsupported",
        )?;
        let Some(p::function_argument::ArgType::Value(right)) = &call.arguments[1].arg_type else {
            return Err(Error::Unsupported("Expected literal argument"));
        };
        let Some(RexType::Literal(literal)) = &right.rex_type else {
            return Err(Error::Unsupported(
                "Right comparison argument must be an i64 literal",
            ));
        };
        Error::require(
            literal.type_variation_reference == 0,
            "Literal type variations are unsupported",
        )?;
        let Some(p::expression::literal::LiteralType::I64(value)) = literal.literal_type else {
            return Err(Error::Unsupported("Expected i64 literal"));
        };
        Ok(Self {
            column: field.field as usize,
            comparison: op,
            value,
        })
    }

    pub(crate) fn apply(&self, input: PlanNode) -> Result<PlanNode, Error> {
        let column = input.column(self.column)?;
        let literal = Expression::literal_int64(self.value)?;
        let predicate = column.compare(self.comparison, &literal)?;
        Ok(input.filter(&predicate)?)
    }
}
