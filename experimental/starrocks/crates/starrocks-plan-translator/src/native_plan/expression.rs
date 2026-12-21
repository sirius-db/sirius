//! Bind a StarRocks expression to the operator that produces its input columns.
use sirius::{Comparison, DataType, Expression, PlanNode};
use starrocks_thrift::exprs::{TExpr, TExprNode, TExprNodeType};
use starrocks_thrift::opcodes::TExprOpcode;
use starrocks_thrift::types::{TPrimitiveType, TTypeDesc};

use super::Result;
use crate::descriptor_table::SlotKey;
use crate::error::{Result as TranslationResult, TranslateError};
use crate::row_layout::RowLayout;
use crate::type_mapper::scalar_primitive;

pub(super) fn data_type(ty: &TTypeDesc) -> TranslationResult<DataType> {
    match scalar_primitive(ty)? {
        TPrimitiveType::BIGINT => Ok(DataType::Int64),
        TPrimitiveType::BOOLEAN => Ok(DataType::Boolean),
        primitive => Err(TranslateError::UnsupportedType {
            primitive: Some(primitive),
            node_type: None,
            reason: "native plans support only BIGINT and BOOLEAN",
        }),
    }
}

impl RowLayout {
    pub(super) fn native_slot_index(&self, node: &TExprNode) -> TranslationResult<usize> {
        if node.node_type != TExprNodeType::SLOT_REF {
            return Err(TranslateError::UnsupportedExpression {
                node_type: node.node_type,
                reason: "expected a direct column reference",
            });
        }
        if node.num_children != 0 {
            return Err(TranslateError::malformed("slot reference has children"));
        }
        let slot = node
            .slot_ref
            .as_ref()
            .ok_or_else(|| TranslateError::malformed("missing slot reference"))?;
        self.resolve(SlotKey::new(slot.tuple_id, slot.slot_id))
    }
}

pub(super) struct ExpressionConverter<'a> {
    input: &'a PlanNode,
    layout: &'a RowLayout,
}

impl<'a> ExpressionConverter<'a> {
    pub(super) fn new(input: &'a PlanNode, layout: &'a RowLayout) -> Self {
        Self { input, layout }
    }

    pub(super) fn convert(&self, expr: &TExpr) -> Result<Expression> {
        // The FE sends preorder. Reading backwards builds children first without recursion.
        let mut operands: Vec<Expression> = Vec::new();
        for node in expr.nodes.iter().rev() {
            if node.is_index_only_filter == Some(true) {
                return Err(TranslateError::UnsupportedExpression {
                    node_type: node.node_type,
                    reason: "index-only predicates cannot be evaluated as row filters",
                }
                .into());
            }
            let missing =
                || TranslateError::malformed("predicate is missing an operand or literal");
            let value = match (node.node_type, node.num_children) {
                (TExprNodeType::SLOT_REF, 0) => {
                    self.input.column(self.layout.native_slot_index(node)?)?
                }
                (TExprNodeType::BOOL_LITERAL, 0) => Expression::literal_boolean(
                    node.bool_literal.as_ref().ok_or_else(missing)?.value,
                )?,
                (TExprNodeType::INT_LITERAL, 0) => {
                    Expression::literal_int64(node.int_literal.as_ref().ok_or_else(missing)?.value)?
                }
                (TExprNodeType::BINARY_PRED, 2) => {
                    let op = Self::comparison(node)?;
                    let left = operands.pop().ok_or_else(missing)?;
                    let right = operands.pop().ok_or_else(missing)?;
                    if left.data_type() != right.data_type() {
                        return Err(TranslateError::malformed(
                            "comparison operands have different types",
                        )
                        .into());
                    }
                    if left.data_type() == DataType::Boolean
                        && !matches!(op, Comparison::Equal | Comparison::NotEqual)
                    {
                        return Err(TranslateError::UnsupportedExpression {
                            node_type: node.node_type,
                            reason: "Boolean values support only = and !=",
                        }
                        .into());
                    }
                    left.compare(op, &right)?
                }
                (
                    TExprNodeType::BINARY_PRED
                    | TExprNodeType::INT_LITERAL
                    | TExprNodeType::BOOL_LITERAL
                    | TExprNodeType::SLOT_REF,
                    _,
                ) => {
                    return Err(TranslateError::malformed(
                        "invalid child count for native expression",
                    )
                    .into());
                }
                _ => {
                    return Err(TranslateError::UnsupportedExpression {
                        node_type: node.node_type,
                        reason: "unsupported native expression",
                    }
                    .into());
                }
            };
            if value.data_type() != data_type(&node.type_)? {
                return Err(TranslateError::malformed(
                    "expression type differs from its declared StarRocks type",
                )
                .into());
            }
            operands.push(value);
        }
        if operands.len() != 1 {
            return Err(TranslateError::malformed("expected one predicate expression").into());
        }
        Ok(operands.pop().unwrap())
    }

    fn comparison(node: &TExprNode) -> TranslationResult<Comparison> {
        match node.opcode {
            Some(TExprOpcode::EQ) => Ok(Comparison::Equal),
            Some(TExprOpcode::NE) => Ok(Comparison::NotEqual),
            Some(TExprOpcode::LT) => Ok(Comparison::Less),
            Some(TExprOpcode::LE) => Ok(Comparison::LessEqual),
            Some(TExprOpcode::GT) => Ok(Comparison::Greater),
            Some(TExprOpcode::GE) => Ok(Comparison::GreaterEqual),
            None => Err(TranslateError::malformed(
                "comparison is missing its opcode",
            )),
            _ => Err(TranslateError::UnsupportedExpression {
                node_type: node.node_type,
                reason: "unsupported comparison opcode",
            }),
        }
    }
}
