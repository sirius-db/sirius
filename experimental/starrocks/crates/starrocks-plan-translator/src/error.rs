use starrocks_thrift::exprs::TExprNodeType;
use starrocks_thrift::plan_nodes::TPlanNodeType;
use starrocks_thrift::types::{TPrimitiveType, TTypeNodeType};

use crate::lake::{CnReason, LakeClassKind, LakeOutcome, ReasonCode};

/// Translator result alias.
pub type Result<T> = std::result::Result<T, TranslateError>;

/// Structured failures emitted by the StarRocks-to-Substrait translator.
///
/// Marked `#[non_exhaustive]`: as the supported plan/expression/type surface
/// grows, new variants can be added without a breaking change, so downstream
/// matches must include a wildcard arm.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum TranslateError {
    /// A Thrift field required for this conversion slice was absent.
    #[error("{context} missing required field {field}")]
    MissingField {
        /// Thrift struct or translation context where the field was expected.
        context: &'static str,
        /// Required field name.
        field: &'static str,
    },
    /// The input plan or expression is internally inconsistent.
    #[error("malformed plan: {0}")]
    MalformedPlan(String),
    /// Descriptor-table lookup or consistency failure.
    #[error("descriptor error: {0}")]
    Descriptor(String),
    /// A StarRocks plan node is outside the supported v1 translation slice.
    #[error("unsupported plan node {node_type:?} at node {node_id}: {reason}")]
    UnsupportedPlanNode {
        /// StarRocks plan-node id.
        node_id: i32,
        /// StarRocks plan-node type.
        node_type: TPlanNodeType,
        /// Short unsupported reason.
        reason: &'static str,
    },
    /// A FILE_SCAN broker scan range is outside the supported v1 slice (e.g. a
    /// non-parquet format or overlapping byte-range splits).
    #[error("unsupported scan range at node {node_id}: {reason}")]
    UnsupportedScanRange {
        /// StarRocks plan-node id of the scan.
        node_id: i32,
        /// Short unsupported reason.
        reason: &'static str,
    },
    /// A StarRocks expression node is outside the supported v1 translation slice.
    #[error("unsupported expression node {node_type:?}: {reason}")]
    UnsupportedExpression {
        /// StarRocks expression-node type.
        node_type: TExprNodeType,
        /// Short unsupported reason.
        reason: &'static str,
    },
    /// A StarRocks type is outside the supported v1 Substrait mappings.
    #[error("unsupported type primitive={primitive:?} node={node_type:?}: {reason}")]
    UnsupportedType {
        /// Primitive type when the failure comes from a scalar type.
        primitive: Option<TPrimitiveType>,
        /// Type-node kind when available.
        node_type: Option<TTypeNodeType>,
        /// Short unsupported reason.
        reason: &'static str,
    },
    /// A scan of a lake table is refused before anything is declared. The text names the rule
    /// and never a location, a key or a property value.
    #[error("declared scan refused: {what}")]
    Lake {
        /// The class, the reason and the phase of the refusal.
        outcome: LakeOutcome,
        /// The scan node that was refused, when the refusal is about one node.
        node_id: Option<i32>,
        /// The field or the rule that refused, from a fixed list.
        what: &'static str,
    },
}

impl TranslateError {
    /// Refuses a scan of a lake table with a reason of the compute node. `what` names the field
    /// or the rule that refused.
    pub(crate) fn lake(reason: CnReason, node_id: Option<i32>, what: &'static str) -> Self {
        let invalid = reason == CnReason::INVALID_ASSIGNMENT;
        Self::Lake {
            outcome: LakeOutcome {
                class: if invalid {
                    LakeClassKind::Invalid
                } else {
                    LakeClassKind::Unsupported
                },
                reason: ReasonCode::Cn(reason),
                phase: if invalid {
                    LakeOutcome::PHASE_CONSTRUCTION
                } else {
                    LakeOutcome::PHASE_VALIDATION
                },
            },
            node_id,
            what,
        }
    }

    /// Builds a malformed-plan error from owned or borrowed text.
    pub(crate) fn malformed(message: impl Into<String>) -> Self {
        Self::MalformedPlan(message.into())
    }

    /// Builds a descriptor error from owned or borrowed text.
    pub(crate) fn descriptor(message: impl Into<String>) -> Self {
        Self::Descriptor(message.into())
    }
}
