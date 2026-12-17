//! Convert resolved StarRocks fragment instances through the public libSirius plan builder.
mod expression;
mod operators;

use sirius::{DataType, Plan, PlanError};
use starrocks_thrift::data_sinks::{TDataSinkType, TResultSinkType};
use starrocks_thrift::exprs::TExpr;
use starrocks_thrift::internal_service::TExecPlanFragmentParams;
use starrocks_thrift::planner::TPlanFragment;

use crate::descriptor_table::DescriptorTable;
use crate::error::{Result as TranslationResult, TranslateError};
use expression::data_type;
use operators::ConvertedRelation;

/// Conversion can fail when interpreting the assignment or constructing the public plan.
#[derive(Debug, thiserror::Error)]
pub enum NativePlanError {
    /// Invalid or unsupported StarRocks fragment.
    #[error(transparent)]
    Fragment(#[from] TranslateError),
    /// Error returned by the libSirius plan builder.
    #[error(transparent)]
    Builder(#[from] PlanError),
}

type Result<T> = std::result::Result<T, NativePlanError>;
type NativeDescriptors = DescriptorTable<(DataType, bool)>;

/// Construct a plan after the CN has resolved cached descriptors and merged batch parameters.
/// Construction does not open the file or require an engine context.
pub fn build_sirius_plan(params: &TExecPlanFragmentParams) -> Result<Plan> {
    FragmentConverter::new(params)?.convert()
}

/// The scan assignments and resolved slot descriptors for one fragment instance.
struct FragmentConverter<'a> {
    params: &'a TExecPlanFragmentParams,
    descriptors: NativeDescriptors,
}

impl<'a> FragmentConverter<'a> {
    fn new(params: &'a TExecPlanFragmentParams) -> Result<Self> {
        let raw = params
            .desc_tbl
            .as_ref()
            .ok_or_else(|| TranslateError::malformed("missing resolved descriptor table"))?;
        let descriptors =
            DescriptorTable::from_thrift(raw, |ty, nullable| Ok((data_type(ty)?, nullable)))?;
        Ok(Self {
            params,
            descriptors,
        })
    }

    fn convert(&self) -> Result<Plan> {
        let fragment = self
            .params
            .fragment
            .as_ref()
            .ok_or_else(|| TranslateError::malformed("missing fragment"))?;
        Self::check_result_sink(fragment)?;
        let plan = fragment
            .plan
            .as_ref()
            .ok_or_else(|| TranslateError::malformed("missing plan"))?;
        let relation = self.convert_nodes(&plan.nodes)?;
        relation.check_output(fragment.output_exprs.as_deref())?;
        Ok(Plan::from_root(&relation.root.arrow_result_collector()?)?)
    }

    fn check_result_sink(fragment: &TPlanFragment) -> TranslationResult<()> {
        let sink = fragment
            .output_sink
            .as_ref()
            .ok_or_else(|| TranslateError::malformed("missing output sink"))?;
        if sink.type_ != TDataSinkType::RESULT_SINK
            || sink.result_sink.as_ref().is_some_and(|result| {
                !matches!(result.type_, None | Some(TResultSinkType::MYSQL_PROTOCAL))
                    || result.is_binary_row == Some(true)
            })
        {
            return Err(TranslateError::malformed(
                "native plans require a MySQL text result sink",
            ));
        }
        Ok(())
    }
}

impl ConvertedRelation {
    fn check_output(&self, output: Option<&[TExpr]>) -> Result<()> {
        let layout = &self.layout;
        let schema = self.root.schema();
        if let Some(output) = output {
            if output.len() != layout.len() {
                return Err(
                    TranslateError::malformed("output projection changes the scan width").into(),
                );
            }
            for (index, expr) in output.iter().enumerate() {
                let [slot] = expr.nodes.as_slice() else {
                    return Err(TranslateError::malformed(
                        "computed output projection is unsupported",
                    )
                    .into());
                };
                if layout.native_slot_index(slot)? != index
                    || data_type(&slot.type_)? != schema.field(index)?.data_type
                {
                    return Err(TranslateError::malformed(
                        "output must preserve scan column order and types",
                    )
                    .into());
                }
            }
        }
        Ok(())
    }
}
