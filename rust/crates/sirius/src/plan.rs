use sirius_plan_builder::{Plan as BuilderPlan, PlanError, PlanNode};
use sirius_sys::{c_api as ffi, handles::plan as native};

/// A single-root physical plan. The plan retains its operators, expressions, and
/// metadata. Clones may be inspected concurrently on different threads.
///
/// # Examples
///
/// ```
/// use sirius::{Plan, PlanNodeKind};
/// # use sirius::{DataType, Field, PlanNode, Schema};
///
/// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
/// # let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
/// let plan = Plan::from_root(&scan)?;
/// assert_eq!(plan.root().kind(), PlanNodeKind::ParquetScan);
/// # Ok::<(), sirius::PlanError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Plan(BuilderPlan);

impl From<BuilderPlan> for Plan {
    fn from(plan: BuilderPlan) -> Self {
        Self(plan)
    }
}

impl Plan {
    /// Import a serialized Substrait protobuf as an owned plan.
    ///
    /// The input is borrowed only during translation. Importing a plan does not
    /// open its data sources or require an engine context.
    ///
    /// # Errors
    ///
    /// Malformed or unsupported plans return [`PlanError::InvalidArgument`].
    ///
    /// # Examples
    ///
    /// ```
    /// use sirius::{Plan, PlanError};
    ///
    /// assert!(matches!(Plan::try_from_substrait(&[0xff]), Err(PlanError::InvalidArgument(_))));
    /// ```
    pub fn try_from_substrait(bytes: &[u8]) -> Result<Self, PlanError> {
        Ok(Self(native::Plan::try_from_substrait(bytes)?.into()))
    }

    /// Transfer this owning native reference to the caller. The caller must release it
    /// with `sirius_plan_release` exactly once.
    #[doc(hidden)]
    pub fn into_raw(self) -> *mut ffi::sirius_plan {
        self.0.into_raw()
    }

    /// Finish a plan by retaining its root and creating a diagnostic description.
    /// The plan may outlive the root handle passed by the caller.
    ///
    /// # Errors
    ///
    /// Returns [`PlanError`] if the native library cannot construct the plan.
    ///
    /// # Panics
    ///
    /// Panics if the native library reports success with a null handle. Debug builds
    /// also panic if it returns a handle on failure.
    ///
    /// # Examples
    ///
    /// ```
    /// use sirius::Plan;
    /// # use sirius::{DataType, Field, PlanNode, Schema};
    ///
    /// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
    /// # let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
    /// let plan = Plan::from_root(&scan)?;
    /// drop(scan);
    /// assert_eq!(plan.root().schema().field_count(), 1);
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn from_root(root: &PlanNode) -> Result<Self, PlanError> {
        BuilderPlan::from_root(root).map(Self)
    }
    /// Return an owning reference to the root operator, which remains valid after
    /// the plan is dropped.
    ///
    /// # Panics
    ///
    /// Panics if the native library returns a plan without a root.
    ///
    /// # Examples
    ///
    /// ```
    /// use sirius::PlanNodeKind;
    /// # use sirius::{DataType, Field, Plan, PlanNode, Schema};
    ///
    /// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
    /// # let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
    /// # let plan = Plan::from_root(&scan)?;
    /// let root = plan.root();
    /// drop(plan);
    /// assert_eq!(root.kind(), PlanNodeKind::ParquetScan);
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn root(&self) -> PlanNode {
        self.0.root()
    }
    /// Borrow the plan's human-readable diagnostic text. Names and local paths are escaped.
    /// Accepted S3 URIs appear as `s3://<redacted>`. A local path such as
    /// `./s3://bucket/key` stays visible. See [`PlanNode::scan_parquet`] for location rules.
    /// The format can change between releases. Use [`Self::root`] for structured inspection.
    ///
    /// # Panics
    ///
    /// Panics if the native library supplies a description containing invalid UTF-8.
    ///
    /// # Examples
    ///
    /// ```
    /// use sirius::{Comparison, DataType, Expression, Field, Plan, PlanNode, Schema};
    ///
    /// let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: true }])?;
    /// let scan = PlanNode::scan_parquet("data.parquet", &schema)?;
    /// let predicate = scan.column(0)?.compare(Comparison::Greater, &Expression::literal_int64(10)?)?;
    /// let plan = Plan::from_root(&scan.filter(&predicate)?)?;
    /// println!("{}", plan.describe());
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    ///
    /// Example output for the `id > 10` filter (`$0` is the first column and `?` means nullable):
    ///
    /// ```text
    /// e1 = $0
    /// e2 = 10
    /// e0 = e1 > e2
    /// Filter(e0)
    ///   ParquetScan(path="data.parquet")
    /// Output: "id": Int64?
    /// ```
    pub fn describe(&self) -> &str {
        self.0.describe()
    }
}
