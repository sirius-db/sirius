#![warn(missing_docs)]
#![doc(test(attr(forbid(unsafe_code))))]
//! Construct and inspect immutable plans for Parquet scans and filters.
//!
//! Supply the source schema, build expressions from a scan's columns, then finish
//! the plan with [`Plan::from_root`]. Construction requires no file or network access and no GPU.
//! It checks types and input scopes. Opening the source and checking engine
//! support belong to preparation.
//!
//! The public `sirius` crate re-exports these builder types. The examples use that
//! import path. If you depend on this crate directly, use `sirius_plan_builder` instead.

use sirius_sys::{
    c_api as ffi,
    handles::{self, plan as native},
};
use std::path::Path;

/// An error from plan construction or inspection. Errors own their diagnostic text
/// and can be sent or shared between threads. Match the variant to handle a category
/// and use [`Display`](std::fmt::Display) for a user-facing message.
///
/// Fallible plan operations report [`AllocationFailure`](Self::AllocationFailure)
/// if allocation fails, [`Internal`](Self::Internal) for internal library errors,
/// and [`Unexpected`](Self::Unexpected) for an unrecognized status. Operations
/// accepting invalid inputs describe their [`InvalidArgument`](Self::InvalidArgument)
/// cases individually. Diagnostic text is best-effort and may be empty.
///
/// # Examples
///
/// ```
/// # use sirius_plan_builder as sirius;
/// use sirius::{PlanError, Schema};
///
/// assert!(matches!(Schema::new(&[]), Err(PlanError::InvalidArgument(_))));
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum PlanError {
    /// Invalid field, scan location, expression, scope, or operator argument.
    InvalidArgument(String),
    /// The bindings or native library could not allocate required storage.
    AllocationFailure(String),
    /// The native library reported an internal error.
    Internal(String),
    /// An unrecognized native status and its best-effort diagnostic.
    Unexpected {
        /// Status returned by the linked library.
        status: u32,
        /// Diagnostic supplied by the library, or an empty string when unavailable.
        message: String,
    },
}
impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (category, message) = match self {
            Self::InvalidArgument(s) => ("invalid plan argument", s),
            Self::AllocationFailure(s) => ("allocation failed", s),
            Self::Internal(s) => ("internal error", s),
            Self::Unexpected { status, message } => {
                write!(f, "Sirius status {status}")?;
                return if message.is_empty() {
                    Ok(())
                } else {
                    write!(f, ": {message}")
                };
            }
        };
        if message.is_empty() {
            f.write_str(category)
        } else {
            f.write_str(message)
        }
    }
}
impl std::error::Error for PlanError {}

impl From<handles::Error> for PlanError {
    fn from(error: handles::Error) -> Self {
        match error.status {
            ffi::SIRIUS_INVALID_ARGUMENT => Self::InvalidArgument(error.message),
            ffi::SIRIUS_ALLOCATION_FAILURE => Self::AllocationFailure(error.message),
            ffi::SIRIUS_INTERNAL_ERROR => Self::Internal(error.message),
            status => Self::Unexpected {
                status,
                message: error.message,
            },
        }
    }
}

/// The ordered, named fields produced by a plan node. A schema owns its field names.
/// Cloning retains the same immutable schema. Threads may share and inspect it concurrently.
///
/// # Examples
///
/// ```
/// # use sirius_plan_builder as sirius;
/// use sirius::{DataType, Field, Schema};
///
/// let schema = Schema::new(&[Field {
///     name: "id",
///     data_type: DataType::Int64,
///     nullable: false,
/// }])?;
/// assert_eq!(schema.field(0)?.name, "id");
/// # Ok::<(), sirius::PlanError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Schema(native::Schema);
/// One physical operator with an output schema and its inputs. Build a scan first,
/// then attach filters. Each node owns the inputs it needs. Clones share the same
/// operator and can be used to construct plans concurrently across threads.
///
/// # Examples
///
/// ```
/// # use sirius_plan_builder as sirius;
/// use sirius::{Expression, PlanNode, PlanNodeKind};
/// # use sirius::{DataType, Field, Schema};
///
/// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
/// let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
/// let filtered = scan.filter(&Expression::literal_boolean(true)?)?;
/// assert_eq!(filtered.kind(), PlanNodeKind::Filter);
/// # Ok::<(), sirius::PlanError>(())
/// ```
#[derive(Debug, Clone)]
pub struct PlanNode(native::PlanNode);
/// A typed scalar expression. Literals can be used with any input. A column
/// retains the particular node it came from, even if another node has an identical
/// schema. Clones share immutable data that may be used concurrently across threads.
///
/// # Examples
///
/// ```
/// # use sirius_plan_builder as sirius;
/// use sirius::{Comparison, Expression};
/// # use sirius::{DataType, Field, PlanNode, Schema};
///
/// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
/// # let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
/// let id = scan.column(0)?;
/// let positive = id.compare(Comparison::Greater, &Expression::literal_int64(0)?)?;
/// let filtered = scan.filter(&positive)?;
/// # Ok::<(), sirius::PlanError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Expression(native::Expression);
/// A single-root physical plan. The plan retains its operators, expressions, and
/// metadata. Clones may be inspected concurrently on different threads.
///
/// # Examples
///
/// ```
/// # use sirius_plan_builder as sirius;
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
pub struct Plan(native::Plan);

/// Primitive type of a field or expression. Nullability is specified separately
/// by [`Field::nullable`] or [`Expression::nullable`]. Safe to send and share.
///
/// # Examples
///
/// ```
/// # use sirius_plan_builder as sirius;
/// use sirius::{DataType, Expression};
///
/// assert_eq!(Expression::literal_boolean(true)?.data_type(), DataType::Boolean);
/// # Ok::<(), sirius::PlanError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
#[non_exhaustive]
pub enum DataType {
    /// A SQL Boolean value.
    Boolean = ffi::SIRIUS_TYPE_BOOLEAN,
    /// A signed 32-bit integer.
    Int32 = ffi::SIRIUS_TYPE_INT32,
    /// A signed 64-bit integer.
    Int64 = ffi::SIRIUS_TYPE_INT64,
    /// An IEEE 754 binary32 value.
    Float32 = ffi::SIRIUS_TYPE_FLOAT32,
    /// An IEEE 754 binary64 value.
    Float64 = ffi::SIRIUS_TYPE_FLOAT64,
    /// A UTF-8 string.
    String = ffi::SIRIUS_TYPE_STRING,
    /// Days since 1970-01-01.
    Date32 = ffi::SIRIUS_TYPE_DATE32,
}
impl DataType {
    fn from_native(value: u32) -> Self {
        match value {
            ffi::SIRIUS_TYPE_BOOLEAN => Self::Boolean,
            ffi::SIRIUS_TYPE_INT32 => Self::Int32,
            ffi::SIRIUS_TYPE_INT64 => Self::Int64,
            ffi::SIRIUS_TYPE_FLOAT32 => Self::Float32,
            ffi::SIRIUS_TYPE_FLOAT64 => Self::Float64,
            ffi::SIRIUS_TYPE_STRING => Self::String,
            ffi::SIRIUS_TYPE_DATE32 => Self::Date32,
            _ => unreachable!("unexpected type in a plan constructed by these bindings"),
        }
    }
}

/// A field descriptor with a borrowed name. [`Schema::new`] copies the descriptor.
/// [`Schema::field`] borrows its name from the schema. A field may be sent or
/// shared across threads for the lifetime of its name.
///
/// # Examples
///
/// ```
/// # use sirius_plan_builder as sirius;
/// use sirius::{DataType, Field, Schema};
///
/// let id = Field { name: "id", data_type: DataType::Int64, nullable: false };
/// let schema = Schema::new(&[id])?;
/// assert_eq!(schema.field(0)?, id);
/// # Ok::<(), sirius::PlanError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Field<'a> {
    /// Nonempty UTF-8 name without NUL. Names are unique within a schema.
    pub name: &'a str,
    /// Field's primitive type.
    pub data_type: DataType,
    /// Whether this field can contain SQL NULL.
    pub nullable: bool,
}

impl Schema {
    /// Copy fields in declaration order into an owned schema. Field names are compared
    /// byte for byte and are case-sensitive.
    ///
    /// # Errors
    ///
    /// Returns [`PlanError::InvalidArgument`] for an empty schema, duplicate names,
    /// or a name that is empty or contains NUL. Reserving the field descriptors
    /// can return [`PlanError::AllocationFailure`] before calling the native library.
    /// See [`PlanError`] for other failures.
    ///
    /// # Panics
    ///
    /// Panics if the native library reports success with a null handle. Debug builds
    /// also panic if it returns a handle on failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// use sirius::{DataType, Field, Schema};
    ///
    /// let schema = Schema::new(&[Field {
    ///     name: "id",
    ///     data_type: DataType::Int64,
    ///     nullable: false,
    /// }])?;
    /// assert_eq!(schema.field_count(), 1);
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn new(fields: &[Field<'_>]) -> Result<Self, PlanError> {
        let descriptors = fields.iter().map(|field| native::Field {
            name: field.name,
            data_type: field.data_type as u32,
            nullable: field.nullable,
        });
        native::Schema::new(descriptors)
            .map(Self)
            .map_err(PlanError::from)
    }
    /// Return the number of fields in declaration order.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// use sirius::{DataType, Field, Schema};
    ///
    /// let schema = Schema::new(&[Field {
    ///     name: "id",
    ///     data_type: DataType::Int64,
    ///     nullable: false,
    /// }])?;
    /// assert_eq!(schema.field_count(), 1);
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn field_count(&self) -> usize {
        self.0.field_count()
    }
    /// Borrow the field at a zero-based index. Its name is valid for the duration of
    /// the schema borrow.
    ///
    /// # Errors
    ///
    /// Returns [`PlanError::InvalidArgument`] for an out-of-range index.
    /// See [`PlanError`] for other failures.
    ///
    /// # Panics
    ///
    /// Panics if the native library returns an invalid UTF-8 field name or an unknown type.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// # use sirius::{DataType, Field, Schema};
    /// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
    /// let id = schema.field(0)?;
    /// assert_eq!(id.name, "id");
    /// assert!(!id.nullable);
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn field(&self, index: usize) -> Result<Field<'_>, PlanError> {
        let field = self.0.field(index).map_err(PlanError::from)?;
        Ok(Field {
            name: field.name,
            data_type: DataType::from_native(field.data_type),
            nullable: field.nullable,
        })
    }
}

/// Physical operator identified by [`PlanNode::kind`]. Safe to send and share.
///
/// # Examples
///
/// ```
/// # use sirius_plan_builder as sirius;
/// use sirius::PlanNodeKind;
/// # use sirius::{DataType, Field, PlanNode, Schema};
///
/// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
/// # let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
/// assert_eq!(scan.kind(), PlanNodeKind::ParquetScan);
/// # Ok::<(), sirius::PlanError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum PlanNodeKind {
    /// A scan of one Parquet source (a local file or an S3 object).
    ParquetScan,
    /// A predicate applied to one input node.
    Filter,
    /// Terminal collector for local Arrow results.
    Output,
}

impl PlanNode {
    /// Describe a scan of a local Parquet file or an S3 object with an explicit schema.
    /// Construction copies the location and retains the schema. Opening the source and
    /// checking its schema are deferred to future preparation. Relative paths use the
    /// working directory at preparation time. Descriptions redact accepted S3 URIs and
    /// display local paths with escaping. A leading space or quote makes an S3-looking
    /// location a literal local path.
    /// See [the C API](sirius_sys::c_api::sirius_plan_scan_parquet) for the accepted
    /// URI grammar and preparation restrictions.
    ///
    /// # Errors
    ///
    /// Returns [`PlanError::InvalidArgument`] for an empty location, an embedded NUL,
    /// a malformed S3 URI, or an unsupported scheme. Use `./data:1.parquet` for a
    /// local filename with a scheme-shaped prefix.
    /// See [`PlanError`] for other failures.
    ///
    /// # Panics
    ///
    /// Panics if the native library reports success with a null handle. Debug builds
    /// also panic if it returns a handle on failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// use sirius::{DataType, Field, PlanNode, Schema};
    ///
    /// let schema = Schema::new(&[Field {
    ///     name: "id",
    ///     data_type: DataType::Int64,
    ///     nullable: false,
    /// }])?;
    /// let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
    /// assert_eq!(scan.schema().field(0)?.name, "id");
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn scan_parquet(location: impl AsRef<Path>, schema: &Schema) -> Result<Self, PlanError> {
        let path = location.as_ref();
        #[cfg(unix)]
        let path = {
            use std::os::unix::ffi::OsStrExt;
            path.as_os_str().as_bytes()
        };
        #[cfg(not(unix))]
        let path = path
            .to_str()
            .ok_or_else(|| PlanError::InvalidArgument("path is not UTF-8".into()))?
            .as_bytes();
        native::PlanNode::scan_parquet(path, &schema.0)
            .map(Self)
            .map_err(PlanError::from)
    }
    /// Reference a zero-based output column of this node. The expression carries the
    /// column's type, nullability and input node identity.
    ///
    /// # Errors
    ///
    /// Returns [`PlanError::InvalidArgument`] if the index is outside the output schema.
    /// See [`PlanError`] for other failures.
    ///
    /// # Panics
    ///
    /// Panics if the native library reports success with a null handle. Debug builds
    /// also panic if it returns a handle on failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// use sirius::DataType;
    /// # use sirius::{Field, PlanNode, Schema};
    ///
    /// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
    /// # let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
    /// let id = scan.column(0)?;
    /// assert_eq!(id.data_type(), DataType::Int64);
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn column(&self, index: usize) -> Result<Expression, PlanError> {
        self.0
            .column(index)
            .map(Expression)
            .map_err(PlanError::from)
    }
    /// Keep rows for which the predicate is SQL TRUE. FALSE and NULL rows are
    /// discarded. The resulting node retains this input and preserves its schema.
    ///
    /// # Errors
    ///
    /// Returns [`PlanError::InvalidArgument`] for a non-Boolean predicate, a predicate
    /// referencing a different input node, or a node chain deeper than 256 levels.
    /// See [`PlanError`] for other failures.
    ///
    /// # Panics
    ///
    /// Panics if the native library reports success with a null handle. Debug builds
    /// also panic if it returns a handle on failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// use sirius::{Comparison, Expression};
    /// # use sirius::{DataType, Field, PlanNode, Schema};
    ///
    /// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
    /// # let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
    /// let id = scan.column(0)?;
    /// let predicate = id.compare(Comparison::Greater, &Expression::literal_int64(10)?)?;
    /// let filtered = scan.filter(&predicate)?;
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn filter(&self, predicate: &Expression) -> Result<Self, PlanError> {
        self.0
            .filter(&predicate.0)
            .map(Self)
            .map_err(PlanError::from)
    }
    /// Attach a terminal collector for local Arrow results. The collector retains its input.
    pub fn output(&self, name: &str) -> Result<Self, PlanError> {
        self.0.output(name).map(Self).map_err(PlanError::from)
    }
    /// Return the physical operator represented by this node.
    ///
    /// # Panics
    ///
    /// Panics if the native library returns an unknown operator kind.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// use sirius::PlanNodeKind;
    /// # use sirius::{DataType, Field, PlanNode, Schema};
    ///
    /// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
    /// # let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
    /// assert_eq!(scan.kind(), PlanNodeKind::ParquetScan);
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn kind(&self) -> PlanNodeKind {
        match self.0.kind() {
            ffi::SIRIUS_NODE_PARQUET_SCAN => PlanNodeKind::ParquetScan,
            ffi::SIRIUS_NODE_FILTER => PlanNodeKind::Filter,
            ffi::SIRIUS_NODE_OUTPUT => PlanNodeKind::Output,
            _ => unreachable!("unexpected node in a plan constructed by these bindings"),
        }
    }
    /// Return an owning reference to the input of a filter or collector. A scan has no input.
    /// The returned node can outlive this one.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// use sirius::{Expression, PlanNodeKind};
    /// # use sirius::{DataType, Field, PlanNode, Schema};
    ///
    /// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
    /// # let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
    /// assert!(scan.input().is_none());
    /// let filtered = scan.filter(&Expression::literal_boolean(true)?)?;
    /// assert_eq!(filtered.input().map(|n| n.kind()), Some(PlanNodeKind::ParquetScan));
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn input(&self) -> Option<Self> {
        self.0.input().map(Self)
    }
    /// Return an owning reference to this node's output schema. The schema remains
    /// available after the node is dropped.
    ///
    /// # Panics
    ///
    /// Panics if the native library returns a node without an output schema.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// # use sirius::{DataType, Field, PlanNode, Schema};
    /// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
    /// # let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
    /// let output = scan.schema();
    /// drop(scan);
    /// assert_eq!(output.field(0)?.name, "id");
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn schema(&self) -> Schema {
        Schema(self.0.schema())
    }
}

/// SQL comparison operator for [`Expression::compare`]. Both operands must have
/// the same type. Boolean operands support equality and inequality. Signed integers
/// support all six operators. Safe to send and share.
///
/// # Examples
///
/// ```
/// # use sirius_plan_builder as sirius;
/// use sirius::{Comparison, Expression};
///
/// let ten = Expression::literal_int64(10)?;
/// let twelve = Expression::literal_int64(12)?;
/// let at_least_ten = twelve.compare(Comparison::GreaterEqual, &ten)?;
/// # Ok::<(), sirius::PlanError>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
#[non_exhaustive]
pub enum Comparison {
    /// SQL equality (`=`).
    Equal = ffi::SIRIUS_COMPARISON_EQUAL,
    /// SQL inequality (`<>`).
    NotEqual = ffi::SIRIUS_COMPARISON_NOT_EQUAL,
    /// Strictly less than (`<`).
    Less = ffi::SIRIUS_COMPARISON_LESS,
    /// Less than or equal to (`<=`).
    LessEqual = ffi::SIRIUS_COMPARISON_LESS_EQUAL,
    /// Strictly greater than (`>`).
    Greater = ffi::SIRIUS_COMPARISON_GREATER,
    /// Greater than or equal to (`>=`).
    GreaterEqual = ffi::SIRIUS_COMPARISON_GREATER_EQUAL,
}

impl Expression {
    /// Construct a non-null signed 64-bit literal that can be used with any input.
    ///
    /// # Errors
    ///
    /// Returns [`PlanError`] if the native library cannot construct the expression.
    ///
    /// # Panics
    ///
    /// Panics if the native library reports success with a null handle. Debug builds
    /// also panic if it returns a handle on failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// use sirius::{DataType, Expression};
    ///
    /// let threshold = Expression::literal_int64(10)?;
    /// assert_eq!(threshold.data_type(), DataType::Int64);
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn literal_int64(value: i64) -> Result<Self, PlanError> {
        native::Expression::literal_int64(value)
            .map(Self)
            .map_err(PlanError::from)
    }
    /// Construct a non-null signed 32-bit literal.
    ///
    /// # Errors
    /// Returns [`PlanError`] if the native library cannot construct the expression.
    ///
    /// # Panics
    /// Panics if the native library reports success with a null handle.
    pub fn literal_int32(value: i32) -> Result<Self, PlanError> {
        native::Expression::literal_int32(value)
            .map(Self)
            .map_err(PlanError::from)
    }

    /// Construct a non-null IEEE 754 binary32 literal.
    ///
    /// # Errors
    /// Returns [`PlanError`] if the native library cannot construct the expression.
    ///
    /// # Panics
    /// Panics if the native library reports success with a null handle.
    pub fn literal_float32(value: f32) -> Result<Self, PlanError> {
        native::Expression::literal_float32(value)
            .map(Self)
            .map_err(PlanError::from)
    }

    /// Construct a non-null IEEE 754 binary64 literal.
    ///
    /// # Errors
    /// Returns [`PlanError`] if the native library cannot construct the expression.
    ///
    /// # Panics
    /// Panics if the native library reports success with a null handle.
    pub fn literal_float64(value: f64) -> Result<Self, PlanError> {
        native::Expression::literal_float64(value)
            .map(Self)
            .map_err(PlanError::from)
    }

    /// Convert between distinct Boolean, Int32, Int64, Float32 and Float64 types.
    /// NULL propagates. Floating-to-integer casts round ties to even. Range errors
    /// fail at execution; floating-point precision loss is allowed. Numeric to
    /// Boolean is false only for zero, including signed zero.
    ///
    /// # Errors
    /// Returns [`PlanError`] for an unsupported or same-type conversion.
    ///
    /// # Panics
    /// Panics if the native library reports success with a null handle.
    pub fn cast(&self, target: DataType) -> Result<Self, PlanError> {
        self.0
            .cast(target as u32)
            .map(Self)
            .map_err(PlanError::from)
    }

    /// Construct a non-null Boolean literal that can be used with any input.
    ///
    /// # Errors
    ///
    /// Returns [`PlanError`] if the native library cannot construct the expression.
    ///
    /// # Panics
    ///
    /// Panics if the native library reports success with a null handle. Debug builds
    /// also panic if it returns a handle on failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// use sirius::{DataType, Expression};
    ///
    /// let always = Expression::literal_boolean(true)?;
    /// assert_eq!(always.data_type(), DataType::Boolean);
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn literal_boolean(value: bool) -> Result<Self, PlanError> {
        native::Expression::literal_boolean(value)
            .map(Self)
            .map_err(PlanError::from)
    }
    /// Compare this expression (the left operand) with `right`. The result has
    /// Boolean type and evaluates to NULL if either operand is NULL. A literal can
    /// be compared with a column from any node.
    ///
    /// # Errors
    ///
    /// Returns [`PlanError::InvalidArgument`] for different operand types, ordered
    /// Boolean comparisons, columns from different input nodes, or an expression tree
    /// deeper than 256 levels.
    /// See [`PlanError`] for other failures.
    ///
    /// # Panics
    ///
    /// Panics if the native library reports success with a null handle. Debug builds
    /// also panic if it returns a handle on failure.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// use sirius::{Comparison, DataType, Expression};
    /// # use sirius::{Field, PlanNode, Schema};
    ///
    /// # let schema = Schema::new(&[Field { name: "id", data_type: DataType::Int64, nullable: false }])?;
    /// # let scan = PlanNode::scan_parquet("orders.parquet", &schema)?;
    /// let id = scan.column(0)?;
    /// let predicate = id.compare(Comparison::Greater, &Expression::literal_int64(10)?)?;
    /// assert_eq!(predicate.data_type(), DataType::Boolean);
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn compare(&self, op: Comparison, right: &Self) -> Result<Self, PlanError> {
        self.0
            .compare(op as u32, &right.0)
            .map(Self)
            .map_err(PlanError::from)
    }
    /// Return the type produced by evaluating the expression.
    ///
    /// # Panics
    ///
    /// Panics if the native library returns an unknown expression type.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// use sirius::{DataType, Expression};
    ///
    /// let ten = Expression::literal_int64(10)?;
    /// assert_eq!(ten.data_type(), DataType::Int64);
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn data_type(&self) -> DataType {
        DataType::from_native(self.0.data_type())
    }
    /// Return whether this expression may produce SQL NULL. A column inherits the
    /// nullability declared in its input schema.
    ///
    /// # Examples
    ///
    /// ```
    /// # use sirius_plan_builder as sirius;
    /// use sirius::Expression;
    ///
    /// assert!(!Expression::literal_int64(10)?.nullable());
    /// # Ok::<(), sirius::PlanError>(())
    /// ```
    pub fn nullable(&self) -> bool {
        self.0.nullable()
    }
}

impl From<native::Plan> for Plan {
    fn from(plan: native::Plan) -> Self {
        Self(plan)
    }
}

impl Plan {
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
    /// # use sirius_plan_builder as sirius;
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
        native::Plan::from_root(&root.0)
            .map(Self)
            .map_err(PlanError::from)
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
    /// # use sirius_plan_builder as sirius;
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
        PlanNode(self.0.root())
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
    /// # use sirius_plan_builder as sirius;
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

#[cfg(test)]
mod numeric_cast_tests {
    use super::*;

    #[test]
    fn numeric_literals_casts_and_schema_types_round_trip() {
        let values = [
            Expression::literal_boolean(true).unwrap(),
            Expression::literal_int32(3).unwrap(),
            Expression::literal_int64(4).unwrap(),
            Expression::literal_float32(0.1).unwrap(),
            Expression::literal_float64(0.2).unwrap(),
        ];
        let types = [
            DataType::Boolean,
            DataType::Int32,
            DataType::Int64,
            DataType::Float32,
            DataType::Float64,
        ];
        for (index, value) in values.iter().enumerate() {
            assert_eq!(value.data_type(), types[index]);
            assert!(!value.nullable());
            for target in types {
                if target == types[index] {
                    assert!(value.cast(target).is_err());
                } else {
                    assert_eq!(value.cast(target).unwrap().data_type(), target);
                }
            }
        }
        let fields = [Field {
            name: "single",
            data_type: DataType::Float32,
            nullable: true,
        }];
        let schema = Schema::new(&fields).unwrap();
        assert_eq!(schema.field(0).unwrap(), fields[0]);
    }
}
