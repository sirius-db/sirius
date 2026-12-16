//! Errors from decoding a plan, interpreting it, or constructing native plan nodes.

use sirius_plan_builder::PlanError;

/// A malformed/unsupported Substrait plan, or failure from the public Sirius API.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// Invalid protobuf encoding.
    Decode(prost::DecodeError),
    /// Unsupported or inconsistent plan semantics.
    Unsupported(&'static str),
    /// The public plan builder failed.
    Sirius(PlanError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(e) => e.fmt(f),
            Self::Unsupported(e) => f.write_str(e),
            Self::Sirius(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Decode(error) => Some(error),
            Self::Sirius(error) => Some(error),
            Self::Unsupported(_) => None,
        }
    }
}

impl From<PlanError> for Error {
    fn from(e: PlanError) -> Self {
        Self::Sirius(e)
    }
}

impl Error {
    /// Return [`Error::Unsupported`] with the given reason when a plan requirement fails.
    pub(crate) fn require(ok: bool, message: &'static str) -> Result<(), Self> {
        if ok {
            Ok(())
        } else {
            Err(Self::Unsupported(message))
        }
    }
}
