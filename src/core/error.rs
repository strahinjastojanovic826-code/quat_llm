use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuatError {
    DimensionMismatch { expected: usize, got: usize },
    EmptyInput,
    InvalidPointer,
    NullPointer,
    AllocationFailed,
    InvalidData(String),
}

impl fmt::Display for QuatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QuatError::DimensionMismatch { expected, got } => {
                write!(f, "Dimension mismatch: expected {}, got {}", expected, got)
            }
            QuatError::EmptyInput => write!(f, "Empty input provided"),
            QuatError::InvalidPointer => write!(f, "Invalid pointer provided"),
            QuatError::NullPointer => write!(f, "Null pointer provided"),
            QuatError::AllocationFailed => write!(f, "Allocation failed"),
            QuatError::InvalidData(msg) => write!(f, "Invalid data: {}", msg),
        }
    }
}

impl std::error::Error for QuatError {}

pub type Result<T> = std::result::Result<T, QuatError>;