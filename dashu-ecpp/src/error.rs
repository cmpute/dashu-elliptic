//! Errors of the prover, the verifier and the certificate reader.

use std::fmt;

use crate::UBig;

/// Why no proof could be produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProveError {
    /// `n` was proved composite, with a proper factor if one was found.
    Composite(Option<UBig>),
    /// No certificate was found: the discriminant pool is exhausted at its
    /// largest size.
    GaveUp,
    /// A certificate built by the prover failed its own verification.
    /// This must not happen; please report it as a bug.
    VerificationFailed(VerifyError),
    /// The point-multiplication engine failed.
    Engine(EngineError),
    /// The directory of the class data cache cannot be used.
    Cache(String),
    /// The progress file cannot be used: it is damaged, or it is the
    /// progress of another number or of other parameters.
    Progress(String),
}

/// Why a certificate does not prove that `n` is prime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyError {
    /// The chain does not start at `n`, or is not consecutive.
    Chain {
        /// The step whose number is not the one the previous step leads to
        /// (0 when the first step is at fault).
        step: usize,
    },
    /// The step does not prove its number.
    Step {
        /// Index of the step, from 0.
        step: usize,
        /// Which condition failed.
        reason: &'static str,
    },
    /// The chain does not end in a prime below 2^64.
    Endpoint,
}

/// A certificate that is not a Primo `Format=4` file, or is damaged.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    /// The line the error is on, from 1; `None` when the file ended too early.
    pub line: Option<usize>,
    /// What is wrong.
    pub message: String,
}

impl ParseError {
    pub(crate) fn new(line: Option<usize>, message: impl Into<String>) -> Self {
        Self {
            line,
            message: message.into(),
        }
    }
}

/// A point-multiplication engine could not do its work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError(pub String);

impl fmt::Display for ProveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Composite(None) => write!(f, "the number is composite"),
            Self::Composite(Some(p)) => write!(f, "the number is composite: it is divisible by {p}"),
            Self::GaveUp => write!(f, "no certificate was found"),
            Self::VerificationFailed(e) => write!(f, "internal error: the certificate built by the prover does not verify ({e})"),
            Self::Engine(e) => write!(f, "engine failure: {}", e.0),
            Self::Cache(path) => write!(f, "the cache directory cannot be used: {path}"),
            Self::Progress(message) => write!(f, "the progress file cannot be used: {message}"),
        }
    }
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Chain { step: 0 } => write!(f, "the first step is not for the certified number"),
            Self::Chain { step } => write!(f, "step {step} is not for the number step {} leads to", step - 1),
            Self::Step { step, reason } => write!(f, "step {step} is invalid: {reason}"),
            Self::Endpoint => write!(f, "the chain does not end in a prime below 2^64"),
        }
    }
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.line {
            Some(line) => write!(f, "line {line}: {}", self.message),
            None => write!(f, "unexpected end of file: {}", self.message),
        }
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for ProveError {}
impl std::error::Error for VerifyError {}
impl std::error::Error for ParseError {}
impl std::error::Error for EngineError {}

impl From<VerifyError> for ProveError {
    fn from(e: VerifyError) -> Self {
        Self::VerificationFailed(e)
    }
}

impl From<EngineError> for ProveError {
    fn from(e: EngineError) -> Self {
        Self::Engine(e)
    }
}
