use std::fmt;

/// Everything that can go wrong.
///
/// Errors of the CUDA driver are reported by the call that trips them, or by
/// the first later call on the same device if the GPU raised them
/// asynchronously (an out-of-bounds access, for instance); such errors stick
/// to the context until the process ends.
#[derive(Debug)]
pub enum Error {
    /// The CUDA driver returned an error.
    Driver(cudarc::driver::DriverError),
    /// The driver is of an older CUDA major release than the toolkit the
    /// kernels were built with.  No kernel was loaded: older drivers crash on
    /// such images instead of returning an error.  Put a newer driver first
    /// in `LD_LIBRARY_PATH` (the CUDA compat package has one), or build with
    /// a matching toolkit.
    DriverTooOld {
        /// The version of the driver.
        driver: u32,
        /// The version of the toolkit.
        toolkit: u32,
    },
    /// The kernels were not built for the architecture of this GPU.
    NoBinaryForDevice {
        /// (major, minor) of the GPU.
        compute_capability: (i32, i32),
        /// The architectures the kernels were built for.
        compiled_for: Vec<u32>,
    },
    /// The modulus is even (zero included): Montgomery arithmetic needs an
    /// odd modulus.  Remove the factor 2 on the host first.
    EvenModulus,
    /// The modulus needs more limbs than the shape holds.
    ModulusTooLarge {
        /// Bits in the modulus.
        bits: usize,
        /// Bits the shape holds.
        max_bits: usize,
    },
    /// A value passed to the ring is not below the modulus.
    ValueNotReduced {
        /// Where the value is in the batch.
        index: usize,
    },
    /// A batch was empty.
    EmptyBatch,
    /// The ring has several moduli, and the batch has more instances than
    /// it holds moduli for: its [`capacity`](crate::MontgomeryRing::capacity).
    BatchTooLarge {
        /// Instances in the batch.
        len: usize,
        /// Instances the ring holds moduli for.
        max: usize,
    },
    /// Two operands of one operation have different lengths.
    LengthMismatch {
        /// The length of the first operand.
        a: usize,
        /// The length of the second.
        b: usize,
    },
    /// A buffer belongs to another ring.
    RingMismatch,
    /// There are no kernels for this shape: it is outside the ranges of the
    /// compiled profile, or not a shape at all.
    ShapeUnavailable {
        /// Threads per instance asked for.
        tpi: u32,
        /// Limbs per thread asked for.
        l: u32,
    },
    /// The shape has no ladder kernels: they are built for at most
    /// `max_l` limbs per thread.  Take a shape with fewer limbs per thread
    /// (more threads), or build with a larger `DASHU_MONTY_CUDA_LADDER_MAX_L`.
    LadderUnavailable {
        /// Threads per instance of the shape.
        tpi: u32,
        /// Limbs per thread of the shape.
        l: u32,
        /// Limbs per thread the ladders were built up to.
        max_l: u32,
    },
    /// A kernel is missing from its module: the build and the crate do not
    /// match.
    KernelNotFound(String),
    /// A modulus of a ring of the transform family
    /// ([`Family::Nmul`](crate::shape::Family::Nmul)) shares a factor with
    /// 2^(b D) - 1, the modulus of its products, so the family cannot
    /// compute with it.  Another digit size may do
    /// ([`Shape::nmul`](crate::Shape::nmul)), or a schoolbook shape.
    TransformNotCoprime {
        /// Bits in the modulus.
        bits: usize,
    },
    /// The modulus is too small for a shape of the transform family: its
    /// kernels estimate quotients from the top four digits of N, so N has
    /// to have four.
    ModulusTooSmall {
        /// Bits in the modulus.
        bits: usize,
        /// Bits it has to have at least.
        min_bits: usize,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Error::DriverTooOld { driver, toolkit } => write!(
                f,
                "the CUDA driver is {}.{:02}, older than the toolkit the kernels were built with ({}.{:02}); \
                 no kernel was loaded. Put a driver of at least toolkit version {}.0 first in LD_LIBRARY_PATH \
                 (a CUDA compat package has one), or build with a matching toolkit",
                driver / 1000,
                driver % 1000,
                toolkit / 1000,
                toolkit % 1000,
                toolkit / 1000,
            ),
            Error::NoBinaryForDevice { compute_capability: (maj, min), compiled_for } => write!(
                f,
                "no kernel for a GPU of compute capability {maj}.{min}; built for {}",
                list(compiled_for),
            ),
            Error::EvenModulus => write!(f, "the modulus must be odd"),
            Error::ModulusTooLarge { bits, max_bits } => {
                write!(f, "a {bits}-bit modulus does not fit a shape of {max_bits} bits")
            }
            Error::ValueNotReduced { index } => {
                write!(f, "value {index} of the batch is not below the modulus")
            }
            Error::EmptyBatch => write!(f, "the batch is empty"),
            Error::BatchTooLarge { len, max } => write!(
                f,
                "a batch of {len} instances is more than the {max} this ring holds moduli for \
                 (its capacity)"
            ),
            Error::LengthMismatch { a, b } => {
                write!(f, "operand lengths differ: {a} and {b}")
            }
            Error::RingMismatch => write!(f, "the buffer belongs to another ring"),
            Error::ShapeUnavailable { tpi, l } => {
                write!(f, "no kernels for {tpi} threads per instance and {l} limbs per thread")
            }
            Error::LadderUnavailable { tpi, l, max_l } => write!(
                f,
                "no ladder kernels for {tpi} threads per instance and {l} limbs per thread \
                 (they are built for at most {max_l}); take a shape with more threads, \
                 or build with a larger DASHU_MONTY_CUDA_LADDER_MAX_L"
            ),
            Error::KernelNotFound(name) => write!(f, "kernel {name} missing from its module"),
            Error::TransformNotCoprime { bits } => write!(
                f,
                "a {bits}-bit modulus shares a factor with 2^(b D) - 1, the modulus of the \
                 transforms: the transform family cannot compute with it"
            ),
            Error::ModulusTooSmall { bits, min_bits } => {
                write!(f, "a {bits}-bit modulus is below the {min_bits} a shape of the transform family needs")
            }
        }
    }
}

fn list(xs: &[u32]) -> String {
    xs.iter()
        .map(|a| format!("{}.{}", a / 10, a % 10))
        .collect::<Vec<_>>()
        .join(", ")
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Driver(e) => Some(e),
            _ => None,
        }
    }
}

impl From<cudarc::driver::DriverError> for Error {
    fn from(e: cudarc::driver::DriverError) -> Self {
        Error::Driver(e)
    }
}
