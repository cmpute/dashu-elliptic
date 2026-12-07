//! Elliptic curve primality proving (ECPP) on [dashu-int].
//!
//! [`prove`] takes a probable prime and returns a [`Certificate`] that
//! [`verify`] checks on the CPU.  The certificate is written and read in the
//! text format of Primo (`Format=4`), without the signature Primo adds;
//! certificates written by Primo are verified as they are, with their N-1
//! and N+1 steps.
//!
//! The algorithm is FLINT's `ecpp` module (see NOTICE), scheduled in two
//! phases as in Enge's CM library: a serial descent that fixes the
//! parameters of every step, then the realisation of all the steps, which
//! are independent of each other and run in parallel.
//!
//! There is a CPU engine only ([`EngineChoice::Gpu`] is an error), and the
//! descent by Kummer theory of FLINT is not implemented: every level of a
//! class field tower is descended by polynomial powers.
//!
//! Big integers are [`UBig`].  Everything the prover does is checked by the
//! verifier before [`prove`] returns, so the correctness of a certificate
//! never depends on the numerics of the class polynomials or on the
//! point-multiplication engine.

pub use dashu_int::{IBig, UBig};

pub mod cert;
mod classpoly;
mod disc;
pub mod downrun;
pub mod engine;
pub mod error;
pub mod nt;
mod par;
mod params;
mod point;
mod poly;
mod prove;
pub mod qfb;
mod realise;
mod rng;
#[cfg(test)]
mod testutil;
mod scan;
mod verify;

pub use cert::{Certificate, Curve, PrimoInfo, Step};
pub use downrun::{Descent, GaveUp, Level, Primorials};
pub use engine::{Engine, EngineChoice, PointJob, PointOutcome, Twist};
pub use error::{EngineError, ParseError, ProveError, VerifyError};
pub use params::tune;
pub use prove::{is_prime, prove, Params, ProveOptions};
pub use rng::Rng;
pub use scan::{cornacchia, Candidate, Pool, Primorial, Scan};
pub use verify::{verify, verify_with_threads};
