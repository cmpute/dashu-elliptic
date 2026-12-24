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
//! are independent of each other and run in parallel.  For a large number
//! the second phase begins while the first goes on, each step as soon as its
//! level is settled, on the threads the descent leaves
//! ([`Schedule::Alternating`]); the certificate is the same.  The discriminant
//! pool has sizes ([`shape`]), made as the scans need them: a level of the
//! descent that has no candidate in the size its scan sees goes back, and
//! then has the scan see the next size, instead of the descent starting
//! over.
//!
//! The point multiplications of the prover are done by an
//! [`engine::Engine`]: the CPU ([`engine::CpuEngine`]), or with the `gpu`
//! feature the GPU ([`engine::GpuEngine`]), which takes the order checks of
//! the base curves of a step in one batch; [`EngineChoice::Auto`] picks by
//! the size of the number.  The levels of a class field tower are descended by Kummer
//! theory where that pays, from [`params::KUMMER_BITS`] on, and else by
//! the powers of the polynomial, carried by integer products
//! (`poly::kron.rs`) from 256 bits on in a degree of 5 or more.
//!
//! The class polynomial data can be kept in a directory between the proofs
//! ([`ProveOptions::cache_dir`]), and the progress of a proof in a file, so
//! that an interrupted proof is resumed where it stopped
//! ([`ProveOptions::progress`], [`descend`]).
//!
//! A proof reports itself: a progress line on the terminal
//! ([`ProveOptions::progress_bar`]), a log file with the time of every level
//! and phase ([`ProveOptions::log`]), or the lines of a verbose proof.
//!
//! Big integers are [`UBig`].  Everything the prover does is checked by the
//! verifier before [`prove`] returns, so the correctness of a certificate
//! never depends on the numerics of the class polynomials or on the
//! point-multiplication engine.

pub use dashu_int::{IBig, UBig};

/// The version of the crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The commit of the checkout the crate was built from, `-dirty` when it had
/// changes, `unknown` when git was not there at the build.  A log file tells
/// it with the version.
pub const COMMIT: &str = env!("DASHU_ECPP_COMMIT");

pub mod cert;
mod classpoly;
mod disc;
pub mod downrun;
mod eta;
pub mod engine;
pub mod error;
pub mod nt;
mod par;
mod params;
mod point;
mod poly;
mod progress;
mod prove;
mod realise;
mod report;
mod rng;
mod schedule;
#[cfg(test)]
mod testutil;
mod scan;
mod verify;

pub use cert::{Certificate, Curve, PrimoInfo, PrimoTimes, Step};
pub use downrun::{Descent, GaveUp, Level, Primorials};
pub use engine::{Engine, EngineChoice, PointJob, PointOutcome, Twist};
pub use error::{EngineError, ParseError, ProveError, VerifyError};
pub use params::tune;
pub use progress::{Choice, Journal, Progress, ProgressLevel};
pub use prove::{descend, is_prime, prove, prove_with_stats, Params, ProveOptions, ProofStats, Schedule, ALTERNATE_BITS};
pub use rng::Rng;
pub use scan::{cornacchia, shape, Candidate, Pool, PoolData, Primorial, Scan, Shape};
pub use verify::{verify, verify_timed, verify_timed_in, verify_with_threads};
/// The engine of a choice, for a proof or a verification built by hand:
/// [`EngineChoice::Cpu`] is the host's engine, and `auto` the first GPU for
/// a number of [`crate::engine::AUTO_GPU_BITS`] bits or more when there is
/// one.  The steps of a proof or a verification run on it.
pub fn open_engine(choice: &EngineChoice, bits: usize) -> Box<dyn Engine + 'static> {
    // a GPU that does not open falls back to the host: a verification never
    // fails because there was no engine
    engine::engine(choice, bits).unwrap_or_else(|_| Box::new(crate::engine::CpuEngine))
}
