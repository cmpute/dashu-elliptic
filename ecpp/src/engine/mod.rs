//! The engines of the prover: what checks that a curve has the order m of a
//! step, by multiplying points.
//!
//! The arithmetic of a step is the verifier's ([`crate::point`]); an engine
//! only decides where it runs.  The certificate never depends on an engine
//! being right: [`crate::prove`] verifies what it returns.

use crate::error::EngineError;
use crate::rng::Rng;
use crate::{IBig, UBig};

mod cpu;
pub use cpu::CpuEngine;

/// A curve to try for a step, in Primo's notation: the base curve
/// y^2 = x^3 + a x + b, and the abscissa t.  The point is (t l, l^2) on the
/// twist (a l^2, b l^3) of the base curve by l = t^3 + a t + b, which is the
/// base curve itself when l is a square modulo n and its quadratic twist
/// otherwise.  So the two twists of a base curve are two abscissas.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Twist {
    /// The coefficient a of the base curve.
    pub a: IBig,
    /// The coefficient b of the base curve.
    pub b: IBig,
    /// The abscissa t.
    pub t: UBig,
}

/// One order check: the twists share the modulus and the order looked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PointJob<'a> {
    /// The odd probable prime n.
    pub modulus: &'a UBig,
    /// The curves to try.
    pub twists: Vec<Twist>,
    /// The order m of the curve looked for.
    pub m: &'a UBig,
    /// Its cofactor removed: m = k q with q prime, and k = m / q.
    pub q: &'a UBig,
}

/// What an engine found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PointOutcome {
    /// The point of `twists[index]` has the order m: [m]P = O and [k]P ≠ O,
    /// with every denominator invertible modulo n.
    Found(usize),
    /// No twist has the order m.
    WrongOrder,
    /// A denominator was not invertible modulo n.  A prime n excludes this,
    /// so n is composite; with a proper factor when one turned up.
    Composite(Option<UBig>),
}

/// Checks the order of the curves of a step.
pub trait Engine: Send + Sync {
    /// Which of the twists has the order m, the twists of `job` being taken
    /// as independent of each other.  The point of a twist with
    /// l = t^3 + a t + b = 0 modulo n is skipped.
    fn check_order(&self, job: &PointJob<'_>, rng: &mut Rng) -> Result<PointOutcome, EngineError>;
}

/// The engine of a proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngineChoice {
    /// The CPU, and the GPU by the size of the steps when the `gpu` feature
    /// is built in.
    Auto,
    /// The CPU only.
    Cpu,
    /// The GPU number `ordinal` only.
    Gpu { ordinal: usize },
}

/// The engine for a proof.
pub(crate) fn engine(choice: &EngineChoice) -> Result<Box<dyn Engine>, EngineError> {
    match choice {
        EngineChoice::Auto | EngineChoice::Cpu => Ok(Box::new(CpuEngine)),
        EngineChoice::Gpu { .. } => Err(EngineError("this build has no GPU engine: the gpu feature is off".to_string())),
    }
}
