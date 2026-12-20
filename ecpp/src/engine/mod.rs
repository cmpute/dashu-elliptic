//! The engines of the prover: what checks that a curve has the order m of a
//! step, by multiplying points, and what does the modular powers of the
//! descent.
//!
//! The arithmetic of a step is the verifier's ([`crate::point`]); an engine
//! only decides where it runs: the CPU, or with the `gpu` feature the ladders
//! of dashu-monty-cuda ([`GpuEngine`]), which take the checks of many steps
//! together.  The same for the two powers of the descent, the Miller–Rabin
//! round to base 2 of the cofactors of a level and the square roots modulo
//! its number: on the CPU thread by thread, or in one batch on the power
//! kernel of the GPU.  Both give what the CPU gives, so the certificate never
//! depends on an engine being right: [`crate::prove`] verifies what it
//! returns.

use crate::error::EngineError;
use crate::nt::bpsw::strong_probable_prime_to_base_2;
use crate::par;
use crate::rng::Rng;
use crate::{IBig, UBig};

mod cpu;
#[cfg(feature = "gpu")]
mod gpu;
pub use cpu::CpuEngine;
#[cfg(feature = "gpu")]
pub use gpu::GpuEngine;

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

    /// [`check_order`](Self::check_order) on every job of a batch, the
    /// outcome of each in the order of the jobs.  An engine for which many
    /// checks together cost less than one by one runs them together here
    /// and says so by [`batches`](Self::batches).
    fn check_orders(&self, jobs: &[PointJob<'_>], rngs: &mut [Rng]) -> Result<Vec<PointOutcome>, EngineError> {
        assert_eq!(jobs.len(), rngs.len(), "one generator for every job");
        jobs.iter().zip(rngs.iter_mut()).map(|(job, rng)| self.check_order(job, rng)).collect()
    }

    /// Whether [`check_orders`](Self::check_orders) is worth being given
    /// every check there is at once: the prover then prepares all the curves
    /// of its steps before asking for any outcome.  The jobs are independent,
    /// so the outcomes are the same either way.
    fn batches(&self) -> bool {
        false
    }

    /// [`strong_probable_prime_to_base_2`](crate::nt::bpsw::strong_probable_prime_to_base_2)
    /// of every odd `ns`, on `threads` threads: the Miller–Rabin round the
    /// scan tests a level's cofactors with.
    fn probable_to_base_2(&self, ns: &[&UBig], threads: usize) -> Vec<bool> {
        par::map(ns.len(), threads, |i| strong_probable_prime_to_base_2(ns[i]))
    }

    /// How many of `count` cofactors of about `bits` bits the scan is to
    /// hand [`probable_to_base_2`](Self::probable_to_base_2) in one round
    /// when it wants the first probable prime of them.  The scan goes through
    /// a level's cofactors in the order of their score and stops at the round
    /// that finds one: a core an instance, that is `threads` at a time.  An
    /// engine whose round costs the same for many instances as for few takes
    /// them all, and is through in fewer rounds; what it answers is the same
    /// either way, the cofactors being in the order of their score.
    fn power_batch(&self, _count: usize, _bits: usize, threads: usize) -> usize {
        threads
    }

    /// The square roots of `values` modulo the odd `n`, each the smaller of
    /// the two roots when there are any, on `threads` threads: what
    /// dashu-int's `SqrtPlan` answers for each.  A root is had only when its
    /// square is the value (a composite `n` may have none), `None` for a
    /// value that is not a unit, a non-residue, or has no root.
    fn square_roots(&self, n: &UBig, values: &[IBig], threads: usize) -> Vec<Option<UBig>> {
        let ring = dashu_int::monty::MontgomeryRepr::new(n.clone());
        let plan = ring.sqrt_plan();
        par::map(values.len(), threads, |i| plan.sqrt(ring.reduce(values[i].clone())).map(|root| root.residue()))
    }
}

/// From this many bits on, [`EngineChoice::Auto`] takes the GPU: below, one
/// order check costs more on the GPU than on a CPU core, and opening the
/// GPU more than all the checks of a small proof (PLAN.md, the record of
/// the GPU engine).
pub const AUTO_GPU_BITS: usize = 8192;

/// The engine of a proof.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum EngineChoice {
    /// For a number of at least [`AUTO_GPU_BITS`] bits, the first GPU when
    /// the `gpu` feature is built in and there is one; else the CPU.
    #[default]
    Auto,
    /// The CPU only.
    Cpu,
    /// The GPU number `ordinal` only.
    Gpu { ordinal: usize },
}

impl std::fmt::Display for EngineChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineChoice::Auto => write!(f, "auto"),
            EngineChoice::Cpu => write!(f, "cpu"),
            EngineChoice::Gpu { ordinal } => write!(f, "gpu{ordinal}"),
        }
    }
}

impl EngineChoice {
    /// The choice named on the command line: `auto`, `cpu`, `gpu` (the
    /// first GPU) or `gpu` followed by a number.
    pub fn parse(name: &str) -> Option<Self> {
        let choice = match name {
            "auto" => EngineChoice::Auto,
            "cpu" => EngineChoice::Cpu,
            "gpu" => EngineChoice::Gpu { ordinal: 0 },
            other => EngineChoice::Gpu { ordinal: other.strip_prefix("gpu")?.parse().ok()? },
        };
        Some(choice)
    }
}

/// The engine for a proof of a number of `bits` bits.
pub(crate) fn engine(choice: &EngineChoice, bits: usize) -> Result<Box<dyn Engine>, EngineError> {
    match choice {
        EngineChoice::Auto => Ok(auto(bits)),
        EngineChoice::Cpu => Ok(Box::new(CpuEngine)),
        EngineChoice::Gpu { ordinal } => gpu(*ordinal),
    }
}

/// What [`EngineChoice::Auto`] is for a number of `bits` bits.
#[cfg(not(feature = "gpu"))]
fn auto(_bits: usize) -> Box<dyn Engine> {
    Box::new(CpuEngine)
}

#[cfg(feature = "gpu")]
fn auto(bits: usize) -> Box<dyn Engine> {
    // a machine without a usable GPU is not an error: the CPU does
    if bits < AUTO_GPU_BITS {
        return Box::new(CpuEngine);
    }
    GpuEngine::new(0).map(|gpu| Box::new(gpu) as Box<dyn Engine>).unwrap_or_else(|_| Box::new(CpuEngine))
}

#[cfg(not(feature = "gpu"))]
fn gpu(_ordinal: usize) -> Result<Box<dyn Engine>, EngineError> {
    Err(EngineError("this build has no GPU engine: the gpu feature is off".to_string()))
}

#[cfg(feature = "gpu")]
fn gpu(ordinal: usize) -> Result<Box<dyn Engine>, EngineError> {
    Ok(Box::new(GpuEngine::new(ordinal)?))
}
