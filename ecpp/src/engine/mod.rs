//! The engines of the prover: what checks that a curve has the order m of a
//! step, by multiplying points, and what does the modular powers of the
//! descent.
//!
//! The arithmetic of a step is the verifier's ([`crate::point`]); an engine
//! only decides where it runs: the CPU, or with the `gpu` feature the ladders
//! of dashu-monty-cuda ([`GpuEngine`]), which take the checks of many steps
//! together; it also says what it is, for the log, and where it runs, for the
//! estimate of the time a proof has left ([`crate::eta`]).  The same for the two powers of the descent, the Miller–Rabin
//! round to base 2 of the cofactors of a level and the square roots modulo
//! its number: on the CPU thread by thread, or in one batch on the power
//! kernel of the GPU.  Both give what the CPU gives, so the certificate never
//! depends on an engine being right: [`crate::prove`] verifies what it
//! returns.

use std::sync::{Mutex, OnceLock};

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

    /// What the engine is, for the log: `cpu`, or the GPU with its number.
    fn describe(&self) -> String {
        "engine".to_string()
    }

    /// The name of the GPU, the spaces in it underscores, as the log keeps
    /// it; `None` without one.
    fn device(&self) -> Option<String> {
        None
    }

    /// The name of the GPU, as the driver says it; `None` without one.
    /// What a certificate's hardware line says ([`crate::ProofStats`]).
    fn device_name(&self) -> Option<String> {
        None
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

/// From this many bits on, [`EngineChoice::Auto`] takes the GPU.  Below, the
/// descent is the remainder trees' ([`crate::nt::trees`]), which stay on the
/// threads whatever the engine, and opening the GPU costs more than its
/// powers save: on 24 threads, with two primes of each size, the GPU engine
/// took 15 to 18 per cent longer at 1000 bits, 3 to 18 at 2000, and from
/// 3000 on it is ahead (5 to 27 per cent at 3000, 15 to 18 at 4096, and
/// 1.8 times at 5000, with the alternating schedule).
///
/// It was 8192 when the GPU took the order checks only: then a proof below
/// had nothing to gain from the card.  Since the GPU takes the descent's
/// powers too, a proof on `auto` of 6646 bits ran on the CPU for 168 s
/// where the GPU takes 44.
pub const AUTO_GPU_BITS: usize = 3000;

/// How many proofs on `auto` may be on one GPU: a proof leaves most of a
/// card idle, and the cores limit before the cards do (PLAN-SCHDULE.md, 5).
const SLOTS: usize = 2;

/// The slot in a card that [`EngineChoice::Auto`] holds in this process, if
/// any: one per process, let go of when it ends.
#[cfg(feature = "gpu")]
static CARD: OnceLock<Mutex<Option<(usize, std::fs::File)>>> = OnceLock::new();

/// The card [`EngineChoice::Auto`] takes, and the slot held in it: the first
/// card of the `count` there are that has a slot left, by the lock files of
/// `dir`.  `None` when there is none, or when no slot can be kept (the
/// directory cannot be written): the first card is taken then, as it was
/// before there were slots.
#[cfg(all(feature = "gpu", target_os = "linux"))]
fn take_card(count: usize, dir: &std::path::Path) -> Option<(usize, std::fs::File)> {
    for ordinal in 0..count {
        for slot in 0..SLOTS {
            let path = dir.join(format!("gpu{ordinal}-{slot}.lock"));
            let file = std::fs::File::options().read(true).write(true).create(true).truncate(false).open(&path).ok()?;
            if file.try_lock().is_ok() {
                return Some((ordinal, file));
            }
        }
    }
    None
}

/// [`take_card`] where the slots of the user are kept: a directory of the
/// temporary directory, made if it is not there.
#[cfg(all(feature = "gpu", target_os = "linux"))]
fn take_a_card() -> Option<(usize, std::fs::File)> {
    use std::os::unix::fs::MetadataExt as _;
    // whose slots: the user, by the owner of this process
    let user = std::fs::metadata("/proc/self").ok()?.uid();
    let dir = std::env::temp_dir().join(format!("dashu-ecpp-{user}"));
    std::fs::create_dir_all(&dir).ok()?;
    let count = dashu_monty_cuda::Device::count().unwrap_or(0);
    take_card(count, &dir)
}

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
    // Several proofs of the user on `auto` (one to a process) share the cards
    // out between them by lock files: the first card with a slot free is
    // this process's from then on.  A card named by `gpu`K` is not shared
    // out.
    #[cfg(target_os = "linux")]
    let ordinal = {
        let mut held = CARD.get_or_init(|| Mutex::new(None)).lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if held.is_none() {
            *held = take_a_card();
        }
        held.as_ref().map(|(ordinal, _)| *ordinal).unwrap_or(0)
    };
    #[cfg(not(target_os = "linux"))]
    let ordinal = 0;
    GpuEngine::new(ordinal).map(|gpu| Box::new(gpu) as Box<dyn Engine>).unwrap_or_else(|_| Box::new(CpuEngine))
}

#[cfg(all(test, feature = "gpu", target_os = "linux"))]
mod cards {
    use super::*;

    #[test]
    fn the_cards_are_shared_out() {
        // Two slots a card, the cards in order; a card none of whose slots
        // is free is passed over, and the slots are let go of with the files.
        let dir = std::env::temp_dir().join(format!("dashu-ecpp-cards-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(take_card(2, &dir).is_none());
        std::fs::create_dir_all(&dir).unwrap();
        let held: Vec<(usize, std::fs::File)> = (0..5).filter_map(|_| take_card(2, &dir)).collect();
        let cards: Vec<usize> = held.iter().map(|&(ordinal, _)| ordinal).collect();
        assert_eq!(cards, [0, 0, 1, 1]);
        drop(held);
        assert_eq!(take_card(1, &dir).map(|(ordinal, _)| ordinal), Some(0));
        assert!(take_card(0, &dir).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

#[cfg(not(feature = "gpu"))]
fn gpu(_ordinal: usize) -> Result<Box<dyn Engine>, EngineError> {
    Err(EngineError("this build has no GPU engine: the gpu feature is off".to_string()))
}

#[cfg(feature = "gpu")]
fn gpu(ordinal: usize) -> Result<Box<dyn Engine>, EngineError> {
    Ok(Box::new(GpuEngine::new(ordinal)?))
}
