//! Phase 2 of the proof: the realisation of the steps.
//!
//! Every level of the descent holds a candidate (D, m, q) for its number n:
//! a curve with complex multiplication by D over Z/n has the order m.  The
//! step is realised by such a curve and a point of order m = k q, in Primo's
//! notation ([`crate::cert`]).  A root j of the class polynomial of D modulo
//! n is the j-invariant of the base curve, and the quadratic twist of the
//! base curve is reached through the abscissa t: with l = t^3 + a t + b, the
//! point (t l, l^2) lies on (a l^2, b l^3), which is the base curve when l
//! is a square modulo n and its quadratic twist otherwise.  So a base curve
//! gives two twists, of the orders n + 1 - w and n + 1 + w, with two
//! abscissas, and no square root is needed to find a point.
//!
//! D = -3 and D = -4 are special: j = 0 and 1728 have more twists, six and
//! four, of the orders n + 1 - w for the six (four) traces w that Cornacchia
//! offers.  They are the twists by powers of a non-square g (a non-cube too
//! for D = -3) of the curves (0, 1) and (1, 0), each with its quadratic
//! twist.
//!
//! The steps depend on their level only, so they are realised in parallel,
//! the largest numbers first.

use std::cmp::Reverse;

use dashu_base::{BitTest as _, Gcd};
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::{IBig, UBig};
use num_modular::ModularSymbols as _;

use crate::cert::{Curve, Step};
use crate::classpoly::ClassData;
use crate::disc::Disc;
use crate::downrun::Descent;
use crate::engine::{Engine, PointJob, PointOutcome, Twist};
use crate::error::EngineError;
use crate::progress::Journal;
use crate::rng::Rng;
use crate::scan::Candidate;

/// A realised step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Realised {
    /// The step.
    pub step: Step,
    /// The discriminant, for information.
    pub discriminant: i64,
    /// How long the realisation took.
    pub time: std::time::Duration,
}

/// Why a step could not be realised.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RealiseError {
    /// No twist has the order m, or the class polynomial gave no root: the
    /// candidate is given up on.
    Failed,
    /// A denominator was not invertible modulo n: the number is composite,
    /// with a proper factor when one turned up.
    Composite(Option<UBig>),
    /// The engine failed.
    Engine(EngineError),
}

/// Realises the candidate of the discriminant `disc` for `n`: the step that
/// proves n, provided its q is prime.
pub(crate) fn realise(
    n: &UBig,
    disc: &Disc,
    candidate: &Candidate,
    class: &ClassData,
    engine: &dyn Engine,
    rng: &mut Rng,
) -> Result<Realised, RealiseError> {
    let start = std::time::Instant::now();
    let d = disc.d;
    let ring = MontgomeryRepr::new(n.clone());
    // the base curves and what the certificate says of them
    let bases: Vec<(IBig, IBig, Curve)> = match d {
        -3 | -4 => {
            let g = generator(&ring, d, rng);
            if d == -3 {
                // y^2 = x^3 + g^i, i < 3
                [IBig::ONE, g.clone(), &g * &g].iter().map(|b| (IBig::ZERO, b.clone(), Curve::Ab { a: IBig::ZERO, b: b.clone() })).collect()
            } else {
                // y^2 = x^3 + g^i x, i < 2
                [IBig::ONE, g].iter().map(|a| (a.clone(), IBig::ZERO, Curve::Ab { a: a.clone(), b: IBig::ZERO })).collect()
            }
        }
        _ => {
            let sqrts: Vec<Montgomery<'_>> = candidate.sqrts.iter().map(|root| ring.reduce(root.clone())).collect();
            let j = class.root(&ring, disc, candidate.tower, &candidate.pstar, &sqrts, rng).map_err(|_| RealiseError::Failed)?;
            let factor = IBig::from(1728) - &j;
            // a = 3 j (1728 - j), b = 2 j (1728 - j)^2: a twist of j/(1728 - j)
            vec![(IBig::from(3) * &j * &factor, IBig::from(2) * &j * &factor * &factor, Curve::J(j.as_ibig().clone()))]
        }
    };
    for base in &bases {
        match realise_on(n, base, &candidate.m, &candidate.q, engine, rng) {
            Ok(step) => {
                return Ok(Realised { step, discriminant: d, time: start.elapsed() });
            }
            Err(RealiseError::Failed) => {}
            Err(error) => return Err(error),
        }
    }
    Err(RealiseError::Failed)
}

/// A generator g of the twists of the curves with j = 0 and 1728: a
/// non-square modulo the prime n, and a non-cube for D = -3.
fn generator(ring: &MontgomeryRepr, d: i64, rng: &mut Rng) -> IBig {
    let n = ring.reduce(1u8).modulus();
    let one = ring.reduce(1u8);
    loop {
        let g = rng.next_below(&n);
        if g.as_ibig().checked_jacobi(&n) != Some(-1) {
            continue;
        }
        // g^((n-1)/3) = 1 for a cube; n = 1 (mod 3) since -3 is a square modulo n
        if d == -3 {
            let third = (&n - UBig::ONE) / UBig::from(3u8);
            if ring.reduce(g.clone()).pow(&third) == one {
                continue;
            }
        }
        return g.as_ibig().clone();
    }
}

/// The step from the base curve (a, b, curve): its two twists, through a
/// square l and a non-square one, go to the engine.
fn realise_on(n: &UBig, base: &(IBig, IBig, Curve), m: &UBig, q: &UBig, engine: &dyn Engine, rng: &mut Rng) -> Result<Step, RealiseError> {
    let (a, b, curve) = base;
    let ring = MontgomeryRepr::new(n.clone());
    let mut twists = Vec::with_capacity(2);
    for character in [1, -1] {
        twists.push(Twist { a: a.clone(), b: b.clone(), t: abscissa(&ring, a, b, character, rng)? });
    }
    let job = PointJob { modulus: n, twists, m, q };
    match engine.check_order(&job, rng) {
        Ok(PointOutcome::Found(index)) => {
            let t = job.twists[index].t.clone();
            Ok(Step::Ec { s: m / q, w: n.as_ibig() + IBig::ONE - m.as_ibig(), curve: curve.clone(), t })
        }
        Ok(PointOutcome::WrongOrder) => Err(RealiseError::Failed),
        Ok(PointOutcome::Composite(factor)) => Err(RealiseError::Composite(factor)),
        Err(error) => Err(RealiseError::Engine(error)),
    }
}

/// A random abscissa t with l = t^3 + a t + b of the quadratic character
/// `character` (1 or -1) modulo the odd `n`; a proper factor of n when
/// l has one.
fn abscissa(ring: &MontgomeryRepr, a: &IBig, b: &IBig, character: i8, rng: &mut Rng) -> Result<UBig, RealiseError> {
    let n = ring.reduce(1u8).modulus();
    let (a, b) = (ring.reduce(a.clone()), ring.reduce(b.clone()));
    loop {
        let t = ring.reduce(rng.next_below(&n));
        let l = &(t.sqr() * &t) + &(a.clone() * &t) + &b;
        match l.residue().as_ibig().checked_jacobi(&n) {
            Some(symbol) if symbol == character => return Ok(t.residue()),
            // l = 0, or the other character
            Some(1) | Some(-1) => {}
            // gcd(l, n) > 1, and l < n: a proper factor of n
            Some(_) => return Err(RealiseError::Composite(Some(Gcd::gcd(&l.residue(), &n)))),
            None => return Err(RealiseError::Composite(None)),
        }
    }
}

/// The random choices of a level depend on the level and the seed only, not
/// on the thread that realises it or on the retries above.
fn level_rng(seed: u64, level: usize) -> Rng {
    Rng::from_seed(seed.wrapping_add((level as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
}

/// Realises the steps of the chain of `descent` (after
/// [`Descent::continue_from_last`] succeeded, every level has its
/// candidate): the result for each level, on `threads` threads; `None` for
/// the levels whose step is done already (`done`: a proof gone on with a
/// journal, [`crate::Progress`]).  Each step is written to the journal as
/// soon as it is realised.
pub(crate) fn realise_chain(
    descent: &Descent<'_, '_>,
    class: &ClassData,
    engine: &dyn Engine,
    seed: u64,
    threads: usize,
    done: &[bool],
    journal: Option<&Journal>,
) -> Vec<Option<Result<Realised, RealiseError>>> {
    let count = descent.levels.len();
    // the largest numbers first: they take the longest
    let mut order: Vec<usize> = (0..count).filter(|&level| !done[level]).collect();
    order.sort_unstable_by_key(|&level| Reverse(descent.levels[level].n.bit_len()));
    let realised = crate::par::map(order.len(), threads, |position| {
        let level = order[position];
        let current = &descent.levels[level];
        let candidate = current.candidate.as_ref().expect("a settled level");
        let disc = &descent.pool.data().discs[candidate.disc];
        let result = realise(&current.n, disc, candidate, class, engine, &mut level_rng(seed, level));
        if let (Some(journal), Ok(realised)) = (journal, &result) {
            journal.step(level, &realised.step);
        }
        result
    });
    let mut results = vec![None; count];
    for (position, result) in realised.into_iter().enumerate() {
        results[order[position]] = Some(result);
    }
    results
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::testutil::small_step;

    /// The two twists of the test step: the abscissa with l a square and the
    /// one with l a non-square.
    pub(crate) fn twists(step: &crate::testutil::SmallStep) -> [Twist; 2] {
        let curve = |t: u64| Twist { a: IBig::from(step.a as i64), b: IBig::from(step.b as i64), t: UBig::from(t) };
        [curve(step.square), curve(step.nonsquare)]
    }

    #[test]
    fn the_twists_of_a_small_step() {
        let mut rng = Rng::from_seed(23);
        for _ in 0..200 {
            // the random abscissas of the realisation have the characters asked for,
            // and the step verifies: its point has the order m
            let step = small_step(&mut rng);
            let n = UBig::from(step.n);
            let curve = Curve::Ab { a: IBig::from(step.a as i64), b: IBig::from(step.b as i64) };
            let base = (IBig::from(step.a as i64), IBig::from(step.b as i64), curve);
            let realised = realise_on(
                &n,
                &base,
                &UBig::from(step.order),
                &UBig::from(step.q),
                &crate::engine::CpuEngine,
                &mut rng,
            )
            .expect("one twist has the order");
            let Step::Ec { s, w, t, .. } = &realised else { panic!("not an elliptic curve step") };
            assert_eq!(s, &UBig::from(step.order / step.q));
            assert_eq!(w, &(IBig::from(step.n as i64) + IBig::ONE - IBig::from(step.order as i64)));
            assert!(t < &n);
            let certificate = crate::Certificate { n: n.clone(), steps: vec![realised], discriminants: vec![0] };
            crate::verify::verify(&n, &certificate).unwrap();
        }
    }

    #[test]
    fn a_point_on_the_quadratic_twist_only() {
        // the two twists of a job, with the abscissa of the right one first and last
        let mut rng = Rng::from_seed(29);
        let step = small_step(&mut rng);
        let [square, nonsquare] = twists(&step);
        let n = UBig::from(step.n);
        let (m, q) = (UBig::from(step.order), UBig::from(step.q));
        for (twists, expected) in [(vec![square.clone(), nonsquare.clone()], 0), (vec![nonsquare, square], 1)] {
            let job = PointJob { modulus: &n, twists, m: &m, q: &q };
            assert_eq!(crate::engine::CpuEngine.check_order(&job, &mut rng), Ok(PointOutcome::Found(expected)));
        }
        let job = PointJob { modulus: &n, twists: vec![Twist { a: IBig::ZERO, b: IBig::ZERO, t: UBig::ZERO }], m: &m, q: &q };
        assert_eq!(crate::engine::CpuEngine.check_order(&job, &mut rng), Ok(PointOutcome::WrongOrder));
    }

    #[test]
    fn a_composite_modulus_is_recognised() {
        // n = p q with a point of order m modulo p only: the order check must
        // not accept the twist, and reports the factor when one turns up
        let mut rng = Rng::from_seed(31);
        for _ in 0..20 {
            let step = small_step(&mut rng);
            let n = &UBig::from(step.n) * &crate::point::tests::prime(&mut rng, 64);
            let [twist, _] = twists(&step);
            let (m, q) = (UBig::from(step.order), UBig::from(step.q));
            let job = PointJob { modulus: &n, twists: vec![twist], m: &m, q: &q };
            match crate::engine::CpuEngine.check_order(&job, &mut rng) {
                Ok(PointOutcome::Composite(Some(factor))) => {
                    assert!(factor > UBig::ONE && factor < n && (&n % &factor).is_zero());
                }
                Ok(PointOutcome::Composite(None)) | Ok(PointOutcome::WrongOrder) => {}
                other => panic!("the composite modulus was accepted: {other:?}"),
            }
        }
    }

    #[test]
    fn levels_are_independent() {
        // the chain of a small prime: every level is realised, and the steps
        // verify together
        let n = UBig::from(10u8).pow(100) + UBig::from(267u32);
        let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &crate::ProveOptions::default().params, None);
        let mut descent = Descent::new(&n, &pool, tdivexp, 1, crate::params::MAX_TRIES);
        descent.continue_from_last().unwrap();
        let count = descent.levels.len();
        let class = ClassData::new();
        for threads in [1usize, 3, 64] {
            let results = realise_chain(&descent, &class, &crate::engine::CpuEngine, 5, threads, &vec![false; descent.levels.len()], None);
            assert_eq!(results.len(), count);
            let steps: Vec<Step> = results.into_iter().map(|result| result.expect("realised on the threads").expect("realised").step).collect();
            let certificate = crate::Certificate { n: n.clone(), steps, discriminants: Vec::new() };
            crate::verify::verify(&n, &certificate).unwrap();
        }
    }
}
