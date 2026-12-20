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
//! the largest numbers first; and the order checks of all of them can go to
//! the engine together (a GPU takes them in one batch).
//!
//! The realisation begins with what the scan of each level left out: the
//! strong Lucas test of its cofactor, the second half of the Baillie–PSW
//! test.  A level tests cofactors by the hundred and all but a few fail the
//! first half there; the second is run here, once for the one cofactor of
//! each level that the chain keeps, all the levels at once.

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
use crate::nt::bpsw::strong_lucas_probable_prime;
use crate::progress::Journal;
use crate::report::{Job, Reporter};
use crate::rng::Rng;
use crate::scan::Candidate;

/// A realised step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Realised {
    /// The step.
    pub step: Step,
    /// The discriminant, for information.
    pub discriminant: i64,
    /// How long the realisation took: from the level's submission to its
    /// result, the time it waited included.
    pub time: std::time::Duration,
    /// Of which the order checks of the rounds the level was in.
    pub checks: std::time::Duration,
    /// Of which the Lucas test of the cofactor and the preparation of the
    /// curves.
    pub lucas: std::time::Duration,
    pub prepare: std::time::Duration,
    /// How long the curves waited for their checks.
    pub queued: std::time::Duration,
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

/// A base curve of a level with its twists: what the engine is asked about.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Curves {
    /// The coefficients of the base curve.
    pub a: IBig,
    pub b: IBig,
    /// The base curve as the certificate names it.
    pub curve: Curve,
    /// The twists, by the abscissa of a point on each: l a square modulo n
    /// for the first, a non-square for the second.
    pub twists: Vec<Twist>,
}

/// What a level needs before its order checks ([`realise_chain`]): its base
/// curves in the order to try them, D = -3 and D = -4 having several.
pub(crate) fn prepare(n: &UBig, disc: &Disc, candidate: &Candidate, class: &ClassData, rng: &mut Rng) -> Result<Vec<Curves>, RealiseError> {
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
    bases
        .into_iter()
        .map(|(a, b, curve)| Ok(Curves { twists: twists_of(&ring, &a, &b, rng)?, a, b, curve }))
        .collect()
}

/// The two twists of the base curve (a, b): through a square l and a
/// non-square one.
fn twists_of(ring: &MontgomeryRepr, a: &IBig, b: &IBig, rng: &mut Rng) -> Result<Vec<Twist>, RealiseError> {
    let mut twists = Vec::with_capacity(2);
    for character in [1, -1] {
        twists.push(Twist { a: a.clone(), b: b.clone(), t: abscissa(ring, a, b, character, rng)? });
    }
    Ok(twists)
}

/// The step that the outcomes of the order checks give for the base curves
/// of a level, tried in order: that of the first twist, in order, that has
/// the order m; no step when none has; composite when a check says so.
pub(crate) fn step_of(n: &UBig, m: &UBig, q: &UBig, curves: &[Curves], outcomes: &[PointOutcome]) -> Result<Step, RealiseError> {
    for (curve, outcome) in curves.iter().zip(outcomes) {
        match outcome {
            PointOutcome::Found(index) => {
                return Ok(Step::Ec { s: m / q, w: n.as_ibig() + IBig::ONE - m.as_ibig(), curve: curve.curve.clone(), t: curve.twists[*index].t.clone() });
            }
            // the order of this twist is not m: the next one
            PointOutcome::WrongOrder => {}
            PointOutcome::Composite(factor) => return Err(RealiseError::Composite(factor.clone())),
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
/// on the thread that prepares it or on the retries above.
pub(crate) fn level_rng(seed: u64, level: usize) -> Rng {
    Rng::from_seed(seed.wrapping_add((level as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
}

/// Realises the steps of the chain of `descent` (after
/// [`Descent::continue_from_last`] succeeded, every level has its
/// candidate): the result for each level, on `threads` threads; `None` for
/// the levels whose step is done already (`done`: a proof gone on with a
/// journal, [`crate::Progress`]).
///
/// First the strong Lucas test of every cofactor (the scan tested the
/// cofactors with a Miller–Rabin round to base 2 only).  A cofactor that
/// fails it is composite, and so is the number of the level below, whose
/// number it is: that level's result is the composite its order checks
/// would have found, and its curves are not prepared.
///
/// What a level needs before its order checks (the root of its class
/// polynomial, its curves and abscissas) is done for all the levels in
/// parallel, the largest first.  Then the checks go to the engine: for an
/// engine that does them one by one ([`Engine::check_order`]) base curve by
/// base curve, a level's next curve only when the one before did not do; for
/// one that batches them ([`Engine::check_orders`]`), all the curves of all
/// the levels at once.  The outcomes are the same.  The steps realised are
/// written to the journal at the end; everything is told to `reporter`.
pub(crate) fn realise_chain(
    descent: &Descent<'_, '_>,
    engine: &dyn Engine,
    seed: u64,
    threads: usize,
    done: &[bool],
    journal: Option<&Journal>,
    reporter: &Reporter,
) -> Vec<Option<Result<Realised, RealiseError>>> {
    use std::time::{Duration, Instant};
    let count = descent.levels.len();
    let candidate_of = |level: usize| descent.levels[level].candidate.as_ref().expect("a settled level");
    let mut results: Vec<Option<Result<Realised, RealiseError>>> = vec![None; count];

    // 0. the strong Lucas test of every cofactor, the half of BPSW that the
    //    scan leaves out.  A cofactor that fails it is composite, and so is
    //    the number of the level it is: that level says composite, as its
    //    order checks would, and is not realised.  The cofactor of the last
    //    level is below 2^64 and prime; were it to fail, the candidate is
    //    given up on.
    let lucas: Vec<(bool, Duration)> = crate::par::map(count, threads, |level| {
        let start = Instant::now();
        let passed = strong_lucas_probable_prime(&candidate_of(level).q);
        (passed, start.elapsed())
    });
    for level in 0..count {
        if level > 0 && !lucas[level - 1].0 {
            results[level] = Some(Err(RealiseError::Composite(None)));
            reporter.failure(level, &RealiseError::Composite(None));
        } else if level + 1 == count && !lucas[level].0 {
            results[level] = Some(Err(RealiseError::Failed));
            reporter.failure(level, &RealiseError::Failed);
        }
    }

    // the largest numbers first: they take the longest
    let mut order: Vec<usize> = (0..count).filter(|&level| !done[level] && results[level].is_none()).collect();
    order.sort_unstable_by_key(|&level| Reverse(descent.levels[level].n.bit_len()));

    // 1. what every level needs before the engine is asked, on the threads
    let prepared: Vec<(Result<Vec<Curves>, RealiseError>, Duration)> = crate::par::map(order.len(), threads, |position| {
        let level = order[position];
        let current = &descent.levels[level];
        let candidate = candidate_of(level);
        let disc = &descent.pool.data().discs[candidate.disc];
        let start = Instant::now();
        let prepared = match prepare(&current.n, disc, candidate, descent.pool.class(), &mut level_rng(seed, level)) {
            Ok(curves) => Ok(curves),
            Err(RealiseError::Failed) => Ok(Vec::new()),
            Err(error) => Err(error),
        };
        (prepared, start.elapsed())
    });
    for (position, &level) in order.iter().enumerate() {
        let error = prepared[position].0.as_ref().err();
        reporter.job(level, lucas[level].1, prepared[position].1, if error.is_some() { Job::Failed } else { Job::Ready });
        if let Some(error) = error {
            reporter.failure(level, error);
        }
    }
    // by position: the step or the error once the level is settled, how long its checks took, and the base curve the next round's job is about
    let mut settled: Vec<Option<Result<Step, RealiseError>>> = prepared.iter().map(|(prepared, _)| prepared.as_ref().err().map(|error| Err(error.clone()))).collect();
    let mut checks: Vec<Duration> = vec![Duration::ZERO; order.len()];
    let mut next = vec![0usize; order.len()];
    let at_once = engine.batches();

    // 2. the order checks, round by round until every level is settled
    while settled.iter().any(Option::is_none) {
        let mut round: Vec<(usize, usize)> = Vec::new();
        let mut jobs: Vec<PointJob> = Vec::new();
        for (position, &level) in order.iter().enumerate() {
            if settled[position].is_some() {
                continue;
            }
            let curves = prepared[position].0.as_ref().expect("a level with curves is not settled before its checks");
            if next[position] == curves.len() {
                // every base curve was tried: none has the order m
                settled[position] = Some(Err(RealiseError::Failed));
                continue;
            }
            // all the curves at once for an engine that batches, else one
            let stop = if at_once { curves.len() } else { next[position] + 1 };
            let candidate = candidate_of(level);
            for (base, curve) in curves.iter().enumerate().skip(next[position]).take(stop - next[position]) {
                round.push((position, base));
                jobs.push(PointJob { modulus: &descent.levels[level].n, twists: curve.twists.clone(), m: &candidate.m, q: &candidate.q });
            }
            next[position] = stop;
        }
        let start = Instant::now();
        // the outcome of every job of the round, with when it ran.  An
        // engine that batches runs the round in one call, whose time is
        // what every level of it waited; else a level's checks take from
        // the start of its first twist's to the end of its last one's (the
        // twists may run on several threads)
        let checked = if at_once {
            let mut rngs: Vec<Rng> = round.iter().map(|&(position, _)| level_rng(seed, order[position])).collect();
            let outcomes: Vec<Result<PointOutcome, EngineError>> = match engine.check_orders(&jobs, &mut rngs) {
                Ok(outcomes) => outcomes.into_iter().map(Ok).collect(),
                Err(error) => vec![Err(error); jobs.len()],
            };
            outcomes.into_iter().map(|outcome| ((start, start), outcome)).collect()
        } else {
            crate::par::map(jobs.len(), threads, |i| {
                let level = order[round[i].0];
                let from = Instant::now();
                let outcome = engine.check_order(&jobs[i], &mut level_rng(seed, level));
                ((from, Instant::now()), outcome)
            })
        };
        let took = start.elapsed();
        reporter.checks(jobs.len(), took);
        let (spans, outcomes): (Vec<(Instant, Instant)>, Vec<_>) = checked.into_iter().unzip();
        // what the round said of each level, in the order of its curves
        let mut tried: Vec<Vec<Result<PointOutcome, EngineError>>> = vec![Vec::new(); order.len()];
        for (&(position, _), outcome) in round.iter().zip(&outcomes) {
            tried[position].push(outcome.clone());
        }
        for (position, outcomes) in tried.iter().enumerate() {
            if outcomes.is_empty() || settled[position].is_some() {
                continue;
            }
            checks[position] += if at_once {
                took
            } else {
                let of_the_level = round.iter().zip(&spans).filter_map(|(&(at, _), &span)| (at == position).then_some(span));
                let first = of_the_level.clone().map(|(from, _)| from).min().expect("a job of the level");
                let last = of_the_level.map(|(_, to)| to).max().expect("a job of the level");
                last - first
            };
            let level = order[position];
            let candidate = candidate_of(level);
            let curves = prepared[position].0.as_ref().expect("curves");
            // the curves this round tried follow the ones tried before
            let from = next[position] - outcomes.len();
            let decision = match outcomes.iter().cloned().collect::<Result<Vec<_>, _>>() {
                Err(error) => Some(Err(RealiseError::Engine(error))),
                Ok(outcomes) => match step_of(&descent.levels[level].n, &candidate.m, &candidate.q, &curves[from..], &outcomes) {
                    Ok(step) => Some(Ok(step)),
                    // none of these curves has the order m: the level goes on
                    Err(RealiseError::Failed) => None,
                    Err(error) => Some(Err(error)),
                },
            };
            settled[position] = decision;
        }
    }

    // 3. the results by level; the steps realised go to the journal
    for (position, &level) in order.iter().enumerate() {
        let discriminant = descent.pool.data().discs[candidate_of(level).disc].d;
        results[level] = Some(match settled[position].take().expect("every level is settled") {
            Ok(step) => {
                let realised = Realised {
                    step,
                    discriminant,
                    time: prepared[position].1 + checks[position],
                    checks: checks[position],
                    lucas: lucas[level].1,
                    prepare: prepared[position].1,
                    queued: Duration::ZERO,
                };
                if let Some(journal) = journal {
                    journal.step(level, &realised.step);
                }
                reporter.step(level);
                Ok(realised)
            }
            Err(error) => {
                reporter.failure(level, &error);
                Err(error)
            }
        });
    }
    results
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::engine::CpuEngine;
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
            // the random abscissas have the characters asked for (the first
            // twist is the curve, the second its quadratic twist), and the
            // step verifies: its point has the order m
            let step = small_step(&mut rng);
            let n = UBig::from(step.n);
            let (a, b) = (IBig::from(step.a as i64), IBig::from(step.b as i64));
            let ring = MontgomeryRepr::new(n.clone());
            let twists = twists_of(&ring, &a, &b, &mut rng).expect("abscissas");
            let (m, q) = (UBig::from(step.order), UBig::from(step.q));
            let outcomes: Vec<PointOutcome> = twists.iter().map(|twist| {
                let job = PointJob { modulus: &n, twists: vec![twist.clone()], m: &m, q: &q };
                crate::engine::CpuEngine.check_order(&job, &mut rng).expect("the engine")
            }).collect();
            assert_eq!(outcomes, vec![PointOutcome::Found(0), PointOutcome::WrongOrder], "n = {n}");
            let curves = [Curves { a, b, curve: Curve::Ab { a: IBig::from(step.a as i64), b: IBig::from(step.b as i64) }, twists }];
            let realised = step_of(&n, &m, &q, &curves, &outcomes).expect("one twist has the order");
            let Step::Ec { s, w, t, .. } = &realised else { panic!("not an elliptic curve step") };
            assert_eq!(s, &UBig::from(step.order / step.q));
            assert_eq!(w, &(IBig::from(step.n as i64) + IBig::ONE - IBig::from(step.order as i64)));
            assert!(t < &n);
            let certificate = crate::Certificate { n: n.clone(), steps: vec![realised], discriminants: vec![0] };
            crate::verify::verify(&n, &certificate).unwrap();
        }
    }

    #[test]
    fn the_base_curves_are_tried_in_order() {
        // the first curve with a twist of the order m, or that finds the
        // modulus composite, decides; nothing before it does
        let mut rng = Rng::from_seed(27);
        let step = small_step(&mut rng);
        let n = UBig::from(step.n);
        let (a, b) = (IBig::from(step.a as i64), IBig::from(step.b as i64));
        let ring = MontgomeryRepr::new(n.clone());
        let curves: Vec<Curves> = (0..3)
            .map(|_| Curves { a: a.clone(), b: b.clone(), curve: Curve::Ab { a: a.clone(), b: b.clone() }, twists: twists_of(&ring, &a, &b, &mut rng).expect("abscissas") })
            .collect();
        let (m, q) = (UBig::from(step.order), UBig::from(step.q));
        let found = |base: usize, outcomes: &[PointOutcome]| match step_of(&n, &m, &q, &curves, outcomes) {
            Ok(Step::Ec { t, .. }) => {
                assert_eq!(&t, &curves[base].twists[1].t, "{outcomes:?}");
                true
            }
            _ => false,
        };
        assert!(found(0, &[PointOutcome::Found(1), PointOutcome::Composite(None)]));
        assert!(found(1, &[PointOutcome::WrongOrder, PointOutcome::Found(1), PointOutcome::Found(0)]));
        assert!(found(2, &[PointOutcome::WrongOrder, PointOutcome::WrongOrder, PointOutcome::Found(1)]));
        assert_eq!(step_of(&n, &m, &q, &curves, &vec![PointOutcome::WrongOrder; 3]), Err(RealiseError::Failed));
        let factor = Some(UBig::from(step.n / 5));
        assert_eq!(step_of(&n, &m, &q, &curves, &[PointOutcome::WrongOrder, PointOutcome::Composite(factor.clone()), PointOutcome::Found(0)]), Err(RealiseError::Composite(factor)));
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

    /// The CPU engine, saying that it batches: its checks then come all at
    /// once, and every curve of a level is prepared at the start.
    pub(crate) struct AllAtOnce(pub(crate) CpuEngine);

    impl Engine for AllAtOnce {
        fn check_order(&self, job: &PointJob<'_>, rng: &mut Rng) -> Result<PointOutcome, EngineError> {
            self.0.check_order(job, rng)
        }

        fn batches(&self) -> bool {
            true
        }
    }

    #[test]
    fn a_cofactor_that_fails_the_strong_lucas_test() {
        // the scan takes a cofactor for a probable prime on a Miller–Rabin
        // round to base 2: put a strong pseudoprime to base 2 in a chain, as
        // the cofactor of the second level (2^67 - 1 = 193707721 x
        // 761838257287, which passes the round).  The number of the level
        // below is composite then: the level says so, whatever its order
        // checks would have said, and whatever the threads; the first level
        // is realised all the same.
        let n = UBig::from(10u8).pow(100) + UBig::from(267u32);
        let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &crate::ProveOptions::default().params, None);
        let mut descent = Descent::new(&n, &pool, tdivexp, 1, crate::params::MAX_TRIES, &CpuEngine);
        descent.continue_from_last().unwrap();
        let count = descent.levels.len();
        assert!(count >= 3, "levels: {count}");
        let pseudoprime = (UBig::from(1u8) << 67) - UBig::from(1u8);
        assert!(crate::nt::bpsw::strong_probable_prime_to_base_2(&pseudoprime));
        assert!(!strong_lucas_probable_prime(&pseudoprime));
        descent.levels[1].candidate.as_mut().unwrap().q = pseudoprime.clone();
        descent.levels[2].n = pseudoprime;
        for threads in [1usize, 3, 64] {
            let results = realise_chain(&descent, &crate::engine::CpuEngine, 5, threads, &vec![false; count], None, &Reporter::silent());
            assert!(results[0].as_ref().unwrap().is_ok(), "{threads} threads");
            assert_eq!(results[2], Some(Err(RealiseError::Composite(None))), "{threads} threads");
        }
        // the levels the journal has are tested too: the composite is said
        // with the level above done, and only with it
        let mut done = vec![true; count];
        done[2] = false;
        let results = realise_chain(&descent, &crate::engine::CpuEngine, 5, 2, &done, None, &Reporter::silent());
        assert_eq!(results[2], Some(Err(RealiseError::Composite(None))));
        assert_eq!(results[1], None);
    }

    #[test]
    fn levels_are_independent() {
        // the chain of a small prime: every level is realised, and the steps
        // verify together; the same steps whether the engine takes the
        // checks one by one or all at once, whatever the threads
        let n = UBig::from(10u8).pow(100) + UBig::from(267u32);
        let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &crate::ProveOptions::default().params, None);
        let mut descent = Descent::new(&n, &pool, tdivexp, 1, crate::params::MAX_TRIES, &CpuEngine);
        descent.continue_from_last().unwrap();
        let count = descent.levels.len();
        let mut reference: Option<Vec<Step>> = None;
        let engines: [&dyn Engine; 2] = [&crate::engine::CpuEngine, &AllAtOnce(crate::engine::CpuEngine)];
        for threads in [1usize, 3, 64] {
            for engine in engines {
                let results = realise_chain(&descent, engine, 5, threads, &vec![false; descent.levels.len()], None, &Reporter::silent());
                assert_eq!(results.len(), count);
                let steps: Vec<Step> = results.into_iter().map(|result| result.expect("realised").expect("realised").step).collect();
                if let Some(expected) = &reference {
                    assert_eq!(&steps, expected, "{threads} threads, batches {}", engine.batches());
                } else {
                    reference = Some(steps.clone());
                }
                let certificate = crate::Certificate { n: n.clone(), steps, discriminants: Vec::new() };
                crate::verify::verify(&n, &certificate).unwrap();
            }
        }
    }
}
