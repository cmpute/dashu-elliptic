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
//! twist.  Their characters place the order m among the twists, without
//! multiplying ([`twist_of_order`]): the predicted twist goes first and, a
//! batching engine being given just that one, the others wait.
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

use dashu_base::{BitTest as _, Gcd, UnsignedAbs as _};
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
use crate::nt::inverse_mod;
use crate::progress::Journal;
use crate::report::{Job, Reporter};
use crate::rng::Rng;
use crate::scan::cornacchia;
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
/// curves in the order to try them, D = -3 and D = -4 having several — their
/// predicted twist first, alone, and the others after it.
pub(crate) fn prepare(n: &UBig, disc: &Disc, candidate: &Candidate, class: &ClassData, rng: &mut Rng) -> Result<Vec<Curves>, RealiseError> {
    let d = disc.d;
    let ring = MontgomeryRepr::new(n.clone());
    // the base curves and what the certificate says of them
    let bases: Vec<(IBig, IBig, Curve)> = match d {
        -3 | -4 => {
            let (g, zeta) = generator(&ring, d, rng);
            // the twist that has the order m, by the characters; the other
            // twists of the same base curves follow as the fallback
            let (a0, b0, character) = twist_of_order(&ring, d, &candidate.m, &g, zeta.as_ref(), candidate.sqrts.first().ok_or(RealiseError::Failed)?)?;
            let mut curves = vec![Curves { a: a0.clone(), b: b0.clone(), curve: Curve::Ab { a: a0.clone(), b: b0.clone() }, twists: vec![Twist { a: a0.clone(), b: b0.clone(), t: abscissa(&ring, &a0, &b0, character, rng)? }] }];
            let bases: Vec<(IBig, IBig)> = if d == -3 {
                vec![(IBig::ZERO, IBig::ONE), (IBig::ZERO, g.clone()), (IBig::ZERO, &g * &g)]
            } else {
                vec![(IBig::ONE, IBig::ZERO), (g, IBig::ZERO)]
            };
            for (a, b) in bases {
                let twists = [1i8, -1]
                    .into_iter()
                    .filter(|&ch| !(a == a0 && b == b0 && ch == character))
                    .map(|ch| Ok(Twist { a: a.clone(), b: b.clone(), t: abscissa(&ring, &a, &b, ch, rng)? }))
                    .collect::<Result<Vec<_>, RealiseError>>()?;
                curves.push(Curves { twists, a: a.clone(), b: b.clone(), curve: Curve::Ab { a, b } });
            }
            return Ok(curves);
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
/// non-square modulo the prime n, and a non-cube for D = -3.  For D = -3 its
/// sextic character ζ = g^((n−1)/6) comes back too ([`twist_of_order`] uses
/// it; a cube says ζ² = 1, the test the third power made).
fn generator(ring: &MontgomeryRepr, d: i64, rng: &mut Rng) -> (IBig, Option<UBig>) {
    let n = ring.reduce(1u8).modulus();
    let one = ring.reduce(1u8);
    let sixth = (&n - UBig::ONE) / UBig::from(6u8);
    loop {
        let g = rng.next_below(&n);
        if g.as_ibig().checked_jacobi(&n) != Some(-1) {
            continue;
        }
        // g^((n-1)/3) = 1 for a cube; n = 1 (mod 3) since -3 is a square modulo n
        if d == -3 {
            let zeta = ring.reduce(g.clone()).pow(&sixth);
            if zeta.sqr() == one {
                continue;
            }
            return (g.as_ibig().clone(), Some(zeta.residue()));
        }
        return (g.as_ibig().clone(), None);
    }
}

/// The residue of the signed `x` in `[0, n)`.
fn residue_of(x: &IBig, n: &UBig) -> UBig {
    let r = x % n.as_ibig();
    if r < IBig::ZERO {
        (r + n.as_ibig()).unsigned_abs()
    } else {
        r.unsigned_abs()
    }
}

/// The inverse of the signed `b` modulo n; `None` with the factor of n that
/// blocked it in `factor` (a denominator not invertible: n is composite).
fn inverse_of(b: &IBig, n: &UBig) -> Result<IBig, Option<UBig>> {
    let u = inverse_mod(&b.unsigned_abs(), n).ok_or_else(|| {
        let factor = Gcd::gcd(&b.unsigned_abs(), n);
        Some(factor).filter(|factor| *factor > UBig::ONE && *factor < *n)
    })?;
    Ok(if *b < IBig::ZERO { IBig::from(n.clone()) - IBig::from(u) } else { IBig::from(u) })
}

/// The base curve (a, b) of the twist that has the order m and the character
/// (1 or −1) of its abscissa, for D = −3 and D = −4: the four (six) twists
/// are the orbits of the units of Z[i] (Z[ω]) on the curves y² = x³ + cx
/// (y² = x³ + c), their traces the values 2 Re(u π) over the units u, π the
/// Cornacchia solution as an algebraic integer, and the character χ of a
/// twist's coefficient places the order m among them — without multiplying.
/// One modular power does it for D = −4 (the quartic character of g), two
/// for D = −3 (the sextic character ζ of g and the cubic character of 2).
/// The conventions — the Gauss-primary (a ≡ 1 (mod 4)) associate for D = −4,
/// the associate ≡ 1 (mod 3) and the cubic character of 2 for D = −3 — are
/// pinned down by
/// [`the_character_predicts_the_twist_order`](mod@tests).
fn twist_of_order(ring: &MontgomeryRepr, d: i64, m: &UBig, g: &IBig, zeta: Option<&UBig>, sqrt_d: &UBig) -> Result<(IBig, IBig, i8), RealiseError> {
    let n = ring.reduce(1u8).modulus();
    let w = n.as_ibig() + IBig::ONE - m.as_ibig(); // the trace: m = n + 1 − w
    let (t, v) = cornacchia(&n, d, sqrt_d).ok_or(RealiseError::Failed)?;
    match d {
        -4 => {
            // 4n = t² + 4v²: (a, b) the odd, even coordinates of n = a² + b²,
            // made Gauss-primary (a ≡ 1 (mod 4)); ι, the image of i, has
            // a + b ι ≡ 0; the twists' traces: χ = 1 ↦ 2a, −1 ↦ −2a,
            // ι ↦ 2b, −ι ↦ −2b
            let half = &t >> 1usize;
            let (mut a, mut b) = if half.bit(0) { (IBig::from(half), IBig::from(v)) } else { (IBig::from(v), IBig::from(half)) };
            let four = IBig::from(4u8);
            let r = &a % &four;
            if (if r < IBig::ZERO { r + &four } else { r }) == IBig::from(3u8) {
                a = -a;
                b = -b;
            }
            let binv = inverse_of(&b, &n).map_err(RealiseError::Composite)?;
            let iota = residue_of(&-(a.clone() * binv), &n);
            let e = ring.reduce(g.clone()).pow(&((&n - UBig::ONE) / UBig::from(4u8))).residue();
            let (two_a, two_b) = (IBig::from(2u8) * &a, IBig::from(2u8) * &b);
            if w == two_a {
                return Ok((IBig::ONE, IBig::ZERO, 1));
            }
            if w == -two_a {
                return Ok((IBig::ONE, IBig::ZERO, -1));
            }
            // the twists of (g, 0) carry the character of g: e or −e, as e
            // sits on ι or −ι
            let base_char = if e == iota { (two_b.clone(), -two_b) } else { (-two_b.clone(), two_b) };
            if w == base_char.0 {
                return Ok((g.clone(), IBig::ZERO, 1));
            }
            if w == base_char.1 {
                return Ok((g.clone(), IBig::ZERO, -1));
            }
            Err(RealiseError::Failed)
        }
        -3 => {
            let zeta = zeta.expect("the sextic character of the generator");
            // 4n = t² + 3v²: (a, b) = ((t + v)/2, v) of norm n; α₁, the
            // associate of a + b ω with α₁ ≡ 1 (mod 3); ω₀ = −a₁/b₁, the
            // image of ω, and G = −ω₀, the image of the unit generator
            // γ = −ω.  The cubic character of 2 sits on G^{m₂}, the
            // character ζ^k of the twist of class k on G^{δk} with
            // δ = ±1 the way ζ leans on G; the trace of the twist of class
            // k is 2 Re(γ^(−m₂ − δk) α₁).
            let a = IBig::from(&t + &v) >> 1usize;
            let b = IBig::from(v);
            let associates = [(a.clone(), b.clone()), (b.clone(), &b - &a), (&b - &a, -a.clone()), (-a.clone(), -b.clone()), (-b.clone(), &a - &b), (&a - &b, a.clone())];
            let three = IBig::from(3u8);
            let (x, y) = associates
                .iter()
                .find(|(x, y)| {
                    let (rx, ry) = (x % &three, y % &three);
                    let (rx, ry) = (if rx < IBig::ZERO { rx + &three } else { rx }, if ry < IBig::ZERO { ry + &three } else { ry });
                    rx == IBig::ONE && ry == IBig::ZERO
                })
                .ok_or(RealiseError::Failed)?;
            let binv = inverse_of(y, &n).map_err(RealiseError::Composite)?;
            let w0 = residue_of(&-(x * binv), &n);
            let gamma_image = (&n - &w0) % &n;
            let delta: i64 = if zeta == &gamma_image {
                1
            } else if zeta == &mul_pow(&gamma_image, 5, &n) {
                -1
            } else {
                return Err(RealiseError::Failed);
            };
            let cub2 = ring.reduce(2u8).pow(&((&n - UBig::ONE) / UBig::from(3u8))).residue();
            let images: Vec<UBig> = (0..6u32).map(|i| if i < 3 { mul_pow(&gamma_image, i, &n) } else { &n - mul_pow(&gamma_image, i - 3, &n) }).collect();
            let m2 = images.iter().position(|image| image == &cub2).ok_or(RealiseError::Failed)? as i64;
            // 2 Re(γ^j α₁), j < 6: ω(x + yω) = −y + (x − y)ω,
            // ω²(x + yω) = (y − x) − xω
            let two = IBig::from(2u8);
            let reals = [(two.clone() * x, y.clone()), (two.clone() * y, y.clone() - x.clone()), (two.clone() * (y - x), -x.clone()), (-(two.clone() * x), -y.clone()), (-(two.clone() * y), x.clone() - y.clone()), (two * (x - y), x.clone())].map(|(cx, cy)| cx - cy);
            let powers = [IBig::ONE, g.clone(), g * g];
            for i in 0..3usize {
                for epsq in 0..2i64 {
                    // the character of the twist of base g^i and abscissa
                    // character εq is ζ^(i + 3 εq)
                    let exponent = (6 - m2 - delta * (i as i64 + 3 * epsq)).rem_euclid(6) as usize;
                    if reals[exponent] == w {
                        return Ok((IBig::ZERO, powers[i].clone(), if epsq == 0 { 1 } else { -1 }));
                    }
                }
            }
            Err(RealiseError::Failed)
        }
        _ => unreachable!("twist_of_order is for D = −3 and D = −4"),
    }
}

/// `x^e mod n`, `e < 6`: a few multiplications.
fn mul_pow(x: &UBig, e: u32, n: &UBig) -> UBig {
    let mut acc = UBig::ONE % n;
    for _ in 0..e {
        acc = acc * x % n;
    }
    acc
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
            // all the curves at once for an engine that batches, else one —
            // but the predicted twist of the level alone in the first round:
            // the engine multiplies every twist it is given, and the
            // fallbacks are wasted work once the prediction holds
            let stop = if at_once {
                if next[position] == 0 { 1 } else { curves.len() }
            } else {
                next[position] + 1
            };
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
    use crate::scan::cornacchia;
    use crate::testutil::small_step;

    /// The traces of y² = x³ + a x + b over F_p, by trial.
    fn trace_of(a: i64, b: i64, p: u64) -> i64 {
        let mut square = vec![false; p as usize];
        for y in 0..p {
            square[(y * y % p) as usize] = true;
        }
        let mut count = 1i64; // the point at infinity
        for x in 0..p as i64 {
            let v = (x * x % p as i64 * x % p as i64 + a * x + b).rem_euclid(p as i64) as usize;
            if square[v] {
                count += if v == 0 { 1 } else { 2 };
            }
        }
        p as i64 + 1 - count
    }

    fn pow_mod(base: u64, exponent: u64, p: u64) -> u64 {
        let (mut acc, mut base, mut exponent) = (1u64, base % p, exponent);
        while exponent > 0 {
            if exponent & 1 == 1 {
                acc = acc * base % p;
            }
            base = base * base % p;
            exponent >>= 1;
        }
        acc
    }

    /// The Legendre symbol, as 1 or −1; `p` prime.
    fn legendre(x: u64, p: u64) -> i64 {
        let symbol = pow_mod(x, (p - 1) / 2, p);
        if symbol == 1 { 1 } else { -1 }
    }

    fn inv_of(x: u64, p: u64) -> u64 {
        let n = UBig::from(p);
        u64::try_from(crate::nt::inverse_mod(&UBig::from(x), &n).expect("invertible")).unwrap()
    }

    /// What the twist order m wants, for j = 1728 and j = 0, stated and
    /// checked on small primes.  The traces of the four (six) curves are the
    /// values ±2 Re(u π) over the units u of Z[i] (Z[ω]), π an associate of
    /// the Cornacchia solution, and the character χ of the curve's
    /// coefficient is the image of u under i ↦ ι (ω ↦ ω₀), the root with
    /// a + b ι ≡ 0.  The unit conventions (which associate, which direction)
    /// are pinned down here, exhaustively over the small candidates.
    #[test]
    fn the_character_predicts_the_twist_order() {
        let mut fours = 0usize;
        let mut sixes = 0usize;
        for p in 7u64..12000 {
            let mut prime = true;
            for f in 2u64.. {
                if f * f > p {
                    break;
                }
                if p % f == 0 {
                    prime = false;
                    break;
                }
            }
            if !prime {
                continue;
            }
            let n = UBig::from(p);

            // D = −4: 4p = t² + 4v², (a, b) the odd, even coordinates of
            // p = a² + b², made Gauss-primary (a ≡ 1 mod 4), ι the image of i
            if p % 4 == 1 {
                fours += 1;
                let s = (2..p).find(|&r| r * r % p == p - 1).expect("a root of −1");
                let (t, v) = cornacchia(&n, -4, &UBig::from(2 * s % p)).expect("cornacchia");
                let (t, v) = (u64::try_from(t).unwrap(), u64::try_from(v).unwrap());
                assert_eq!(t * t + 4 * v * v, 4 * p, "4p = t² + 4v²");
                assert_eq!(t % 2, 0, "t is even");
                let (mut a, mut b) = if t / 2 % 2 == 1 { ((t / 2) as i64, v as i64) } else { (v as i64, (t / 2) as i64) };
                assert_eq!(a * a + b * b, p as i64, "p = a² + b²");
                if a.rem_euclid(4) == 3 {
                    (a, b) = (-a, -b);
                }
                assert_eq!(a.rem_euclid(4), 1, "Gauss-primary");
                let iota = (p as i64 - a * inv_of(b.unsigned_abs(), p) as i64 * b.signum()).rem_euclid(p as i64) as u64;
                assert_eq!((a + b * iota as i64).rem_euclid(p as i64), 0, "a + b ι ≡ 0");
                let g = (2..p).find(|&g| legendre(g, p) == -1).expect("a non-square");
                let e = pow_mod(g, (p - 1) / 4, p);
                let images = [1u64, p - 1, iota, (p - iota) % p];
                let traces = [2 * a, -2 * a, 2 * b, -(2 * b)];
                let mut c = 1u64;
                for _ in 0..4 {
                    let chi = pow_mod(c, (p - 1) / 4, p);
                    let tau = trace_of(c as i64, 0, p);
                    let Some(k) = images.iter().position(|&image| image == chi) else {
                        panic!("χ = {chi} is no image of a unit (p = {p}, g = {g}, c = {c})")
                    };
                    assert_eq!(tau, traces[k], "p = {p}, g = {g}, c = {c}");
                    c = c * g % p;
                }
            }

            // D = −3: 4p = t² + 3v², the traces ±{t, (t±3v)/2}; fit the rule
            if p % 3 == 1 {
                sixes += 1;
                let s = (2..p).find(|&r| r * r % p == p - 3).expect("a root of −3");
                let (t, v) = cornacchia(&n, -3, &UBig::from(s)).expect("cornacchia");
                let (t, v) = (u64::try_from(t).unwrap(), u64::try_from(v).unwrap());
                assert_eq!(t * t + 3 * v * v, 4 * p, "4p = t² + 3v²");
                assert_eq!(t % 2, v % 2, "t ≡ v (mod 2)");
                assert_eq!(cornacchia(&n, -3, &UBig::from(p - s)).map(|(t, v)| (u64::try_from(t).unwrap(), u64::try_from(v).unwrap())), Some((t, v)));
                let a = ((t + v) / 2) as i64;
                let b = v as i64;
                assert_eq!(a * a - a * b + b * b, p as i64, "the norm of {a} + {b} ω is p");
                let g = (2..p).find(|&g| legendre(g, p) == -1 && pow_mod(g, (p - 1) / 3, p) != 1).expect("a non-square non-cube");
                let zeta = pow_mod(g, (p - 1) / 6, p);
                // (χ, τ) of the six classes, χ = ζ^k in the order of c = g^k
                let mut classes = [(0u64, 0i64); 6];
                let mut c = 1u64;
                for class in classes.iter_mut() {
                    *class = (pow_mod(c, (p - 1) / 6, p), trace_of(0, c as i64, p));
                    c = c * g % p;
                }
                // The primary associate α₁ (≡ 1 mod 3), the coordinates of
                // γ^m α₁, and the affine rule τ(ζ^k) = 2 Re(γ^(e₁ + δ'k) α₁)
                let coords_a: [(i64, i64); 6] = [(a, b), (b, b - a), (b - a, -a), (-a, -b), (-b, a - b), (a - b, a)];
                let Some((m1, alpha)) = coords_a.iter().enumerate().find(|(_, xy)| xy.0.rem_euclid(3) == 1 && xy.1.rem_euclid(3) == 0).map(|(i, &xy)| (i, xy)) else {
                    panic!("no primary associate (p = {p}, a = {a}, b = {b})")
                };
                let w0 = (p as i64 - alpha.0 * inv_of(alpha.1.unsigned_abs(), p) as i64 * alpha.1.signum()).rem_euclid(p as i64) as u64;
                let gamma_image = (p - w0) % p;
                let delta: i64 = if zeta == gamma_image {
                    1
                } else if zeta == pow_mod(gamma_image, 5, p) {
                    -1
                } else {
                    panic!("ζ = {zeta} is no image of a unit (p = {p}, −ω₀ = {gamma_image})")
                };
                let (x, y) = alpha;
                let coords: [(i64, i64); 6] = [(x, y), (y, y - x), (y - x, -x), (-x, -y), (-y, x - y), (x - y, x)];
                let reals = coords.map(|(cx, cy)| 2 * cx - cy);
                // where 2's cubic character sits among the unit images
                let two = pow_mod(2, (p - 1) / 3, p);
                let images: Vec<u64> = (0..6)
                    .map(|m| if m < 3 { pow_mod(gamma_image, m as u64, p) } else { p - pow_mod(gamma_image, (m - 3) as u64, p) })
                    .collect();
                let Some(m2) = images.iter().position(|&image| image == two) else {
                    panic!("2's cubic character {two} is no unit image (p = {p})")
                };
                let mut e1: Option<usize> = None;
                for (k, (_, tau)) in classes.iter().enumerate() {
                    let m = ((delta * k as i64).rem_euclid(6)) as usize;
                    let Some(e) = reals.iter().position(|&real| real == *tau) else {
                        panic!("τ = {tau} is no 2 Re(u α₁) (p = {p}, k = {k})")
                    };
                    let of_prime = ((e + m) % 6) as usize;
                    match e1 {
                        Some(same) => assert_eq!(same, of_prime, "the affine rule fails at k = {k} (p = {p})"),
                        None => e1 = Some(of_prime),
                    }
                }
                let e1 = e1.expect("six classes");
                // the closed form: e₁ = −m₂ (mod 6), the correction by the
                // cubic character of 2
                assert_eq!(e1, (6 - m2) % 6, "e₁ = −m₂ fails (p = {p}, m₂ = {m2}, e₁ = {e1})");
                }
            }
        assert!(fours > 100 && sixes > 100, "{fours} primes of −4, {sixes} of −3");
        println!("{fours} primes of −4 (rule verified), {sixes} primes of −3 (rule verified)");
    }

    /// The predicted twist of every D = −3 and D = −4 level of real chains
    /// has the order m: the first curve of [`prepare`], alone, is found by
    /// the order check.  This tests the runtime path of
    /// [`twist_of_order`], which [`the_character_predicts_the_twist_order`]
    /// pins down on small primes by brute force.
    #[test]
    fn the_predicted_twist_has_the_order() {
        let mut rng = Rng::from_seed(41);
        let mut covered = [0usize; 2];
        let mut classes: [Vec<(IBig, IBig)>; 2] = [Vec::new(), Vec::new()];
        for bits in [100usize, 200, 330, 512, 750] {
            for seed in 5u64..9 {
                let n = crate::point::tests::prime(&mut rng, bits);
                let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &crate::ProveOptions::default().params, None);
                let mut descent = Descent::new(&n, &pool, tdivexp, 1, crate::params::MAX_TRIES, &CpuEngine);
                descent.continue_from_last().expect("a chain");
                for level in &descent.levels {
                    let candidate = level.candidate.as_ref().expect("a settled level");
                    let disc = &pool.data().discs[candidate.disc];
                    let which = match disc.d {
                        -3 => 0,
                        -4 => 1,
                        _ => continue,
                    };
                    let curves = prepare(&level.n, disc, candidate, pool.class(), &mut rng).expect("curves");
                    assert_eq!(curves[0].twists.len(), 1, "the prediction is one twist");
                    let job = PointJob { modulus: &level.n, twists: curves[0].twists.clone(), m: &candidate.m, q: &candidate.q };
                    let outcome = CpuEngine.check_order(&job, &mut rng).expect("the engine");
                    assert_eq!(outcome, PointOutcome::Found(0), "the prediction missed: d = {}, n = {}, level = {}", disc.d, level.n, jobtwist_debug(&curves[0]));
                    classes[which].push((curves[0].a.clone(), curves[0].b.clone()));
                    covered[which] += 1;
                }
            }
        }
        // the pricing of the twist prediction routes the chains' tails
        // through D = −3 more than through D = −4, whose prediction the
        // smaller share still exercises (the equidistribution below guards
        // its quality)
        assert!(covered[0] >= 10 && covered[1] >= 6, "covered only {covered:?} D = −3/−4 levels");
        // the predictions must not be stuck on one twist: the six (four)
        // classes are equidistributed over the levels
        for (which, list) in classes.iter().enumerate() {
            let distinct = list.iter().map(|(a, b)| (a.clone(), b.clone())).collect::<std::collections::HashSet<_>>().len();
            println!("d = {}{}: {} levels, {} distinct predicted curves", if which == 0 { "" } else { "-" }, if which == 0 { 3 } else { 4 }, list.len(), distinct);
            assert!(distinct >= 3, "the predictions are stuck: {list:?}");
        }
    }

    fn jobtwist_debug(curve: &Curves) -> String {
        format!("a = {}, b = {}, t = {}", curve.a, curve.b, curve.twists[0].t)
    }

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
// (appended marker)
