//! One step of the descent: the candidates (D, m, q) for a number n.
//!
//! Translated from FLINT's `prove.c` (`scan_init`, `_scan_fill_batch`,
//! `_scan_next_candidate`) and `cornacchia.c`.  The square roots are
//! Tonelli–Shanks in dashu-int's Montgomery form ([`RootPlan`]), with what
//! does not depend on the element computed once per number.
//!
//! For a number n, the discriminants of the pool are taken in the order of
//! the pool, as the prime set grows: a prime p enters the set when p^* is a
//! square modulo n, and a discriminant becomes available when all its odd
//! primes are in the set and its character at 2 is 1.  The set grows until
//! the available discriminants are expected to yield a few prime cofactors
//! ([`MIN_PRIME`]).  Then the square roots are taken (in parallel),
//! Cornacchia is run for all of them (in parallel), the small prime factors
//! of the orders are removed with one remainder tree, and the admissible
//! cofactors are sorted by their estimated cost per bit gained and tested
//! for probable primality in that order: the first probable prime is the
//! candidate ([`Scan::next_candidate`]).

use std::path::Path;
use std::sync::{Arc, OnceLock};

use dashu_base::{BitTest as _, DivRem as _, Gcd, SquareRoot as _, SquareRootRem as _, UnsignedAbs as _};
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::{IBig, Sign, UBig};
use num_modular::ModularSymbols as _;

use crate::disc::{self, Disc};
use crate::nt::{sieve, trees};
use crate::params::{self as cst, MIN_PRIME, THREAD_BITS};
use crate::par;

/// The realisation cost, in scalar multiplications, up to which the scan
/// takes a probable prime as it comes.  A step dearer than that is worth
/// avoiding: the alternative is a few more primality tests, at the price of
/// a smaller gain.
const PATIENCE: f64 = 40.0;

/// The cost of one scan, in scalar multiplications at the size of `bits`:
/// what the score of a candidate ([`Entry::score`]) counts for the scan that
/// found it, and what every scan adds to what a proof has spent
/// ([`crate::Descent`]).  Measured on the scans of the proofs of 1024 to
/// 4096 bits when the batch factoring was their dearer part: about
/// 8 (bits / 1024)^0.75 + 1 on one thread, 3 to 7 times less on 24.  A scan
/// costs a third of that on 24 threads now, but as a weight the value
/// stands: on five primes each, the proofs were 1 to 2 per cent slower
/// with a quarter of it and 9 to 15 with four times.
pub(crate) fn scan_cost(bits: usize, threads: usize) -> f64 {
    (8.0 * (bits as f64 / 1024.0).powf(0.75) + 1.0) / (threads as f64).sqrt()
}

/// Modified Cornacchia (Cohen, Algorithm 1.5.3).
///
/// For a discriminant `d < 0` with `d = 0 or 1 (mod 4)`, an odd `n` with
/// `gcd(n, d) = 1` and a square root of `d` modulo `n`, finds `t, v >= 0`
/// with `t^2 + |d| v^2 = 4n`.  Returns `None` when there is no solution (or
/// `n` is composite and the algorithm fails).
///
/// For prime `n` there is a solution exactly when every genus character of
/// `d` is 1 at `n`; the scan only asks for such `d`.
pub fn cornacchia(n: &UBig, d: i64, sqrt_d: &UBig) -> Option<(UBig, UBig)> {
    debug_assert!(n.bit(0), "cornacchia needs an odd n");
    let abs_d = UBig::from(d.unsigned_abs());

    // x0 = sqrt(d) mod n with the parity of d, 0 < x0 < 2n
    let mut x0 = sqrt_d % n;
    if x0.bit(0) != abs_d.bit(0) {
        x0 = n - x0;
    }

    // Euclid on (2n, x0) until the remainder drops to floor(sqrt(4n)) = 2 floor(sqrt(n))
    let mut a = n << 1usize;
    let mut b = x0;
    let limit = n.sqrt() << 1usize;
    while b > limit {
        let r = &a % &b;
        a = b;
        b = r;
    }

    // 4n - b^2 = |d| v^2 ?
    let rest = (n << 2usize) - &b * &b;
    if rest.is_zero() {
        return None;
    }
    let (v_squared, remainder) = rest.div_rem(&abs_d);
    if !remainder.is_zero() {
        return None;
    }
    let (v, excess) = v_squared.sqrt_rem();
    if !excess.is_zero() {
        return None;
    }
    Some((b, v))
}

/// `n mod p` for a small `p`.
pub(crate) fn mod_small(n: &UBig, p: u64) -> u64 {
    n.as_words().iter().rev().fold(0u128, |acc, &w| ((acc << 64) | w as u128) % p as u128) as u64
}

/// The Jacobi symbol `(a / p)` for small numbers: -1, 0 or 1.
pub(crate) fn jacobi_u64(a: u64, p: u64) -> i8 {
    a.checked_jacobi(&p).unwrap_or(0)
}

/// The prime set and the discriminant pool of one proof.
pub struct Pool {
    /// The odd primes up to the largest prime of the set, increasing.
    pub primes: Vec<u64>,
    /// The pool, sorted (see [`disc::table`]).
    pub discs: Vec<Disc>,
    /// The class polynomial data computed for the discriminants so far: it
    /// does not depend on n, and the steps of a proof share it.
    class: crate::classpoly::ClassData,
    /// The bound on the discriminants.
    dmax: u64,
    /// Whether a dear candidate is taken when the pool is exhausted, whatever
    /// its cost ([`Pool::set_take_dear`]).
    take_dear: bool,
    /// For each prime of the set, the discriminants that have it as a
    /// factor: those that become available when the prime enters the set.
    with_prime: Vec<Vec<u32>>,
}

impl Pool {
    /// The pool of FLINT's `ecpp_prove`: odd primes up to `pmax`, the
    /// discriminants of [`disc::table`] up to `dmax`.  The class polynomial
    /// data are kept in the directory `cache_dir`, and taken from there, when
    /// it is given.
    pub fn new(pmax: u64, dmax: u64, hmax: u32, omax: u32, costmax: f64, cache_dir: Option<&Path>) -> Self {
        let primes: Vec<u64> = sieve::primes_up_to(pmax).into_iter().skip(1).map(u64::from).collect();
        let discs = disc::table(&primes, dmax, hmax, omax, costmax);
        let class = match cache_dir {
            Some(dir) => crate::classpoly::ClassData::with_cache(dir),
            None => crate::classpoly::ClassData::new(),
        };
        let mut with_prime = vec![Vec::new(); primes.len()];
        for (i, disc) in discs.iter().enumerate() {
            for &f in &disc.fac {
                with_prime[f as usize].push(i as u32);
            }
        }
        Self { primes, discs, class, dmax, take_dear: false, with_prime }
    }

    /// The class polynomial data computed so far.
    pub(crate) fn class(&self) -> &crate::classpoly::ClassData {
        &self.class
    }

    /// The bound on the discriminants.
    pub(crate) fn dmax(&self) -> u64 {
        self.dmax
    }

    /// From now on the scans through this pool take a parked candidate when
    /// it is exhausted, whatever its cost: the pools before would rather
    /// have the proof start over with a larger one.
    pub(crate) fn set_take_dear(&mut self, take_dear: bool) {
        self.take_dear = take_dear;
    }

    /// Whether the scans take dear candidates whatever they cost.
    pub(crate) fn takes_dear(&self) -> bool {
        self.take_dear
    }
}

/// The product of the primes below 2^e, kept also as pieces of nearly equal
/// size (the primes in ranges of equal length) when there are several
/// threads, so that the big division of the batch factoring can be done in
/// parallel.
pub struct Primorial {
    /// The whole product.
    pub value: UBig,
    /// The pieces, whose product is `value`; empty when there is one piece.
    pub chunks: Vec<UBig>,
}

impl Primorial {
    /// The primorial below 2^e, in `chunks` pieces.
    pub fn new(e: u32, chunks: usize) -> Self {
        let limit = 1u64 << e;
        if chunks <= 1 {
            return Self { value: trees::primorial(limit), chunks: Vec::new() };
        }
        let width = limit / chunks as u64;
        if limit < 2 {
            return Self { value: UBig::ONE, chunks: Vec::new() };
        }
        let mut pieces = Vec::with_capacity(chunks);
        let mut current: Vec<UBig> = vec![UBig::from(2u8)];
        for p in sieve::prime_segments(limit).flatten() {
            let p = p as u64;
            if p >= width * pieces.len() as u64 + width && pieces.len() + 1 < chunks {
                pieces.push(trees::product(current.drain(..)));
            }
            current.push(UBig::from(p));
        }
        pieces.push(trees::product(current));
        let value = trees::product(pieces.iter().cloned());
        Self { value, chunks: pieces }
    }
}

/// A square root modulo n.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Root {
    Unknown,
    Ok(UBig),
    /// There is no root: n is composite.
    Failed,
}

/// The largest integer examined for a quadratic non-residue modulo n: the
/// least one is almost always among the first few.
const NON_RESIDUE_LIMIT: u64 = 1 << 16;

/// Tonelli–Shanks for the square roots modulo n of the genus characters of
/// one number.  dashu-int's square root raises a quadratic non-residue to
/// the odd part of n − 1 for every element anew, and n − 1's odd part for
/// every element besides the power of the root; here it is one power per
/// element, and what does not depend on the element is one more power for
/// all of them, a task of its own ([`Scan::prefetch`]).
struct RootPlan {
    /// n − 1 = odd · 2^s.
    s: usize,
    /// The power of the element that is the root, or its first candidate:
    /// (n+1)/4, (n+3)/8 or (odd+1)/2.
    exponent: UBig,
    /// What the elements may need besides: `None` for n ≡ 3 (mod 4), and
    /// for a composite n ≡ 1 (mod 8) without a non-residue among the small
    /// numbers, for which no root is found.
    shared: Option<Shared>,
}

/// What the elements of a number n ≡ 1 or 5 (mod 8) may need, as one power.
enum Shared {
    /// n ≡ 5 (mod 8): 2^((n-1)/4), a square root of −1; the candidate is
    /// the root of −element for half the elements, and a root of the element
    /// once multiplied by it.
    SqrtMinusOne(UBig),
    /// n ≡ 1 (mod 8): a quadratic non-residue raised to `odd`, n − 1 =
    /// odd · 2^s, which generates the subgroup the root is recovered in.
    NonResidue { z: u64, odd: UBig },
}

impl Shared {
    /// The power, as a residue.
    fn power(&self, ring: &MontgomeryRepr) -> UBig {
        match self {
            Self::SqrtMinusOne(exponent) => ring.reduce(UBig::from(2u8)).pow(exponent).residue(),
            Self::NonResidue { z, odd } => ring.reduce(UBig::from(*z)).pow(odd).residue(),
        }
    }
}

impl RootPlan {
    /// The plan for the odd `n`: no power is taken here.
    fn new(n: &UBig) -> Self {
        let n_minus_1 = n - UBig::ONE;
        let s = n_minus_1.trailing_zeros().expect("n is odd");
        // (n − 1) / 2^(s+1) + 1: (odd + 1) / 2, and (n + 1)/4, (n + 3)/8 for s = 1, 2
        let exponent = (&n_minus_1 >> (s + 1)) + UBig::ONE;
        let shared = match s {
            1 => None,
            2 => Some(Shared::SqrtMinusOne(&n_minus_1 >> 2usize)),
            _ => {
                let odd = &n_minus_1 >> s;
                // the least quadratic non-residue
                let mut shared = None;
                for z in 2..=NON_RESIDUE_LIMIT {
                    match UBig::from(z).checked_jacobi(n) {
                        Some(1) => {}
                        Some(-1) => {
                            shared = Some(Shared::NonResidue { z, odd });
                            break;
                        }
                        // a number not coprime to n: n is composite, no root is to be found
                        _ => break,
                    }
                }
                shared
            }
        };
        Self { s, exponent, shared }
    }

    /// A square root of the `element` modulo n; `None` when there is none,
    /// as for a character of a composite n.  The root is verified, so it is
    /// a true root whatever n is.  `power` is the power of [`Self::shared`],
    /// taken by whichever needs it first.
    fn root<'a>(&self, ring: &'a MontgomeryRepr, element: Montgomery<'a>, power: &OnceLock<UBig>) -> Option<Montgomery<'a>> {
        let residue = element.residue();
        if residue.is_zero() {
            return None;
        }
        if residue.is_one() {
            return Some(element);
        }
        let mut root = element.pow(&self.exponent);
        match &self.shared {
            // element^((n-1)/4) = -1: the candidate is a root of -element
            Some(shared @ Shared::SqrtMinusOne(_)) if root.sqr() != element => {
                let sqrt_minus_one = power.get_or_init(|| shared.power(ring)).clone();
                root = &root * &ring.reduce(sqrt_minus_one);
            }
            Some(shared @ Shared::NonResidue { .. }) => {
                // Tonelli–Shanks: root = a^((odd+1)/2) and T = root^2 = a^(odd+1); the
                // powers of a^odd are followed through T, which is a itself at the end
                let generator = power.get_or_init(|| shared.power(ring)).clone();
                let mut c = ring.reduce(generator);
                let mut big = root.sqr();
                let mut m = self.s;
                while big != element {
                    // the least i < m with (a^odd)^(2^i) = 1, that is T^(2^i) = a^(2^i)
                    let (mut t, mut a) = (big.clone(), element.clone());
                    let mut i = 0;
                    while t != a && i < m {
                        t = t.sqr();
                        a = a.sqr();
                        i += 1;
                    }
                    if i == m {
                        return None;
                    }
                    // b = c^(2^(m-i-1)), then c = b^2, T = T·b^2 and root = root·b
                    let mut b = c.clone();
                    for _ in 0..m - i - 1 {
                        b = b.sqr();
                    }
                    c = b.sqr();
                    big = &big * &c;
                    root = &root * &b;
                    m = i;
                }
            }
            _ => {
                // n ≡ 1 (mod 8) without a non-residue: no root
                if self.s > 2 {
                    return None;
                }
            }
        }
        (root.sqr() == element).then_some(root)
    }
}

/// One curve order of the current batch.
#[derive(Debug, Clone)]
struct Entry {
    /// The order m.
    m: UBig,
    /// The cofactor q of m after the small primes were removed.
    q: UBig,
    /// The discriminant, as an index into the pool.
    disc: usize,
    /// Whether the v of 4n = t^2 + |D| v^2 is even.
    veven: bool,
    /// 0: untested; 1: probable prime, not yet used; 2: composite, used or
    /// without a way to a curve.
    status: u8,
    /// The estimated realisation cost for this n.
    cost: f64,
}

/// A candidate for one step with n: the discriminant D, a curve order
/// m = k q with q a probable prime, and what is needed to get a curve.
#[derive(Debug, Clone)]
pub struct Candidate {
    /// The discriminant, as an index into the pool.
    pub disc: usize,
    /// The order m of the curve.
    pub m: UBig,
    /// The probable prime q dividing m; the next number of the chain.
    pub q: UBig,
    /// Whether the v of 4n = t^2 + |D| v^2 is even.
    pub veven: bool,
    /// The estimated realisation cost for this n.
    pub cost: f64,
    /// Whether to build the class field tower, and on which discriminant (D or 4D).
    pub tower: Option<i64>,
    /// The genus characters p^* and q0 of D ...
    pub pstar: Vec<i64>,
    /// ... and their square roots modulo n (2 sqrt(q0) for q0 = -4, 8, -8).
    pub sqrts: Vec<UBig>,
}

impl Entry {
    /// The estimated cost per bit gained: the realisation plus the scan that
    /// found the cofactor, in scalar multiplications.
    fn score(&self, bits: usize, threads: usize) -> f64 {
        (self.cost + scan_cost(bits, threads)) / (bits.saturating_sub(self.q.bit_len()).max(1) as f64)
    }
}

/// The candidate a journal keeps ([`crate::progress::Choice`]) for `n`
/// again, for a descent that is resumed: the discriminant has to be in the
/// pool, and n to have the square roots of its genus characters modulo it,
/// which are computed anew.  `None` otherwise.
pub(crate) fn candidate_again(pool: &Pool, n: &UBig, choice: &crate::progress::Choice) -> Option<Candidate> {
    let disc = pool.discs.iter().position(|disc| disc.d == choice.d)?;
    let d = &pool.discs[disc];
    let ring = MontgomeryRepr::new(n.clone());
    let mut pstar = Vec::with_capacity(d.fac.len() + 1);
    let mut sqrts = Vec::with_capacity(d.fac.len() + 1);
    for &f in &d.fac {
        let p = pool.primes[f as usize];
        let p = if p % 4 == 1 { p as i64 } else { -(p as i64) };
        pstar.push(p);
        sqrts.push(ring.reduce(IBig::from(p)).sqrt()?.residue());
    }
    if d.q0 != 1 {
        pstar.push(d.q0);
        // 2 sqrt(q0) for q0 = -4, 8, -8
        sqrts.push((ring.reduce(IBig::from(d.q0)).sqrt()?.residue() << 1usize) % n);
    }
    Some(Candidate {
        disc,
        m: choice.m.clone(),
        q: choice.q.clone(),
        veven: choice.veven,
        cost: disc::cost(d, choice.veven, n.bit_len(), None, None),
        tower: disc::use_tower(d, choice.veven),
        pstar,
        sqrts,
    })
}

/// The state of the search for the candidates of one number.
pub struct Scan<'a> {
    n: UBig,
    bits: usize,
    pool: &'a Pool,
    threads: usize,
    /// The trial division exponent, fixed for the whole chain.
    chain_tdivexp: u32,
    /// The ring of the square roots.
    ring: MontgomeryRepr,
    /// (p^* / n) for each prime of the set: 0 unknown, else 1 or -1.
    sym: Vec<i8>,
    /// (-4 / n), (8 / n), (-8 / n).
    sym2: [i8; 3],
    /// n mod 5, 7, 11 and 13: which levels of a class field tower a Kummer
    /// descent can take ([`disc::kummer_wanted`]).
    nmodp: [u64; 4],
    /// The square roots of the p^* and of -1, 2, -2.
    sqrt: Vec<Root>,
    sqrt2: [Root; 3],
    /// Tonelli–Shanks for this n, made at the first [`Scan::prefetch`].
    plan: Option<RootPlan>,
    /// The primes that are in the set.
    active: Vec<bool>,
    /// The discriminants already used for this n.
    used: Vec<bool>,
    /// The next prime of the set to consider.
    pprime: usize,
    /// The minimum gain in bits.
    delta: u32,
    /// The admissible range of the cofactors.
    qmin: UBig,
    qmax: UBig,
    /// The current batch, sorted by score ([`Entry::score`]); the first
    /// `bpos` are tested.
    batch: Vec<Entry>,
    bpos: usize,
    /// The realisation cost (in scalar multiplications) up to which a
    /// probable prime is taken as it comes; dearer ones are [`parked`].
    patience: f64,
    /// Probable primes dearer than `patience`: they wait until the pool is
    /// exhausted, and are taken then when they are still cheaper than giving
    /// up ([`Scan::unpark`]).
    parked: Vec<Entry>,
    /// What the proof this scan belongs to has cost so far, in scalar
    /// multiplications at the size of its input ([`Scan::unpark`]);
    /// `None` when a parked candidate is taken whatever it costs
    /// ([`Pool::set_take_dear`]).
    spent: Option<f64>,
    /// The q's already tried for this n.
    tried: Vec<UBig>,
}

impl<'a> Scan<'a> {
    /// The search for the candidates for `n`, an odd probable prime.
    ///
    /// `chain_tdivexp` is the trial division exponent of the whole chain
    /// ([`crate::params::tune`] gives it for the size of the input).
    pub fn new(n: &UBig, pool: &'a Pool, chain_tdivexp: u32, threads: usize) -> Self {
        assert!(n.bit(0), "the scan needs an odd n");
        let bits = n.bit_len();
        let n8 = mod_small(n, 8);
        let sym2 = [
            if n8 % 4 == 1 { 1 } else { -1 },
            if n8 == 1 || n8 == 7 { 1 } else { -1 },
            if n8 == 1 || n8 == 3 { 1 } else { -1 },
        ];
        // The minimum gain is half the bits removed on average by the trial division
        // (Franke, Kleinjung, Morain, Wirth) for large n.
        let delta = if bits >= THREAD_BITS { chain_tdivexp / 2 + 1 } else { 1 };
        // q must exceed (n^(1/4) + 1)^2; (floor(n^(1/4)) + 2)^2 suffices
        let fourth = n.nth_root(4) + UBig::from(2u8);
        let qmin = &fourth * &fourth;
        let qmax = n >> delta as usize;
        let count = pool.primes.len();
        Self {
            n: n.clone(),
            bits,
            pool,
            threads,
            chain_tdivexp,
            ring: MontgomeryRepr::new(n.clone()),
            sym: vec![0; count],
            sym2,
            nmodp: crate::classpoly::kummer::DEGREES.map(|p| mod_small(n, p as u64)),
            sqrt: vec![Root::Unknown; count],
            sqrt2: std::array::from_fn(|_| Root::Unknown),
            plan: None,
            active: vec![false; count],
            used: vec![false; pool.discs.len()],
            pprime: 0,
            delta,
            qmin,
            qmax,
            batch: Vec::new(),
            bpos: 0,
            patience: PATIENCE,
            parked: Vec::new(),
            spent: Some(0.0),
            tried: Vec::new(),
        }
    }

    /// What the proof has cost so far, the building of the pool included:
    /// the parking of dear candidates compares their realisation with
    /// starting over, which costs about as much ([`Scan::unpark`]).
    pub(crate) fn set_spent(&mut self, spent: f64) {
        self.spent = Some(spent);
    }

    /// A parked candidate is taken when the pool is exhausted, whatever its
    /// cost.  The proofs say it through [`Pool::set_take_dear`]; the tests
    /// say it to a scan directly.
    #[cfg(test)]
    pub(crate) fn take_dear_candidates(&mut self) {
        self.spent = None;
    }

    /// Takes the probable primes that were parked as too dear, and stops
    /// parking: called when the pool is exhausted.  Starting over with a
    /// larger pool costs about what the proof has cost so far, so a parked
    /// candidate is taken only when its realisation is cheaper than that.
    /// Returns whether any was left.
    fn unpark(&mut self) -> bool {
        let budget = self.spent.unwrap_or(f64::INFINITY);
        self.parked.retain(|entry| entry.cost <= budget);
        self.patience = f64::INFINITY;
        self.bpos = self.batch.len();
        let any = !self.parked.is_empty();
        self.batch.extend(self.parked.drain(..).map(|entry| Entry { status: 1, ..entry }));
        any
    }

    /// The number this scan works on.
    pub fn n(&self) -> &UBig {
        &self.n
    }

    /// The cofactor q of a candidate that did not work out: it is not returned again.
    pub fn exclude(&mut self, q: &UBig) {
        self.tried.push(q.clone());
    }

    /// sqrt(D) modulo n from the cached roots; `None` if a root is missing.
    fn sqrt_disc(&self, d: &Disc) -> Option<UBig> {
        let mut r = match d.q0 {
            1 => UBig::ONE,
            q0 => {
                let j = match q0 {
                    -4 => 0,
                    8 => 1,
                    _ => 2,
                };
                match &self.sqrt2[j] {
                    Root::Ok(s) => (s << 1usize) % &self.n,
                    _ => return None,
                }
            }
        };
        for &f in &d.fac {
            match &self.sqrt[f as usize] {
                Root::Ok(s) => r = &r * s % &self.n,
                _ => return None,
            }
        }
        Some(r)
    }

    /// Computes the square roots that the discriminants `idx` need and that
    /// are not there yet, on the worker threads.
    fn prefetch(&mut self, idx: &[usize]) {
        let count = self.pool.primes.len();
        let mut need2 = [false; 3];
        let mut need = vec![false; count];
        for &i in idx {
            let d = &self.pool.discs[i];
            match d.q0 {
                -4 => need2[0] = true,
                8 => need2[1] = true,
                -8 => need2[2] = true,
                _ => {}
            }
            for &f in &d.fac {
                need[f as usize] = true;
            }
        }
        // -1, -2, -3 stand for -1, 2, -2
        let mut which: Vec<i64> = (0..3)
            .filter(|&j| need2[j] && self.sqrt2[j] == Root::Unknown)
            .map(|j| -1 - j as i64)
            .collect();
        which.extend((0..count).filter(|&k| need[k] && self.sqrt[k] == Root::Unknown).map(|k| k as i64));

        let Self { pool, threads, plan, n, ring, .. } = self;
        let plan = plan.get_or_insert_with(|| RootPlan::new(n));
        // the power the elements may share is a task of its own, the first one; an
        // element that needs it before it is there waits for it
        let power = OnceLock::new();
        let setup = usize::from(plan.shared.is_some());
        let primes = &pool.primes;
        let mut roots = par::map(which.len() + setup, *threads, |i| {
            if i < setup {
                power.set(plan.shared.as_ref().expect("a shared power").power(ring)).ok();
                return None;
            }
            let w = which[i - setup];
            let value: IBig = if w >= 0 {
                let p = primes[w as usize];
                if p % 4 == 1 { p.into() } else { -IBig::from(p) }
            } else {
                match -w {
                    1 => -IBig::ONE,
                    2 => IBig::from(2u8),
                    _ => -IBig::from(2u8),
                }
            };
            // None: the Jacobi symbol is 1 but there is no root, so n is composite
            plan.root(ring, ring.reduce(value), &power).map(|root| root.residue())
        });
        for (w, root) in which.into_iter().zip(roots.drain(setup..)) {
            let state = root.map_or(Root::Failed, Root::Ok);
            if w >= 0 {
                self.sqrt[w as usize] = state;
            } else {
                self.sqrt2[(-w - 1) as usize] = state;
            }
        }
    }

    /// The possible orders n + 1 - t of the curves with endomorphism ring of
    /// discriminant D, for the solution (t, v) of Cornacchia; negative ones are dropped.
    fn orders(&self, d: &Disc, t: &UBig, v: &UBig) -> Vec<UBig> {
        let np1 = self.n.as_ibig() + IBig::ONE;
        let t = t.as_ibig();
        let mut ms = vec![&np1 + t, &np1 - t];
        match d.d {
            -4 => {
                let u = v << 1usize;
                ms.push(&np1 + u.as_ibig());
                ms.push(&np1 - u.as_ibig());
            }
            -3 => {
                let u = v * UBig::from(3u8);
                let m2 = (t + u.as_ibig()) >> 1usize;
                let m3 = (t - u.as_ibig()) >> 1usize;
                ms.push(&np1 + &m2);
                ms.push(&np1 - &m2);
                ms.push(&np1 + &m3);
                ms.push(&np1 - &m3);
            }
            _ => {}
        }
        ms.into_iter().filter(|m| m.sign() == Sign::Positive).map(|m| m.unsigned_abs()).collect()
    }

    /// Collects the next batch of orders: the prime set is extended, in
    /// increasing order and skipping the non-residues, until the
    /// discriminants that become available are expected to yield about
    /// [`MIN_PRIME`] prime cofactors; then square roots, Cornacchia, removal
    /// of the small prime factors with one remainder tree, and the admissible
    /// cofactors sorted by score.  Returns the number of cofactors, 0 when the
    /// primes are exhausted.
    fn fill_batch(&mut self, primorial: &mut dyn FnMut(u32) -> Arc<Primorial>) -> usize {
        let nprimes = self.pool.primes.len();
        // Down the chain of a small input the primorial's size matters: the
        // size-tuned bound rather than the input's.
        let tdivexp = if self.bits < THREAD_BITS {
            cst::tune(self.bits).2.min(self.chain_tdivexp)
        } else {
            self.chain_tdivexp
        };
        // the estimate is optimistic: the admissibility of a cofactor is not accounted for
        let prob_prime = 1.7811 * tdivexp as f64 / self.bits as f64;

        let mut orders: Vec<(UBig, usize, bool)> = Vec::new();
        let mut idx: Vec<usize> = Vec::new();
        self.batch.clear();
        self.bpos = 0;

        while orders.is_empty() && self.pprime < nprimes {
            let mut new_primes = 0usize;

            // extend the prime set until enough is expected
            let mut expected = 0.0;
            while expected < MIN_PRIME && self.pprime < nprimes {
                let k = self.pprime;
                self.pprime += 1;
                let p = self.pool.primes[k];
                if self.sym[k] == 0 {
                    self.sym[k] = if jacobi_u64(mod_small(&self.n, p), p) == 1 { 1 } else { -1 };
                }
                if self.sym[k] != 1 {
                    continue;
                }
                self.active[k] = true;
                new_primes += 1;

                // the discriminants that become available with p
                for &i in &self.pool.with_prime[k] {
                    let i = i as usize;
                    let d = &self.pool.discs[i];
                    let mut ok = !self.used[i];
                    match d.q0 {
                        -4 => ok = ok && self.sym2[0] == 1,
                        8 => ok = ok && self.sym2[1] == 1,
                        -8 => ok = ok && self.sym2[2] == 1,
                        _ => {}
                    }
                    for &f in &d.fac {
                        if f as usize != k && !self.active[f as usize] {
                            ok = false;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    self.used[i] = true;
                    idx.push(i);
                    // orders per success times the probability of a success, 2^(g-1) / h
                    let twists = match d.d {
                        -3 => 6.0,
                        -4 => 4.0,
                        _ => 2.0,
                    };
                    expected += prob_prime * twists / d.o as f64;
                }
            }
            // the discriminants without odd prime factor (-4, -8) on the first round
            if self.pprime <= new_primes + 1 {
                for i in 0..self.pool.discs.len() {
                    let d = &self.pool.discs[i];
                    if d.fac.is_empty() && !self.used[i] {
                        let ready = match d.q0 {
                            -4 => self.sym2[0] == 1,
                            8 => self.sym2[1] == 1,
                            -8 => self.sym2[2] == 1,
                            _ => false,
                        };
                        if ready {
                            self.used[i] = true;
                            idx.push(i);
                        }
                    }
                }
            }
            if idx.is_empty() {
                continue;
            }

            self.prefetch(&idx);

            // Cornacchia for all of them
            let found: Vec<Option<(Vec<UBig>, bool)>> = par::map(idx.len(), self.threads, |w| {
                let d = &self.pool.discs[idx[w]];
                let sqrt_d = self.sqrt_disc(d)?;
                let (t, v) = cornacchia(&self.n, d.d, &sqrt_d)?;
                Some((self.orders(d, &t, &v), !v.bit(0)))
            });
            for (w, result) in found.into_iter().enumerate() {
                if let Some((ms, veven)) = result {
                    for m in ms {
                        orders.push((m, idx[w], veven));
                    }
                }
            }
            idx.clear();
        }
        if orders.is_empty() {
            return 0;
        }

        // batch removal of the primes below 2^tdivexp: r_i = primorial mod m_i
        let primorial = primorial(tdivexp);
        let mlist: Vec<UBig> = orders.iter().map(|order| order.0.clone()).collect();
        let remainders = if primorial.chunks.is_empty() || self.threads <= 1 {
            trees::batch_remainders(&primorial.value, &mlist)
        } else {
            // the primorial is huge: its pieces are reduced modulo the product of the
            // orders separately, then the remainder tree
            let tree = trees::product_tree_with(mlist.clone(), self.threads);
            trees::remainder_tree_of_pieces(&primorial.chunks, &tree, self.threads)
        };
        let mut entries = Vec::new();
        for ((m, disc_index, veven), r) in orders.into_iter().zip(&remainders) {
            let mut g = Gcd::gcd(r, &m);
            if g.is_one() {
                continue; // no small factor at all: unusable
            }
            let mut q = m.clone();
            while !g.is_one() {
                q /= &g;
                g = Gcd::gcd(&q, &g);
            }
            if q < self.qmin || q > self.qmax {
                continue;
            }
            if self.tried.contains(&q) {
                continue;
            }
            let disc = &self.pool.discs[disc_index];
            // what the proof computed of the numerics already, for a
            // discriminant used at another level or in an earlier try: the
            // tower of this v, or H_D and its genus factor where there is no
            // tower.  The cache directory is not asked: the candidates of a
            // proof do not depend on what it happens to hold.
            let class = &self.pool.class;
            let cached = match disc::use_tower(disc, veven) {
                Some(tower) => class.tower_in_memory(tower),
                None => class.hilbert_in_memory(disc.d).then_some(false),
            };
            let cost = disc::cost(disc, veven, self.bits, cached, Some(&self.nmodp));
            entries.push(Entry { m, q, disc: disc_index, veven, status: 0, cost });
        }
        // the best candidate first: the first probable prime of the batch is then the
        // best of it, and no cofactor is tested beyond the round that finds it
        let score = |entry: &Entry| entry.score(self.bits, self.threads);
        entries.sort_unstable_by(|a, b| score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.q.cmp(&b.q)));
        self.batch = entries;
        self.bpos = 0;
        self.batch.len()
    }

    /// The next candidate for n: among the probable prime cofactors of the
    /// current batch, the one with the best estimated cost per bit gained
    /// that has not been returned yet; when the batch is used up, the next
    /// batch.  A probable prime whose realisation is dearer than
    /// [`PATIENCE`] scalar multiplications waits until the pool is exhausted
    /// and every gain has been tried: it is taken then rather than giving
    /// up, unless it is dearer than starting over ([`Scan::unpark`]).
    /// `None` when there is nothing left.
    pub fn next_candidate(&mut self, primorial: &mut dyn FnMut(u32) -> Arc<Primorial>) -> Option<Candidate> {
        loop {
            // no probable prime left to take: the next batch, or, when the pool is
            // exhausted, the dear ones that were parked
            if self.bpos >= self.batch.len() && !self.batch.iter().any(|e| e.status == 1) {
                if self.pprime >= self.pool.primes.len() {
                    // The prime set is exhausted without a candidate: an n for which few
                    // discriminants are usable (n = 7 mod 8 excludes every D = -4m, -8m with
                    // m = 3 mod 4) and no cofactor happened to be prime.  Before giving up,
                    // run the pool again with every gain accepted: the minimum gain is only
                    // a speed heuristic.  The square roots are kept.
                    if self.delta > 1 {
                        self.delta = 1;
                        self.qmax = &self.n >> 1usize;
                        self.pprime = 0;
                        self.active.iter_mut().for_each(|a| *a = false);
                        self.used.iter_mut().for_each(|u| *u = false);
                        self.batch.clear();
                        self.bpos = 0;
                        continue;
                    }
                    // nothing cheap with any gain: a dear probable prime will do
                    // if it is cheaper than starting over with a larger pool
                    if !self.unpark() {
                        return None;
                    }
                } else if self.fill_batch(primorial) == 0 {
                    continue;
                }
            }

            // Test the untested cofactors in the order of the batch, best score first: the
            // cofactors after the first probable prime all score worse, so the round that
            // finds it is the last one.  A dear one is parked, and the tests go on.
            let mut found = false;
            while self.bpos < self.batch.len() && !found {
                let chunk = self.threads.min(self.batch.len() - self.bpos);
                let qs: Vec<&UBig> = self.batch[self.bpos..self.bpos + chunk].iter().map(|e| &e.q).collect();
                // the cofactors have no small prime factors: straight to BPSW
                let probable = par::map(chunk, self.threads, |b| dashu_ntheory::is_probable_prime(qs[b]));
                for (b, is_probable) in probable.into_iter().enumerate() {
                    let entry = &mut self.batch[self.bpos + b];
                    entry.status = 2;
                    if is_probable {
                        if entry.cost > self.patience {
                            self.parked.push(entry.clone());
                        } else {
                            entry.status = 1;
                            found = true;
                        }
                    }
                }
                self.bpos += chunk;
            }

            // the best score among the probable primes that have not been returned
            let mut best: Option<(usize, f64)> = None;
            let mut hopeless: Vec<usize> = Vec::new();
            for (i, entry) in self.batch.iter().enumerate().take(self.bpos) {
                if entry.status != 1 {
                    continue;
                }
                let gain = self.bits.saturating_sub(entry.q.bit_len()).max(1) as f64;
                // the realisation cost plus the cost of the scan that found it, in units
                // of a scalar multiplication, per bit gained
                let score = (entry.cost + scan_cost(self.bits, self.threads)) / gain;
                if entry.cost >= 1e5 {
                    // never realised: no way to a curve
                    hopeless.push(i);
                    continue;
                }
                if best.is_none_or(|(_, best_score)| score < best_score) {
                    best = Some((i, score));
                }
            }
            for i in hopeless {
                self.batch[i].status = 2;
            }
            let Some((i, _)) = best else {
                continue;
            };

            let entry = &self.batch[i];
            let (disc_index, m, q, veven, cost) = (entry.disc, entry.m.clone(), entry.q.clone(), entry.veven, entry.cost);
            self.batch[i].status = 2;
            let d = &self.pool.discs[disc_index];
            let mut pstar = Vec::with_capacity(d.fac.len() + 1);
            let mut sqrts = Vec::with_capacity(d.fac.len() + 1);
            let mut complete = true;
            for &f in &d.fac {
                let p = self.pool.primes[f as usize];
                pstar.push(if p % 4 == 1 { p as i64 } else { -(p as i64) });
                match &self.sqrt[f as usize] {
                    Root::Ok(root) => sqrts.push(root.clone()),
                    _ => {
                        complete = false;
                        break;
                    }
                }
            }
            if d.q0 != 1 {
                let j = match d.q0 {
                    -4 => 0,
                    8 => 1,
                    _ => 2,
                };
                if let Root::Ok(root) = &self.sqrt2[j] {
                    pstar.push(d.q0);
                    sqrts.push((root << 1usize) % &self.n);
                } else {
                    complete = false;
                }
            }
            debug_assert!(complete, "a used discriminant has all its square roots");
            if !complete {
                return None;
            }
            self.batch[i].status = 2;
            return Some(Candidate {
                disc: disc_index,
                m,
                q,
                veven,
                cost,
                tower: disc::use_tower(d, veven),
                pstar,
                sqrts,
            });
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{IBig, Rng};
    use crate::nt::sieve::{is_prime_u64, primes_up_to};
    use dashu_int::monty::{IntoMontgomeryRing as _, MontgomeryRepr};

    /// A prime with `bits` bits, top bit set.
    pub(crate) fn random_prime(rng: &mut Rng, bits: usize) -> UBig {
        loop {
            let top = UBig::ONE << (bits - 1);
            let candidate = (rng.next_below(&top) << 1usize) | &top | UBig::from(1u8);
            if dashu_ntheory::is_probable_prime(&candidate) {
                return candidate;
            }
        }
    }

    fn has_solution(n: u64, abs_d: u64) -> bool {
        (0..).take_while(|&t| t * t <= 4 * n).any(|t| {
            let rest = 4 * n - t * t;
            rest % abs_d == 0 && {
                let v = (rest / abs_d) as f64;
                let r = v.sqrt() as u64;
                [r - 1, r, r + 1].iter().any(|&s| s * s == rest / abs_d)
            }
        })
    }

    #[test]
    fn cornacchia_as_in_flint() {
        let mut rng = Rng::from_seed(20261207);
        let mut successes = 0;
        for _ in 0..200 {
            // random prime and small discriminant with (d / n) = 1
            let bits = 10 + (rng.next_u64() % 290) as usize;
            let n = random_prime(&mut rng, bits);
            let d = loop {
                let d = -((3 + rng.next_u64() % 400) as i64);
                if (-d) % 4 != 3 && (-d) % 4 != 0 {
                    continue;
                }
                if crate::nt::jacobi_i64(d, &n) == 1 {
                    break d;
                }
            };
            let abs = UBig::from(d.unsigned_abs());
            let ring = MontgomeryRepr::new(n.clone());
            let sqrt_d = ring.reduce(IBig::from(d)).sqrt().expect("a square root exists").residue();
            match cornacchia(&n, d, &sqrt_d) {
                Some((t, v)) => {
                    successes += 1;
                    assert_eq!(&t * &t + &abs * &v * &v, n.clone() << 2usize, "n = {n}, d = {d}");
                }
                None => {
                    // n small enough: there really is no solution
                    if n.bit_len() <= 20 {
                        let nn = n.to_be_bytes().iter().fold(0u64, |acc, &byte| acc << 8 | byte as u64);
                        assert!(!has_solution(nn, d.unsigned_abs()), "missed a solution: n = {nn}, d = {d}");
                    }
                }
            }
        }
        assert!(successes >= 15, "{successes} successes out of 200: the test says nothing");
    }

    #[test]
    fn cornacchia_small_cases() {
        // 4 . 7 = 28 = 2^2 + 3 * 2^2 = 2^2 + 4 * 2^2 = 6^2 + 4 * (1/2)... t^2 + |d| v^2 = 4n
        let n = UBig::from(7u8);
        let ring = MontgomeryRepr::new(n.clone());
        let mut found = 0;
        for d in [-3i64, -4, -8, -11, -19, -20, -24, -43] {
            let abs = UBig::from(d.unsigned_abs());
            let Some(sqrt_d) = ring.reduce(IBig::from(d)).sqrt() else {
                assert_eq!(crate::nt::jacobi_i64(d, &n), -1, "d = {d}");
                continue;
            };
            assert_eq!(crate::nt::jacobi_i64(d, &n), 1, "d = {d}");
            if let Some((t, v)) = cornacchia(&n, d, &sqrt_d.residue()) {
                found += 1;
                assert_eq!(&t * &t + &abs * &v * &v, UBig::from(28u8), "d = {d}");
            }
        }
        assert!(found >= 2, "{found}");
        // the square root may be given unreduced
        assert_eq!(
            cornacchia(&n, -3, &(UBig::from(2u8) + &n * UBig::from(5u8))),
            cornacchia(&n, -3, &UBig::from(2u8))
        );
    }

    #[test]
    fn glue_primality() {
        // is_probable_prime against the sieve, up to 2^20 in both directions
        let primes = primes_up_to(1 << 20);
        let mut k = 0;
        for n in 0u64..1 << 20 {
            let expected = k < primes.len() && primes[k] as u64 == n;
            if expected {
                k += 1;
            }
            assert_eq!(dashu_ntheory::is_probable_prime(&UBig::from(n)), expected, "n = {n}");
        }
        // Mersenne numbers: composite ones must be rejected, prime ones accepted
        for e in [11usize, 23, 29, 37, 41, 43, 47, 53, 59, 71, 79, 83, 97, 131] {
            assert!(!dashu_ntheory::is_probable_prime(&(UBig::from(2u8).pow(e) - UBig::ONE)), "2^{e} - 1");
        }
        for e in [13usize, 17, 19, 31, 61, 89, 107, 127] {
            assert!(dashu_ntheory::is_probable_prime(&(UBig::from(2u8).pow(e) - UBig::ONE)), "2^{e} - 1");
        }
    }

    #[test]
    fn glue_sqrt() {
        // r^2 = a, the smaller root, None exactly when the Jacobi symbol is -1
        let mut rng = Rng::from_seed(4);
        for &bits in &[64usize, 128, 512] {
            let p = random_prime(&mut rng, bits);
            let ring = MontgomeryRepr::new(p.clone());
            let mut residues = 0;
            for _ in 0..200 {
                let a = rng.next_below(&p);
                let jacobi = a.checked_jacobi(&p).unwrap();
                match ring.reduce(a.clone()).sqrt() {
                    Some(r) => {
                        residues += 1;
                        let r = r.residue();
                        assert_eq!(jacobi, 1);
                        assert_eq!(&r * &r % &p, a);
                        assert!(r <= &p - &r, "the smaller root");
                    }
                    None => assert_eq!(jacobi, -1),
                }
            }
            assert!((70..130).contains(&residues), "{residues} residues out of 200");
        }
        let ring = MontgomeryRepr::new(UBig::from(17u8));
        assert!(ring.reduce(0u8).sqrt().unwrap().is_zero());
        assert!(ring.reduce(1u8).sqrt().is_some());
        assert!(ring.reduce(3u8).sqrt().is_none());
    }

    #[test]
    fn glue_jacobi() {
        // checked_jacobi against Euler's criterion
        for p in [3u64, 5, 13, 17, 29, 41, 97, 193, 65537, 97 + 2] {
            if !is_prime_u64(p) {
                continue;
            }
            let p_big = UBig::from(p);
            let ring = MontgomeryRepr::new(p_big.clone());
            let half = (&p_big - UBig::ONE) >> 1usize;
            for a in 1..p {
                let a_big = UBig::from(a);
                let euler = ring.reduce(a_big.clone()).pow(&half).residue();
                let expected = if euler == UBig::ONE { 1 } else { -1 };
                assert_eq!(a_big.checked_jacobi(&p_big), Some(expected), "a = {a}, p = {p}");
                assert_eq!(a_big.checked_legendre(&p_big), Some(expected), "a = {a}, p = {p}");
            }
        }
        // the Kronecker symbol agrees with the Jacobi symbol on odd denominators,
        // and (a/n) = (-1/n) . (|a|/n) for negative a
        let n = UBig::from(1000003u64);
        let minus_one = (n.clone() - UBig::ONE).checked_jacobi(&n).unwrap();
        assert_eq!(minus_one, -1);
        for a in [3u64, 5, 7, 11, 13, 101] {
            let a_big = UBig::from(a);
            assert_eq!(a_big.kronecker(&n), a_big.checked_jacobi(&n).unwrap(), "a = {a}");
            assert_eq!((n.clone() - a).checked_jacobi(&n), Some(minus_one * a_big.checked_jacobi(&n).unwrap()), "a = {a}");
        }
        // even n: no Jacobi symbol
        assert_eq!(UBig::from(5u8).checked_jacobi(&UBig::from(8u8)), None);
    }
    #[test]
    fn primorial_pieces() {
        let whole = Primorial::new(16, 1);
        let pieces = Primorial::new(16, 8);
        assert!(whole.chunks.is_empty());
        assert_eq!(pieces.chunks.len(), 8);
        assert_eq!(whole.value, pieces.value);
        assert_eq!(trees::product(pieces.chunks.iter().cloned()), whole.value);
        assert_eq!(Primorial::new(0, 8).value, UBig::ONE);
        assert_eq!(Primorial::new(1, 8).value, UBig::from(2u8));
        assert_eq!(Primorial::new(2, 8).value, UBig::from(6u8));
    }

    fn primorial_on_demand() -> impl Fn(u32) -> Arc<Primorial> {
        move |e| Arc::new(Primorial::new(e, 1))
    }

    /// Every candidate satisfies what the scan promises: m is one of the possible orders
    /// for D, i.e. 4n = t^2 + |D| v^2 with t = n + 1 - m up to the sign and the other
    /// orders of D = -3, -4; q divides m, is a probable prime and lies in the admissible range.
    fn check_candidate(n: &UBig, pool: &Pool, cand: &Candidate, tdivexp: u32) {
        let d = &pool.discs[cand.disc];
        let four_n = n << 2usize;
        // t = |n + 1 - m|
        let np1 = n + UBig::ONE;
        let t = if np1 > cand.m { &np1 - &cand.m } else { &cand.m - &np1 };
        let rest = &four_n - &t * &t;
        let abs_d = UBig::from(d.d.unsigned_abs());
        let (quotient, rem) = rest.clone().div_rem(&abs_d);
        assert!(rem.is_zero(), "4n - t^2 not divisible by |D|: D = {}, n = {n}, m = {}", d.d, cand.m);
        let (v, excess) = quotient.sqrt_rem();
        assert!(excess.is_zero(), "4n - t^2 = |D| v^2 fails: D = {}, n = {n}, m = {}", d.d, cand.m);
        if d.d == -4 {
            assert!((!t.bit(0)) , "t even for D = -4");
        }
        assert_eq!(cand.veven, !v.bit(0));
        // the genus characters are all 1: the roots are really square roots
        for (&pstar, root) in cand.pstar.iter().zip(&cand.sqrts) {
            let square = root * root % n;
            let expected = IBig::from(pstar).into_monty(&MontgomeryRepr::new(n.clone())).residue();
            assert_eq!(square, expected, "sqrt({pstar}) mod n");
        }
        assert_eq!(cand.pstar.len(), d.fac.len() + usize::from(d.q0 != 1));
        if d.q0 != 1 {
            assert_eq!(cand.pstar.last(), Some(&d.q0));
        }
        assert!((&cand.m % &cand.q).is_zero(), "q divides m");
        assert!(&cand.m / &cand.q > UBig::ONE, "m = q");
        assert!(dashu_ntheory::is_probable_prime(&cand.q), "q = {}", cand.q);
        let fourth = n.nth_root(4) + UBig::from(2u8);
        let qmin = &fourth * &fourth;
        let delta = if n.bit_len() >= THREAD_BITS { tdivexp / 2 + 1 } else { 1 };
        let qmax = n >> delta as usize;
        assert!(cand.q >= qmin, "q below qmin");
        // (the scan may have lowered the gain to 1 in the perseverance mode)
        assert!(cand.q <= (n >> 1usize), "q above n / 2");
        let _ = qmax;
        assert_eq!(cand.tower, disc::use_tower(d, cand.veven));
    }

    #[test]
    fn scan_candidates() {
        let mut rng = Rng::from_seed(11);
        let mersenne = UBig::from(2u8).pow(521) - UBig::ONE;
        let centennial = UBig::from(10u8).pow(100) + UBig::from(267u32);
        assert!(dashu_ntheory::is_probable_prime(&mersenne) && dashu_ntheory::is_probable_prime(&centennial));
        for n in [mersenne, centennial, random_prime(&mut rng, 1024), random_prime(&mut rng, 2048)] {
            let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &crate::prove::Params::default(), None);
            assert!(!pool.discs.is_empty());
            for &threads in &[1usize, 3] {
                let mut scan = Scan::new(&n, &pool, tdivexp, threads);
                // the first candidate must come; a small pool may then be exhausted, which
                // `prove` answers with a larger one
                let mut found = 0;
                while let Some(cand) = scan.next_candidate(&mut primorial_on_demand()) {
                    check_candidate(&n, &pool, &cand, tdivexp);
                    scan.exclude(&cand.q);
                    found += 1;
                    if found == 4 {
                        break;
                    }
                }
                assert!(found >= 1, "no candidate for a {}-bit prime with {threads} threads", n.bit_len());
            }
        }
    }

    #[test]
    fn dear_candidates_wait() {
        // With no patience at all every probable prime is parked, and the scan
        // still finds candidates: it runs the whole pool, lowers the gain and
        // runs it again, and only then takes a dear one.
        let mut rng = Rng::from_seed(11);
        let n = random_prime(&mut rng, 1024);
        let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &crate::prove::Params::default(), None);
        let mut reference = Scan::new(&n, &pool, tdivexp, 1);
        let first = reference.next_candidate(&mut primorial_on_demand()).expect("a candidate");
        check_candidate(&n, &pool, &first, tdivexp);
        let mut scan = Scan::new(&n, &pool, tdivexp, 1);
        scan.patience = 0.0;
        // a proof that has cost a thousand million scalar multiplications
        // already: starting over is dearer than any candidate
        scan.set_spent(1e9);
        let cand = scan.next_candidate(&mut primorial_on_demand()).expect("a candidate");
        check_candidate(&n, &pool, &cand, tdivexp);
        assert_eq!((scan.pprime, scan.delta), (pool.primes.len(), 1));
        assert_eq!(scan.patience, f64::INFINITY);
        assert!(scan.parked.is_empty() && scan.batch.iter().filter(|e| e.status == 1).all(|e| e.cost > 0.0));
        // the next ones come without parking any more
        let mut scan = scan;
        scan.exclude(&cand.q);
        let mut found = 1;
        while let Some(cand) = scan.next_candidate(&mut primorial_on_demand()) {
            check_candidate(&n, &pool, &cand, tdivexp);
            scan.exclude(&cand.q);
            found += 1;
        }
        assert!(found >= 2, "{found}");

        // A parked candidate is not taken when starting over with a larger pool
        // is cheaper: here nothing has been spent yet.
        let mut scan = Scan::new(&n, &pool, tdivexp, 1);
        scan.patience = 0.0;
        scan.set_spent(0.0);
        assert!(scan.next_candidate(&mut primorial_on_demand()).is_none());
        assert!(scan.parked.is_empty() && scan.patience == f64::INFINITY);
        // and it is whatever its cost when the proof is told to take dear candidates
        let mut scan = Scan::new(&n, &pool, tdivexp, 1);
        scan.patience = 0.0;
        scan.take_dear_candidates();
        let cand = scan.next_candidate(&mut primorial_on_demand()).expect("a candidate");
        check_candidate(&n, &pool, &cand, tdivexp);
    }

    #[test]
    fn scan_enlarges_the_pool() {
        // FLINT's regression case: a 1950-bit prime with n = 7 mod 8, for which few
        // discriminants are usable and which has, by chance, no prime cofactor among
        // those of the default pool: the prover must enlarge the pool, not give up.
        let text = "88363814595325262951445720094930589777897145434462564937225488250994905022645222622725601396515582699063218221298025377608393118898106025205715037109591592612870685613877007100075133857203704904169022111933792777110350644611870624711587786863084348383335529279048305428172521478762017194976755312496362372974683031007992968097665280297619129559210622475419066399613556576823984180069109344036197352261142667486746457452339168941999567662039924945596078213579199882014901965117705901630993160274997938406439568014705038962747091037015881295787311820800467719372094876330311922693956283303";
        let n: UBig = text.parse().unwrap();
        assert_eq!(n.bit_len(), 1950);
        assert_eq!(mod_small(&n, 8), 7);
        assert!(dashu_ntheory::is_probable_prime(&n));
        let params = crate::prove::Params::default();
        let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &params, None);
        let mut scan = Scan::new(&n, &pool, tdivexp, 4);
        assert!(scan.next_candidate(&mut primorial_on_demand()).is_none(), "a candidate at the default pool");
        // the next try: twice the primes.  The only cofactor is dear (h = 104
        // without Weber's function: a level of degree 13 by polynomial powers),
        // so the scan takes it only when told not to start over any more.
        let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 1, &params, None);
        let mut scan = Scan::new(&n, &pool, tdivexp, 4);
        scan.take_dear_candidates();
        let mut found = 0;
        while let Some(cand) = scan.next_candidate(&mut primorial_on_demand()) {
            check_candidate(&n, &pool, &cand, tdivexp);
            scan.exclude(&cand.q);
            found += 1;
        }
        assert!(found >= 1, "no candidate with the enlarged pool");
    }

    /// The roots of the plan are roots, for every n modulo 8 and for composite
    /// moduli too, and there is one exactly when dashu-int's square root finds one.
    #[test]
    fn the_roots_of_the_plan() {
        let mut rng = Rng::from_seed(11);
        let mut shapes = [0usize; 4];
        let mut compared = 0;
        while shapes.iter().any(|&count| count < 3) || compared < 200 {
            let bits = [70usize, 130, 200, 400, 1024][compared % 5];
            // a probable prime, or a product of two of them
            let prime = compared % 2 == 0;
            let n = if prime {
                let n = random_prime(&mut rng, bits);
                shapes[((mod_small(&n, 8) - 1) / 2) as usize] += 1;
                n
            } else {
                random_prime(&mut rng, bits / 2 + 8) * random_prime(&mut rng, bits - bits / 2 - 8)
            };
            let ring = MontgomeryRepr::new(n.clone());
            let plan = RootPlan::new(&n);
            for _ in 0..6 {
                let a = rng.next_below(&n) | UBig::ONE;
                let element = ring.reduce(a.clone());
                let ours = plan.root(&ring, ring.reduce(a), &OnceLock::new());
                if let Some(root) = &ours {
                    assert_eq!(root.sqr(), element, "{n}");
                }
                if prime {
                    assert_eq!(ours.is_some(), element.sqrt().is_some(), "{n}");
                }
                compared += 1;
            }
        }
        assert!(shapes.iter().all(|&count| count >= 3));
    }
}
