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
//! primes are in the set and its character at 2 is 1.  The set grows until the
//! available discriminants are expected to yield a few prime cofactors
//! ([`MIN_PRIME`]).  The pool has sizes ([`shape`]); a scan sees the first,
//! and when it has nothing left the descent has it see the next
//! ([`Scan::enlarge`]): the scan goes on where it is, with the primes and
//! the discriminants that the size adds.  Then the square roots are taken,
//! Cornacchia is run for all of them, the small prime factors of the orders
//! are removed with one remainder tree, and the admissible cofactors are
//! sorted by their estimated cost per bit gained and tested in that order,
//! each with a strong Miller–Rabin round to base 2: the first to pass is the
//! candidate ([`Scan::next_candidate`]).  When the prime set is exhausted
//! without one, the cofactors of a gain below the minimum, which the batches
//! kept apart, are tested before the scan gives up.  That is one half of the
//! Baillie–PSW test, and a cofactor that passes it is a probable prime as far
//! as this module goes.  The other half, the strong Lucas test, is run where
//! the chain is realised, on the one cofactor of each level that it keeps
//! ([`crate::realise`]): by the hundred here, all but a few fail the cheaper
//! half, and the dearer one is needed once a level.
//!
//! The square roots and the Miller–Rabin rounds are powers, and go to the
//! proof's [`Engine`](crate::engine::Engine): a thread a power on the CPU, or
//! a level's worth in one batch on the GPU.  The rest (the symbols,
//! Cornacchia, the trees) runs on the threads.

use std::collections::HashSet;
use std::path::Path;
use std::sync::{Arc, RwLock};
use std::time::Instant;

use dashu_base::{BitTest as _, Gcd, UnsignedAbs as _};
use dashu_int::monty::MontgomeryRepr;
use dashu_int::{IBig, Sign, UBig};
use num_modular::ModularSymbols as _;

use crate::disc::{self, Disc};
use crate::engine::Engine;
use crate::nt::trees;
use crate::params::{self as cst, MIN_PRIME, THREAD_BITS};
use crate::par;
use crate::prove::Params;

/// The largest prime set the pool is enlarged to.
pub(crate) const PMAX_MAX: u64 = 100_000;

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

// Modified Cornacchia (Cohen, Algorithm 1.5.3), from dashu-quadratic: for a
// discriminant `d < 0` with `d = 0 or 1 (mod 4)`, an odd `n` with
// `gcd(n, d) = 1` and a square root of `d` modulo `n`, `t, v >= 0` with
// `t^2 + |d| v^2 = 4n`, `None` when there is no solution.  The Euclid of the
// middle stops at the bound (`dashu_base::PartialEuclid`).
#[doc(inline)]
pub use dashu_quadratic::cornacchia;

/// `n mod p` for a small `p`, one hardware division per word.
///
/// dashu has two library paths for this, the `Rem<u64>` operator on `UBig`
/// and `ConstDivisor::from_word(p)`, and both compute a normalized division
/// inverse per call.  That costs more than the Barrett walk saves when the
/// divisor changes from call to call, as in [`Scan`] where one `n` meets
/// every pool prime: measured against the 9592 primes below 100000, one
/// 4096-bit `n` took 44 ms here, 55 ms through the ring and 61 ms through
/// the operator.
pub(crate) fn mod_small(n: &UBig, p: u64) -> u64 {
    n.as_words().iter().rev().fold(0u128, |acc, &w| ((acc << 64) | w as u128) % p as u128) as u64
}

/// The Jacobi symbol `(a / p)` for small numbers: -1, 0 or 1.
pub(crate) fn jacobi_u64(a: u64, p: u64) -> i8 {
    a.checked_jacobi(&p).unwrap_or(0)
}

/// One size of the pool.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    /// The largest prime of the set.
    pub pmax: u64,
    /// The bound on the discriminants.
    pub dmax: u64,
    /// The bounds on the class numbers and on their odd parts.
    pub hmax: u32,
    pub omax: u32,
    /// The realisation cost, in scalar multiplications, up to which a
    /// discriminant with a large odd part is admitted all the same.
    pub costmax: f64,
}

/// The `attempt`-th size of the pool of a proof of a number of `bits` bits.
/// Size 0 is FLINT's tuning, and every scan sees it to begin with.  Every
/// size after has twice the primes of the one before and admits twice the
/// class numbers and odd parts; from `BIGPOOL_BITS` on,
/// where the pool consists of all the smooth discriminants with a cheap
/// class field tower, dearer towers too.  The larger sizes are for the
/// numbers with few usable discriminants (n = 7 mod 8 rules out every
/// D = -4m, -8m with m = 3 mod 4) and no prime cofactor among them.
/// `None` when the primes would pass `PMAX_MAX`: there is no such size.
pub fn shape(bits: usize, attempt: u32, pmax: Option<u64>) -> Option<Shape> {
    let (tuned, _, _) = cst::tune(bits);
    let pmax = pmax.unwrap_or(tuned).checked_shl(attempt).filter(|&pmax| pmax <= PMAX_MAX)?;
    // Below BIGPOOL_BITS the discriminants are bounded by the square of the largest prime.
    let bigpool = bits >= cst::BIGPOOL_BITS;
    let dmax = if bigpool { 1u64 << cst::dmax_bits(bits) } else { pmax * pmax }.min(1u64 << cst::dmax_bits(bits)).max(40_000);
    let costmax = match (bigpool, attempt) {
        (true, 0) => cst::DISC_COST_MAX,
        (true, _) => cst::DISC_COST_MAX * (3u64 << attempt) as f64,
        (false, _) => 0.0,
    };
    Some(Shape { pmax, dmax, hmax: (cst::POOL_HMAX << attempt).min(4000), omax: (cst::POOL_OMAX << attempt).min(256), costmax })
}

/// The largest size of the pool for a number of `bits` bits with the primes
/// asked for.
pub(crate) fn largest_attempt(bits: usize, pmax: Option<u64>) -> u32 {
    (0..).take_while(|&attempt| shape(bits, attempt, pmax).is_some()).last().expect("the first size is one")
}

/// The odd primes up to `pmax`, increasing.
fn odd_primes(pmax: u64) -> Vec<u64> {
    dashu_ntheory::primes_up_to(pmax).into_iter().skip(1).map(u64::from).collect()
}

/// For each prime of `primes`, the indices in `discs` of the discriminants
/// that have it as a factor.
fn with_prime(primes: &[u64], discs: &[Disc]) -> Vec<Vec<u32>> {
    let mut with_prime = vec![Vec::new(); primes.len()];
    for (i, disc) in discs.iter().enumerate() {
        for &f in &disc.fac {
            with_prime[f as usize].push(i as u32);
        }
    }
    with_prime
}

/// The primes and the discriminants of a pool, as they are once its sizes
/// are made ([`Pool::data`]).
#[derive(Debug)]
pub struct PoolData {
    /// The odd primes up to the largest prime of the largest size made,
    /// increasing.
    pub primes: Vec<u64>,
    /// The discriminants, in cost order within each size: the
    /// ones of the smaller sizes come first, where they were, so that an
    /// index into this list stays right as the pool grows.
    pub discs: Vec<Disc>,
    /// What the pool has at each size: the number of its primes and that of
    /// its discriminants.  A scan sees the size it is at
    /// ([`Scan::size`]): the primes and the discriminants before those
    /// counts.
    pub sizes: Vec<(usize, usize)>,
    /// For each prime, the discriminants that have it as a factor: those
    /// that become available when the prime enters the set.
    with_prime: Vec<Vec<u32>>,
}

/// The prime set and the discriminant pool of one proof.
///
/// The pool has sizes, made from the size of the input ([`shape`]).  A scan
/// ([`Scan`]) sees the first one, FLINT's tuning.  A level of the descent
/// that finds no candidate in it has its scan see the next size
/// ([`Scan::enlarge`]) and goes on where it is, with the primes and the
/// discriminants that were added: the descent does not start over with a
/// larger pool.  What the pool had stays where it is, and a size is made
/// once for all the scans.
pub struct Pool {
    /// The primes and the discriminants, as far as the sizes are made;
    /// replaced as they are made.
    data: RwLock<Arc<PoolData>>,
    /// The class polynomial data computed for the discriminants so far: it
    /// does not depend on n, and the steps of a proof share it.
    class: crate::classpoly::ClassData,
    /// What the sizes of the pool are made from: the size of the input, and
    /// the largest prime asked for (`None` for the tuning's).
    bits: usize,
    pmax: Option<u64>,
    /// The class numbers and the sums of 1/a ([`disc::class_data`]) up to
    /// the largest `dmax` of the sizes made.  The sieve is what making a
    /// table costs, and is not done again for the next size.
    classes: RwLock<(Vec<u16>, Vec<f32>)>,
    /// How long making the first size took: the class numbers, then the table.
    pub(crate) built: (std::time::Duration, std::time::Duration),
}

impl Pool {
    /// The pool for a number of `bits` bits, made up to its `attempt`-th
    /// size: 0 is FLINT's tuning, the first size, and a larger one is one a
    /// proof resumes at.  A size beyond `PMAX_MAX` is the largest one
    /// there is.  The changes of `params` to the tuning are applied.  The
    /// class polynomial data are kept in the directory `cache_dir`, and
    /// taken from there, when it is given.
    pub fn new(bits: usize, attempt: u32, params: &Params, cache_dir: Option<&Path>) -> Self {
        let attempt = attempt.min(largest_attempt(bits, params.pmax));
        let first = shape(bits, 0, params.pmax).expect("a size");
        let start = std::time::Instant::now();
        let classes = disc::class_data(first.dmax);
        let class_numbers = start.elapsed();
        let primes = odd_primes(first.pmax);
        let discs = disc::table_with(&classes, &primes, first.dmax, first.hmax, first.omax, first.costmax);
        let table = start.elapsed() - class_numbers;
        let class = match cache_dir {
            Some(dir) => crate::classpoly::ClassData::with_cache(dir),
            None => crate::classpoly::ClassData::new(),
        };
        let with_prime = with_prime(&primes, &discs);
        let sizes = vec![(primes.len(), discs.len())];
        let pool = Self {
            data: RwLock::new(Arc::new(PoolData { primes, discs, sizes, with_prime })),
            class,
            bits,
            pmax: params.pmax,
            classes: RwLock::new(classes),
            built: (class_numbers, table),
        };
        for _ in 0..attempt {
            pool.enlarge();
        }
        pool
    }

    /// The pool with every size made from the start, for a proof that does
    /// not go back ([`Params::backtracks`] 0): a scan that has nothing left
    /// sees the next size at once, so that no level goes back while a table
    /// would be built.  The sizes are what [`Self::new`] makes them one
    /// after the other, the same primes and the same discriminants in the
    /// same order; but the class numbers are sieved once and the table built
    /// once, the largest size's, and shared out among the sizes.  Every scan
    /// still starts with the first size, FLINT's tuning, and sees the others
    /// as it needs them.
    pub(crate) fn whole(bits: usize, params: &Params, cache_dir: Option<&Path>) -> Self {
        let largest = largest_attempt(bits, params.pmax);
        let shapes: Vec<Shape> = (0..=largest).map(|attempt| shape(bits, attempt, params.pmax).expect("a size")).collect();
        let last = shapes[largest as usize];
        let start = std::time::Instant::now();
        let classes = disc::class_data(last.dmax);
        let class_numbers = start.elapsed();
        let primes = odd_primes(last.pmax);
        let discs = disc::table_with(&classes, &primes, last.dmax, last.hmax, last.omax, last.costmax);
        // the first size that has a discriminant, as `table_with` makes it:
        // in the range, smooth over the primes, and admitted by the bounds;
        // all of which only grow from one size to the next
        let size_of = |disc: &Disc| {
            shapes
                .iter()
                .position(|size| {
                    disc.d.unsigned_abs() <= size.dmax
                        && disc.h <= size.hmax
                        && (disc.o <= size.omax || disc.cost < size.costmax)
                        && disc.fac.iter().all(|&f| primes[f as usize] <= size.pmax)
                })
                .expect("the largest size built the table")
        };
        // the discriminants of the smaller sizes come first, each size in the
        // order of the table: where the sizes made one after the other have them
        let mut count = vec![0usize; shapes.len() + 1];
        for disc in &discs {
            count[size_of(disc) + 1] += 1;
        }
        for k in 1..count.len() {
            count[k] += count[k - 1];
        }
        let mut at = count.clone();
        let mut placed = vec![None; discs.len()];
        for disc in discs {
            let size = size_of(&disc);
            placed[at[size]] = Some(disc);
            at[size] += 1;
        }
        let discs: Vec<Disc> = placed.into_iter().map(|disc| disc.expect("placed once")).collect();
        let sizes = shapes.iter().enumerate().map(|(k, size)| (primes.partition_point(|&p| p <= size.pmax), count[k + 1])).collect();
        let table = start.elapsed() - class_numbers;
        let class = match cache_dir {
            Some(dir) => crate::classpoly::ClassData::with_cache(dir),
            None => crate::classpoly::ClassData::new(),
        };
        let with_prime = with_prime(&primes, &discs);
        Self {
            data: RwLock::new(Arc::new(PoolData { primes, discs, sizes, with_prime })),
            class,
            bits,
            pmax: params.pmax,
            classes: RwLock::new(classes),
            built: (class_numbers, table),
        }
    }

    /// The primes and the discriminants as they are, with what the pool has
    /// at each of its sizes.
    pub fn data(&self) -> Arc<PoolData> {
        self.data.read().expect("not poisoned").clone()
    }

    /// The class polynomial data computed so far.
    pub(crate) fn class(&self) -> &crate::classpoly::ClassData {
        &self.class
    }

    /// The largest size of the pool that is made: 0 is the tuning's.
    pub fn attempt(&self) -> u32 {
        self.data().sizes.len() as u32 - 1
    }

    /// The largest prime asked for (`Params::pmax`): what a journal keeps.
    pub(crate) fn pmax_asked(&self) -> Option<u64> {
        self.pmax
    }

    /// Makes the next size of the pool if this is not the largest one
    /// allowed: twice the primes, and the discriminants of twice the class
    /// numbers and odd parts.  What the pool had stays where it is, and the
    /// new discriminants come after them, so that the scans go on.
    /// Returns whether there was a size to make.
    pub(crate) fn enlarge(&self) -> bool {
        let current = self.data();
        let attempt = current.sizes.len() as u32;
        let Some(shape) = shape(self.bits, attempt, self.pmax) else { return false };
        // below BIGPOOL_BITS the discriminants are bounded by the square of
        // the largest prime: the class numbers of the new range
        if self.classes.read().expect("not poisoned").0.len() <= shape.dmax as usize {
            *self.classes.write().expect("not poisoned") = disc::class_data(shape.dmax);
        }
        let classes = self.classes.read().expect("not poisoned");
        let primes = odd_primes(shape.pmax);
        let mut discs = current.discs.clone();
        let known: HashSet<i64> = discs.iter().map(|disc| disc.d).collect();
        discs.extend(
            disc::table_with(&classes, &primes, shape.dmax, shape.hmax, shape.omax, shape.costmax)
                .into_iter()
                .filter(|disc| !known.contains(&disc.d)),
        );
        let with_prime = with_prime(&primes, &discs);
        let sizes = current.sizes.iter().copied().chain([(primes.len(), discs.len())]).collect();
        *self.data.write().expect("not poisoned") = Arc::new(PoolData { primes, discs, sizes, with_prime });
        true
    }

    /// Makes the sizes of the pool up to `size`, for a scan to see it
    /// ([`Scan::enlarge`]).  `False` when there is no such size: the pool
    /// keeps the sizes it has.
    pub(crate) fn grow_to(&self, size: u32) -> bool {
        if size > largest_attempt(self.bits, self.pmax) {
            return false;
        }
        while self.attempt() < size {
            self.enlarge();
        }
        true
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
            return Self { value: dashu_ntheory::primorial(limit), chunks: Vec::new() };
        }
        let width = limit / chunks as u64;
        if limit < 2 {
            return Self { value: UBig::ONE, chunks: Vec::new() };
        }
        let mut pieces = Vec::with_capacity(chunks);
        let mut current: Vec<UBig> = Vec::new();
        for p in dashu_ntheory::prime_segments(limit).flatten() {
            let p = p as u64;
            if p >= width * pieces.len() as u64 + width && pieces.len() + 1 < chunks {
                pieces.push(dashu_ntheory::product(current.drain(..)));
            }
            current.push(UBig::from(p));
        }
        pieces.push(dashu_ntheory::product(current));
        let value = dashu_ntheory::product(pieces.iter().cloned());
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

/// What the root number `w` of a scan is the root of: for `w >= 0` the
/// prime `w` of the set, as the genus character p^* (p or −p, the one that
/// is 1 modulo 4); for −1, −2, −3 the number −1, 2, −2 (the roots of −4, 8
/// and −8, doubled, are what a discriminant with that q0 needs).
fn rooted_value(w: i64, primes: &[u64]) -> IBig {
    if w >= 0 {
        let p = primes[w as usize];
        if p % 4 == 1 { p.into() } else { -IBig::from(p) }
    } else {
        match -w {
            1 => -IBig::ONE,
            2 => IBig::from(2u8),
            _ => -IBig::from(2u8),
        }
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
    /// 0: untested; 1: passed the Miller–Rabin round, not yet used; 2:
    /// failed it, used, or without a way to a curve.
    status: u8,
    /// The estimated realisation cost for this n.
    cost: f64,
    /// Whether only a larger size of the pool admits the discriminant
    /// ([`beyond`]): the larger sizes are for the levels that have nothing
    /// else, and what a scan takes as it comes is what the first size
    /// admits, whatever size the scan sees.
    beyond: bool,
}

/// Whether only a larger size of the pool admits the discriminant `d`, of
/// realisation cost `cost` for this n: the bounds of the first size are the
/// class number and the odd part ([`cst::POOL_HMAX`], [`cst::POOL_OMAX`]),
/// and from [`cst::BIGPOOL_BITS`] on a class field tower cheaper than
/// [`cst::DISC_COST_MAX`] whatever the odd part; and a step dearer than
/// [`PATIENCE`] is never taken as it comes.  The larger sizes admit class
/// numbers up to four times [`cst::POOL_HMAX`], for which the model of the
/// cost fails: measured at 4096 bits, steps the model gives 40 scalar
/// multiplications took 135 and 310 seconds.
fn beyond(bits: usize, d: &Disc, cost: f64) -> bool {
    cost > PATIENCE || d.h > cst::POOL_HMAX || (d.o > cst::POOL_OMAX && !(bits >= cst::BIGPOOL_BITS && cost < cst::DISC_COST_MAX))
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
    let data = pool.data();
    let disc = data.discs.iter().position(|disc| disc.d == choice.d)?;
    let d = &data.discs[disc];
    let ring = MontgomeryRepr::new(n.clone());
    let mut pstar = Vec::with_capacity(d.fac.len() + 1);
    let mut sqrts = Vec::with_capacity(d.fac.len() + 1);
    for &f in &d.fac {
        let p = data.primes[f as usize];
        let p = if p % 4 == 1 { p as i64 } else { -(p as i64) };
        pstar.push(p);
        sqrts.push(ring.reduce(IBig::from(p)).sqrt()?.residue());
    }
    if d.q0 != 1 {
        pstar.push(d.q0);
        // 2 sqrt(q0) for q0 = -4, 8, -8
        sqrts.push((ring.reduce(IBig::from(d.q0)).sqrt()?.residue() << 1usize) % n);
    }
    let nmodp = crate::classpoly::kummer::DEGREES.map(|p| mod_small(n, p as u64));
    Some(Candidate {
        disc,
        m: choice.m.clone(),
        q: choice.q.clone(),
        veven: choice.veven,
        cost: disc::cost(d, choice.veven, n.bit_len(), None, Some(&nmodp)),
        tower: disc::step_tower(d, choice.veven, n.bit_len(), Some(&nmodp)),
        pstar,
        sqrts,
    })
}

/// What the scan of a level did, timed ([`crate::report`]): the phases of its
/// batches and its Miller–Rabin rounds, summed since it was last taken
/// ([`Scan::timing`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct ScanTiming {
    /// The batches.
    pub batches: usize,
    /// The square roots the batches needed, and the calls to the engine that made them.
    pub roots: usize,
    pub roots_ms: f64,
    /// The discriminants Cornacchia was run on, and the time of its bursts.
    pub cornacchia: usize,
    pub cornacchia_ms: f64,
    /// The orders whose cofactors were sifted, and the cofactors that came of it.
    pub orders: usize,
    pub cofactors: usize,
    /// The primorial and the remainder trees.
    pub trees_ms: f64,
    /// The rest of the batches: extending the prime set, sifting, sorting.
    pub rest_ms: f64,
    /// The Miller–Rabin rounds: their number, the cofactors they tested, and the calls to the engine.
    pub rounds: usize,
    pub tests: usize,
    pub rounds_ms: f64,
    /// The probable primes that were parked ([`Scan::unpark`]): beyond the
    /// first size of the pool, or dearer than the scan's patience; with the
    /// realisation cost of the cheapest of them and its gain in bits.
    pub parked: usize,
    pub parked_cost: f64,
    pub parked_gain: usize,
    /// The passes made with every gain accepted, after one found nothing
    /// ([`Scan::next_candidate`]).
    pub any_gain: usize,
}

impl ScanTiming {
    /// Adds what another scan did.
    pub(crate) fn add(&mut self, other: &Self) {
        let Self { batches, roots, roots_ms, cornacchia, cornacchia_ms, orders, cofactors, trees_ms, rest_ms, rounds, tests, rounds_ms, parked, parked_cost, parked_gain, any_gain } = other;
        self.batches += batches;
        self.roots += roots;
        self.roots_ms += roots_ms;
        self.cornacchia += cornacchia;
        self.cornacchia_ms += cornacchia_ms;
        self.orders += orders;
        self.cofactors += cofactors;
        self.trees_ms += trees_ms;
        self.rest_ms += rest_ms;
        self.rounds += rounds;
        self.tests += tests;
        self.rounds_ms += rounds_ms;
        self.parked += parked;
        if *parked_cost > 0.0 && (self.parked_cost == 0.0 || *parked_cost < self.parked_cost) {
            self.parked_cost = *parked_cost;
            self.parked_gain = *parked_gain;
        }
        self.any_gain += any_gain;
    }
}

/// The state of the search for the candidates of one number.
pub struct Scan<'a> {
    n: UBig,
    bits: usize,
    pool: &'a Pool,
    threads: usize,
    /// Where the powers go (the square roots, the Miller–Rabin rounds).
    engine: &'a dyn Engine,
    /// The trial division exponent, fixed for the whole chain.
    chain_tdivexp: u32,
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
    /// The primes that are in the set.
    active: Vec<bool>,
    /// The size of the pool the scan sees: the first one to begin with, the
    /// next one when the scan has nothing left ([`Scan::enlarge`]).
    size: u32,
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
    /// Raised to [`PATIENCE`] (or infinite at the largest size of the pool)
    /// once the parked ones are released ([`Scan::unpark`]).
    patience: f64,
    /// Probable primes beyond the first size of the pool or dearer than
    /// `patience`: they wait.  From the third size of the pool on, a scan with
    /// nothing left takes those up to [`PATIENCE`] ([`Scan::unpark`]), while
    /// dearer ones still wait until the largest size of the pool is reached;
    /// before the third size, the scan keeps them all parked and returns `None`
    /// so the descent can backtrack or enlarge it.
    parked: Vec<Entry>,
    /// The cofactors below the minimum gain ([`Self::delta`]), untested:
    /// what the pass with every gain accepted goes through when the scan has
    /// nothing else, instead of running the pool again ([`Self::next_candidate`]).
    reserve: Vec<Entry>,
    /// The q's already tried for this n.
    tried: Vec<UBig>,
    /// What the scan did, timed; taken by whoever follows the descent when a
    /// candidate is found, and then empty again.
    pub(crate) timing: ScanTiming,
    /// Whether the candidates are costed as if no class data had been
    /// computed yet ([`Self::freeze_costs`]).
    frozen: bool,
}

impl<'a> Scan<'a> {
    /// The search for the candidates for `n`, an odd probable prime.
    ///
    /// `chain_tdivexp` is the trial division exponent of the whole chain
    /// ([`crate::params::tune`] gives it for the size of the input).  The
    /// powers are `engine`'s; the rest of the work is cut up over `threads`
    /// threads.
    pub fn new(n: &UBig, pool: &'a Pool, chain_tdivexp: u32, threads: usize, engine: &'a dyn Engine) -> Self {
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
        let count = pool.data().sizes[0].0;
        Self {
            n: n.clone(),
            bits,
            pool,
            threads,
            engine,
            chain_tdivexp,
            sym: vec![0; count],
            sym2,
            nmodp: crate::classpoly::kummer::DEGREES.map(|p| mod_small(n, p as u64)),
            sqrt: vec![Root::Unknown; count],
            sqrt2: std::array::from_fn(|_| Root::Unknown),
            active: vec![false; count],
            size: 0,
            used: vec![false; pool.data().sizes[0].1],
            pprime: 0,
            delta,
            qmin,
            qmax,
            batch: Vec::new(),
            bpos: 0,
            patience: PATIENCE,
            parked: Vec::new(),
            reserve: Vec::new(),
            tried: Vec::new(),
            timing: ScanTiming::default(),
            frozen: false,
        }
    }

    /// Costs the candidates as if no class data had been computed yet, from
    /// now on.  What the proof computed is otherwise cheaper to realise, so
    /// the scan prefers it; with the realisation of the levels running while
    /// the descent goes on ([`crate::Schedule::Alternating`]), that depends
    /// on when a job ends, and the candidates would be taken in an order
    /// that changes from run to run.  Frozen, the scan costs as the descent
    /// does when nothing runs beside it.
    pub fn freeze_costs(&mut self, frozen: bool) {
        self.frozen = frozen;
    }

    /// Whether the scan already sees the largest size of the pool.
    fn at_largest(&self) -> bool {
        self.size >= largest_attempt(self.pool.bits, self.pool.pmax)
    }

    /// Takes the probable primes that were parked as beyond the first size or
    /// dearer than `patience`: called by a scan that has nothing left, once it
    /// sees the third size of the pool at least.  While a larger size still
    /// exists, only candidates up to [`PATIENCE`] are released — a step of
    /// huge cost (such as a large prime factor of the class number) takes
    /// minutes to realise, whereas backtracking or the next size takes a
    /// fraction of a second.  At the largest size everything parked is
    /// released so the scan does not give up while a curve exists.  Returns
    /// whether any was released.
    fn unpark(&mut self) -> bool {
        let cap = if self.at_largest() { f64::INFINITY } else { PATIENCE };
        self.batch.clear();
        let mut kept = Vec::new();
        for entry in self.parked.drain(..) {
            if entry.cost <= cap {
                self.batch.push(Entry { status: 1, beyond: false, ..entry });
            } else {
                kept.push(entry);
            }
        }
        self.parked = kept;
        self.bpos = self.batch.len();
        if !self.batch.is_empty() {
            self.patience = self.patience.max(cap);
            true
        } else {
            false
        }
    }

    /// Takes in what the size of the pool the scan sees now has more than
    /// the one before ([`Scan::enlarge`]): a row for every prime and for
    /// every discriminant.  Returns the discriminants that were added and
    /// are available right away, all their primes being in the set already;
    /// those with a prime that is not are had when the scan reaches that
    /// prime.
    fn catch_up(&mut self, data: &PoolData) -> Vec<usize> {
        let (primes, discs) = self.seen(data);
        self.sym.resize(primes, 0);
        self.sqrt.resize(primes, Root::Unknown);
        self.active.resize(primes, false);
        let first = self.used.len();
        self.used.resize(discs, false);
        let mut fresh = Vec::new();
        for (i, d) in data.discs.iter().enumerate().take(discs).skip(first) {
            let ready = match d.q0 {
                -4 => self.sym2[0] == 1,
                8 => self.sym2[1] == 1,
                -8 => self.sym2[2] == 1,
                _ => true,
            };
            if ready && d.fac.iter().all(|&f| self.active[f as usize]) {
                self.used[i] = true;
                fresh.push(i);
            }
        }
        fresh
    }

    /// The number this scan works on.
    pub fn n(&self) -> &UBig {
        &self.n
    }

    /// The primes of the set that are squares modulo n: those whose
    /// discriminants can be available ([`Scan::fill_batch`]).
    pub(crate) fn active_primes(&self) -> usize {
        self.active.iter().filter(|&&active| active).count()
    }

    /// The cofactor q of a candidate that did not work out: it is not
    /// returned again.
    pub fn exclude(&mut self, q: &UBig) {
        self.tried.push(q.clone());
    }

    /// The size of the pool the scan sees: 0 is FLINT's tuning, the first
    /// one.
    pub fn size(&self) -> u32 {
        self.size
    }

    /// Has the scan see the next size of the pool, and go on with it when
    /// asked for a candidate again: it keeps its square roots and the
    /// cofactors it tested, and takes in the primes and the discriminants
    /// that the size adds.  The descent does this where a level has nothing
    /// left, instead of starting over with a larger pool.  `False` when
    /// there is no next size: the scan has nothing left for good.
    pub fn enlarge(&mut self) -> bool {
        if !self.pool.grow_to(self.size + 1) {
            return false;
        }
        self.size += 1;
        true
    }

    /// What the scan sees of the pool: the number of its primes and that of
    /// its discriminants.
    fn seen(&self, data: &PoolData) -> (usize, usize) {
        data.sizes[self.size as usize]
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
    fn prefetch(&mut self, idx: &[usize]) -> usize {
        let data = self.pool.data();
        let count = data.primes.len();
        let mut need2 = [false; 3];
        let mut need = vec![false; count];
        for &i in idx {
            let d = &data.discs[i];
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

        let primes = &data.primes;
        let values: Vec<IBig> = which.iter().map(|&w| rooted_value(w, primes)).collect();
        // None: the Jacobi symbol is 1 but there is no root, so n is composite
        let asked = values.len();
        let roots = self.engine.square_roots(&self.n, &values, self.threads);
        for (w, root) in which.into_iter().zip(roots) {
            let state = root.map_or(Root::Failed, Root::Ok);
            if w >= 0 {
                self.sqrt[w as usize] = state;
            } else {
                self.sqrt2[(-w - 1) as usize] = state;
            }
        }
        asked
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

    /// Collects the next batch of orders.  First what the last enlarging of
    /// the pool the scan sees made available ([`Scan::catch_up`]), then the
    /// prime set is extended, in increasing order and skipping the non-residues, until the
    /// discriminants that become available are expected to yield about
    /// [`MIN_PRIME`] prime cofactors; then square roots, Cornacchia, removal
    /// of the small prime factors with one remainder tree, and the admissible
    /// cofactors sorted by score.  A cofactor of a gain below the minimum
    /// waits in the reserve, for the pass with every gain accepted
    /// ([`Scan::next_candidate`]).  Returns the number of cofactors, 0 when
    /// the primes are exhausted.
    fn fill_batch(&mut self, primorial: &mut dyn FnMut(u32) -> Arc<Primorial>) -> usize {
        let from = Instant::now();
        let data = self.pool.data();
        let mut fresh = self.catch_up(&data);
        let (nprimes, ndiscs) = self.seen(&data);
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
        let mut rest_ms = 0.0;
        let mut roots = 0;
        let mut roots_ms = 0.0;
        let mut cornacchias = 0;
        let mut cornacchia_ms = 0.0;
        self.batch.clear();
        self.bpos = 0;

        while orders.is_empty() && (self.pprime < nprimes || !fresh.is_empty()) {
            let mut idx: Vec<usize> = std::mem::take(&mut fresh);
            // orders per success times the probability of a success, 2^(g-1) / h
            let twists = |d: &Disc| match d.d {
                -3 => 6.0,
                -4 => 4.0,
                _ => 2.0,
            };
            let mut expected: f64 = idx.iter().map(|&i| prob_prime * twists(&data.discs[i]) / data.discs[i].o as f64).sum();

            // extend the prime set until enough is expected
            let mut new_primes = 0usize;
            while expected < MIN_PRIME && self.pprime < nprimes {
                let k = self.pprime;
                self.pprime += 1;
                let p = data.primes[k];
                if self.sym[k] == 0 {
                    self.sym[k] = if jacobi_u64(mod_small(&self.n, p), p) == 1 { 1 } else { -1 };
                }
                if self.sym[k] != 1 {
                    continue;
                }
                self.active[k] = true;
                new_primes += 1;

                // the discriminants that become available with p; those of the
                // sizes the scan does not see are left alone
                for &i in &data.with_prime[k] {
                    let i = i as usize;
                    if i >= ndiscs {
                        continue;
                    }
                    let d = &data.discs[i];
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
                    expected += prob_prime * twists(d) / d.o as f64;
                }
            }
            // the discriminants without odd prime factor (-4, -8) on the first round
            if self.pprime <= new_primes + 1 {
                for (i, d) in data.discs.iter().enumerate().take(ndiscs) {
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

            rest_ms += from.elapsed().as_secs_f64() * 1e3;
            let call = Instant::now();
            roots += self.prefetch(&idx);
            roots_ms += call.elapsed().as_secs_f64() * 1e3;
            cornacchias += idx.len();
            let call = Instant::now();
            // Cornacchia for all of them
            let found: Vec<Option<(Vec<UBig>, bool)>> = par::map(idx.len(), self.threads, |w| {
                let d = &data.discs[idx[w]];
                let sqrt_d = self.sqrt_disc(d)?;
                let (t, v) = cornacchia(&self.n, d.d, &sqrt_d)?;
                Some((self.orders(d, &t, &v), !v.bit(0)))
            });
            cornacchia_ms += call.elapsed().as_secs_f64() * 1e3;
            for (w, result) in found.into_iter().enumerate() {
                if let Some((ms, veven)) = result {
                    for m in ms {
                        orders.push((m, idx[w], veven));
                    }
                }
            }
        }
        if orders.is_empty() {
            return 0;
        }
        let cofactors = orders.len();

        // batch removal of the primes below 2^tdivexp: r_i = primorial mod m_i
        let call = Instant::now();
        let primorial = primorial(tdivexp);
        let mlist: Vec<UBig> = orders.iter().map(|order| order.0.clone()).collect();
        let remainders = if primorial.chunks.is_empty() || self.threads <= 1 {
            dashu_ntheory::batch_remainders(&primorial.value, &mlist)
        } else {
            // the primorial is huge: its pieces are reduced modulo the product of the
            // orders separately, then the remainder tree
            let tree = trees::product_tree_with(mlist.clone(), self.threads);
            trees::remainder_tree_of_pieces(&primorial.chunks, &tree, self.threads)
        };
        let trees_ms = call.elapsed().as_secs_f64() * 1e3;
        let call = Instant::now();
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
            if q < self.qmin || self.tried.contains(&q) {
                continue;
            }
            let (cost, beyond) = self.cost_of(disc_index, veven);
            let entry = Entry { m, q, disc: disc_index, veven, status: 0, cost, beyond };
            if entry.q > self.qmax {
                // a gain below the minimum: for the pass with every gain accepted, should it come to that
                self.reserve.push(entry);
            } else {
                entries.push(entry);
            }
        }
        // the best candidate first: the first probable prime of the batch is then the
        // best of it, and no cofactor is tested beyond the round that finds it
        let score = |entry: &Entry| entry.score(self.bits, self.threads);
        entries.sort_unstable_by(|a, b| score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.q.cmp(&b.q)));
        self.batch = entries;
        self.bpos = 0;
        let timing = &mut self.timing;
        timing.batches += 1;
        timing.orders += cofactors;
        timing.cofactors += self.batch.len();
        timing.rest_ms += rest_ms + call.elapsed().as_secs_f64() * 1e3;
        timing.roots += roots;
        timing.roots_ms += roots_ms;
        timing.cornacchia += cornacchias;
        timing.cornacchia_ms += cornacchia_ms;
        timing.trees_ms += trees_ms;
        self.batch.len()
    }

    /// The estimated realisation cost of a candidate for this n, of the
    /// discriminant `disc` with this `veven`, in scalar multiplications; and
    /// whether only a larger size of the pool admits the discriminant
    /// ([`beyond`]).
    fn cost_of(&self, disc: usize, veven: bool) -> (f64, bool) {
        let disc = &self.pool.data().discs[disc];
        // what the proof computed of the numerics already, for a discriminant
        // used at another level or in an earlier try: the tower of this v, or
        // H_D and its genus factor where there is no tower.  The cache
        // directory is not asked: the candidates of a proof do not depend on
        // what it happens to hold.
        let class = &self.pool.class;
        let cached = match disc::step_tower(disc, veven, self.bits, Some(&self.nmodp)) {
            _ if self.frozen => None,
            Some(tower) => class.tower_in_memory(tower),
            None => class.hilbert_in_memory(disc.d).then_some(false),
        };
        let cost = disc::cost(disc, veven, self.bits, cached, Some(&self.nmodp));
        (cost, beyond(self.bits, disc, cost))
    }

    /// The next candidate for n: among the probable prime cofactors of the
    /// current batch, the one with the best estimated cost per bit gained
    /// that has not been returned yet; when the batch is used up, the next
    /// batch.  A probable prime beyond the first size of the pool or dearer
    /// than `PATIENCE` scalar multiplications waits until the scan has
    /// nothing else: from the third size of the pool on those up to
    /// `PATIENCE` are taken then, and dearer ones only at the largest size
    /// of the pool; before that, the scan keeps them parked and returns
    /// `None`, so the descent can backtrack or have the scan see a larger pool
    /// ([`Scan::enlarge`]) and ask again.  `None` for good when the scan sees
    /// the largest size there is and nothing is left.
    pub fn next_candidate(&mut self, primorial: &mut dyn FnMut(u32) -> Arc<Primorial>) -> Option<Candidate> {
        loop {
            // no probable prime left to take: the next batch, or, when the pool is
            // exhausted, the dear ones that were parked
            if self.bpos >= self.batch.len() && !self.batch.iter().any(|e| e.status == 1) {
                let data = self.pool.data();
                if self.pprime >= self.seen(&data).0 {
                    // The prime set is exhausted without a candidate: an n for which few
                    // discriminants are usable (n = 7 mod 8 excludes every D = -4m, -8m with
                    // m = 3 mod 4) and no cofactor happened to be prime.  Before giving up,
                    // take every gain: the minimum gain is only a speed heuristic.  What the
                    // batches left out for that is tested now, in the order of its score; the
                    // square roots, the orders and what was tested stay as they are.
                    if self.delta > 1 {
                        self.delta = 1;
                        self.qmax = &self.n >> 1usize;
                        self.timing.any_gain += 1;
                        let score = |entry: &Entry| entry.score(self.bits, self.threads);
                        self.batch = std::mem::take(&mut self.reserve);
                        self.batch.sort_unstable_by(|a, b| score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal).then_with(|| a.q.cmp(&b.q)));
                        self.bpos = 0;
                        self.timing.cofactors += self.batch.len();
                        continue;
                    }
                    // nothing of the first size with any gain: from the third
                    // size of the pool on, the parked ones up to PATIENCE will
                    // do (and dearer ones only at the largest size); before,
                    // the scan says it has nothing and keeps them, so the
                    // descent can backtrack or have it see a larger pool
                    if self.size < 2 || !self.unpark() {
                        return None;
                    }
                } else if self.fill_batch(primorial) == 0 {
                    continue;
                }
            }

            // Test the untested cofactors in the order of the batch, best score first: the
            // cofactors after the first probable prime all score worse, so the round that
            // finds it is the last one.  A dear one is parked, and the tests go on.
            // A round is a thread's worth on the CPU, and as many as run in one batch
            // for the GPU: the answers are the same.
            let mut found = false;
            while self.bpos < self.batch.len() && !found {
                let left = self.batch.len() - self.bpos;
                let bits = self.batch[self.bpos].q.bit_len();
                let chunk = self.engine.power_batch(left, bits, self.threads).min(left);
                let qs: Vec<&UBig> = self.batch[self.bpos..self.bpos + chunk].iter().map(|e| &e.q).collect();
                // the cofactors have no small prime factors: straight to the
                // Miller–Rabin round, the cheaper half of BPSW (the strong
                // Lucas test waits for the realisation of the chain)
                let call = Instant::now();
                let probable = self.engine.probable_to_base_2(&qs, self.threads);
                let timing = &mut self.timing;
                timing.rounds += 1;
                timing.tests += chunk;
                timing.rounds_ms += call.elapsed().as_secs_f64() * 1e3;
                for (b, is_probable) in probable.into_iter().enumerate() {
                    let entry = &mut self.batch[self.bpos + b];
                    entry.status = 2;
                    if is_probable {
                        // (after [`Self::unpark`] nothing is parked any more)
                        if entry.cost > self.patience || entry.beyond {
                            let (cost, gain) = (entry.cost, self.bits.saturating_sub(entry.q.bit_len()).max(1));
                            self.parked.push(entry.clone());
                            let timing = &mut self.timing;
                            timing.parked += 1;
                            if timing.parked_cost == 0.0 || cost < timing.parked_cost {
                                timing.parked_cost = cost;
                                timing.parked_gain = gain;
                            }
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
            let data = self.pool.data();
            let d = &data.discs[disc_index];
            let mut pstar = Vec::with_capacity(d.fac.len() + 1);
            let mut sqrts = Vec::with_capacity(d.fac.len() + 1);
            let mut complete = true;
            for &f in &d.fac {
                let p = data.primes[f as usize];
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
                tower: disc::step_tower(d, veven, self.bits, Some(&self.nmodp)),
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
    use dashu_base::{DivRem as _, SquareRootRem as _};
    use crate::engine::CpuEngine;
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
                if IBig::from(d).kronecker(&n) == 1 {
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
                assert_eq!(IBig::from(d).kronecker(&n), -1, "d = {d}");
                continue;
            };
            assert_eq!(IBig::from(d).kronecker(&n), 1, "d = {d}");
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
        let primes = dashu_ntheory::primes_up_to(1 << 20);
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
            if !dashu_ntheory::is_probable_prime(&UBig::from(p)) {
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
        assert_eq!(dashu_ntheory::product(pieces.chunks.iter().cloned()), whole.value);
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
    /// (For the other orders of D = -3 and -4 the v found here is not the one
    /// of the solution, so its parity is not compared.)
    pub(crate) fn check_candidate(n: &UBig, pool: &Pool, cand: &Candidate, tdivexp: u32) {
        let d = &pool.data().discs[cand.disc];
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
        // the other orders of D = -3 and -4 (three and two twists) belong to
        // the same solution (t, v) of Cornacchia, not to this v
        if d.d != -3 && d.d != -4 {
            assert_eq!(cand.veven, !v.bit(0));
        }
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
        let nmodp = crate::classpoly::kummer::DEGREES.map(|p| mod_small(n, p as u64));
        assert_eq!(cand.tower, disc::step_tower(d, cand.veven, n.bit_len(), Some(&nmodp)));
    }

    #[test]
    fn scan_candidates() {
        let mut rng = Rng::from_seed(11);
        let mersenne = UBig::from(2u8).pow(521) - UBig::ONE;
        let centennial = UBig::from(10u8).pow(100) + UBig::from(267u32);
        assert!(dashu_ntheory::is_probable_prime(&mersenne) && dashu_ntheory::is_probable_prime(&centennial));
        for n in [mersenne, centennial, random_prime(&mut rng, 1024), random_prime(&mut rng, 2048)] {
            let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &crate::prove::Params::default(), None);
            assert!(!pool.data().discs.is_empty());
            for &threads in &[1usize, 3] {
                let mut scan = Scan::new(&n, &pool, tdivexp, threads, &CpuEngine);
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
    fn a_frozen_scan_costs_its_candidates_as_nothing_were_computed() {
        // What the proof computed of the class data makes the candidates of
        // a discriminant cheaper to realise.  A frozen scan costs as if
        // nothing were: the same before and after, where another scan sees
        // the data ([`Descent::freeze_costs`]).
        let mut rng = Rng::from_seed(63);
        let n = random_prime(&mut rng, 1024);
        let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &crate::prove::Params::default(), None);
        let costs = |frozen: bool| -> Vec<f64> {
            let mut scan = Scan::new(&n, &pool, tdivexp, 1, &CpuEngine);
            scan.freeze_costs(frozen);
            let mut primorial = primorial_on_demand();
            (0..16).filter_map(|_| scan.next_candidate(&mut primorial)).map(|candidate| candidate.cost).collect()
        };
        let before = costs(false);
        assert!(before.len() >= 4, "candidates: {}", before.len());
        assert_eq!(costs(true), before);
        // the class data of the first candidate's discriminant, as the
        // realisation of its level computes them
        let mut scan = Scan::new(&n, &pool, tdivexp, 1, &CpuEngine);
        let mut primorial = primorial_on_demand();
        let candidate = scan.next_candidate(&mut primorial).unwrap();
        let disc = &pool.data().discs[candidate.disc];
        let nmodp = crate::classpoly::kummer::DEGREES.map(|p| mod_small(&n, p as u64));
        let in_memory = match disc::step_tower(disc, candidate.veven, n.bit_len(), Some(&nmodp)) {
            Some(tower) => {
                assert!(pool.class().tower(tower, false).is_some());
                pool.class().tower_in_memory(tower).is_some()
            }
            None => {
                pool.class().hilbert(disc.d);
                pool.class().hilbert_in_memory(disc.d)
            }
        };
        assert!(in_memory);
        assert_ne!(costs(false), before);
        assert_eq!(costs(true), before);
    }

    #[test]
    fn dear_candidates_wait() {
        // With no patience at all every probable prime is parked, and the scan
        // still finds candidates: it runs the whole pool, lowers the gain and
        // runs it again, and only then takes a dear one, as the pool is at
        // its third size.
        let mut rng = Rng::from_seed(11);
        let n = random_prime(&mut rng, 1024);
        let params = crate::prove::Params::default();
        let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 2, &params, None);
        // the pool is made up to its third size: a scan that sees it
        let mut scan = Scan::new(&n, &pool, tdivexp, 1, &CpuEngine);
        assert!(scan.enlarge() && scan.enlarge() && scan.size() == 2);
        assert_eq!(pool.attempt(), 2);
        scan.patience = 0.0;
        let cand = scan.next_candidate(&mut primorial_on_demand()).expect("a candidate");
        check_candidate(&n, &pool, &cand, tdivexp);
        assert_eq!((scan.pprime, scan.delta), (pool.data().primes.len(), 1));
        assert_eq!(scan.patience, PATIENCE);
        assert!(scan.parked.iter().all(|e| e.cost > PATIENCE));
        assert!(scan.batch.iter().filter(|e| e.status == 1).all(|e| e.cost > 0.0 && e.cost <= PATIENCE));
        // the next ones come without parking any more
        scan.exclude(&cand.q);
        let mut found = 1;
        while let Some(cand) = scan.next_candidate(&mut primorial_on_demand()) {
            check_candidate(&n, &pool, &cand, tdivexp);
            scan.exclude(&cand.q);
            found += 1;
        }
        assert!(found >= 2, "{found}");
    }

    /// The number of primes the scan sees.
    fn primes_seen(scan: &Scan<'_>, pool: &Pool) -> usize {
        pool.data().sizes[scan.size() as usize].0
    }

    #[test]
    fn dear_candidates_wait_for_the_pool() {
        // Before the third size of the pool, a scan with nothing cheap left
        // keeps its dear ones parked and says that it has nothing: the
        // descent then has it see the next size and asks again.  What the
        // scan computed stays: the parked ones, the symbols, the square
        // roots.
        let mut rng = Rng::from_seed(11);
        let n = random_prime(&mut rng, 1024);
        let params = crate::prove::Params::default();
        let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &params, None);
        assert_eq!(pool.attempt(), 0);
        let mut scan = Scan::new(&n, &pool, tdivexp, 1, &CpuEngine);
        scan.patience = 0.0;
        assert!(scan.next_candidate(&mut primorial_on_demand()).is_none());
        let parked = scan.parked.len();
        let (symbols, roots) = (scan.sym.clone(), scan.sqrt.clone());
        assert!(parked >= 2, "{parked} parked");
        assert!(roots.iter().any(|root| matches!(root, Root::Ok(_))) && !roots.iter().any(|root| matches!(root, Root::Failed)));
        assert_eq!((scan.pprime, scan.delta, scan.patience), (primes_seen(&scan, &pool), 1, 0.0));
        // the second size, made now: the dear ones still wait, the new
        // material does not make the scan take the old ones again
        assert!(scan.enlarge());
        assert_eq!((scan.size(), pool.attempt()), (1, 1));
        assert!(scan.next_candidate(&mut primorial_on_demand()).is_none());
        assert_eq!(scan.patience, 0.0);
        assert!(scan.parked.len() >= parked);
        assert_eq!(&scan.sym[..symbols.len()], &symbols[..]);
        assert_eq!(&scan.sqrt[..roots.len()], &roots[..]);
        assert_eq!(scan.pprime, primes_seen(&scan, &pool));
        // the third size: those up to PATIENCE are taken, dearer ones stay parked
        assert!(scan.enlarge());
        let cand = scan.next_candidate(&mut primorial_on_demand()).expect("the parked ones up to PATIENCE are taken from the third size on");
        check_candidate(&n, &pool, &cand, tdivexp);
        assert!(cand.cost <= PATIENCE, "cost {}", cand.cost);
        assert_eq!(scan.patience, PATIENCE);
        assert!(scan.parked.iter().all(|e| e.cost > PATIENCE));
    }

    #[test]
    fn very_dear_candidates_wait_for_the_largest_size() {
        // A parked candidate dearer than PATIENCE is not released at size 2
        // while a larger size of the pool still exists, so the descent can
        // backtrack or enlarge instead of spending minutes on one step; it is
        // only released once the scan is at the largest size.
        let mut rng = Rng::from_seed(11);
        let n = random_prime(&mut rng, 256);
        // pmax = 10_000 -> sizes 0 (10k), 1 (20k), 2 (40k), 3 (80k); largest_attempt = 3
        let params = crate::prove::Params { pmax: Some(10_000), ..Default::default() };
        assert_eq!(largest_attempt(n.bit_len(), params.pmax), 3);
        let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &params, None);
        let mut scan = Scan::new(&n, &pool, tdivexp, 1, &CpuEngine);
        // advance to size 2 (not the largest), pretend exhausted, with only a
        // candidate way above PATIENCE parked
        assert!(scan.enlarge() && scan.enlarge() && scan.size() == 2);
        let data = pool.data();
        scan.pprime = scan.seen(&data).0;
        scan.delta = 1;
        let entry = Entry {
            m: UBig::from(2u8),
            q: UBig::from(3u8),
            disc: 0,
            veven: true,
            status: 2,
            cost: PATIENCE * 20.0,
            beyond: true,
        };
        scan.parked.push(entry);
        assert!(!scan.unpark(), "must not release cost > PATIENCE while a larger size exists");
        assert_eq!(scan.parked.len(), 1);
        // at the largest size (3), it is released so the scan does not give up spuriously
        assert!(scan.enlarge() && scan.at_largest());
        assert!(scan.unpark(), "must release at the largest size");
        assert!(scan.parked.is_empty());
        assert_eq!(scan.patience, f64::INFINITY);
        assert_eq!(scan.batch.len(), 1);
        assert_eq!(scan.bpos, 1);
    }

    /// Every candidate the scan for `n` finds through `pool`, the scan being
    /// given the next size of the pool wherever it has nothing left, up to
    /// the size `sizes` (which it does not see); each candidate is checked,
    /// and excluded once returned.
    fn candidates_through(n: &UBig, pool: &Pool, tdivexp: u32, sizes: u32) -> Vec<(i64, UBig, UBig, bool)> {
        let mut scan = Scan::new(n, pool, tdivexp, 1, &CpuEngine);
        let mut found = Vec::new();
        loop {
            match scan.next_candidate(&mut primorial_on_demand()) {
                Some(cand) => {
                    check_candidate(n, pool, &cand, tdivexp);
                    let d = pool.data().discs[cand.disc].d;
                    found.push((d, cand.m, cand.q, cand.veven));
                    scan.exclude(&found.last().expect("pushed").2);
                }
                // as the descent does: the scan sees the next size, and goes on
                None if scan.size() < sizes && scan.enlarge() => (),
                None => break,
            }
        }
        assert_eq!(scan.size(), sizes);
        found.sort();
        found
    }

    #[test]
    fn a_scan_goes_on_where_the_pool_grows() {
        // A pool far too small for the number, with nine primes.  The scan
        // runs through it, is given the next sizes and goes on with what
        // they add, three times, the sizes being made as they are needed.
        // What it found by then is what a scan through a pool whose sizes
        // are made from the start finds: nothing is lost and nothing is had
        // twice.  And what the pool had is where it was.
        let mut rng = Rng::from_seed(13);
        let n = random_prime(&mut rng, 256);
        let params = crate::prove::Params { pmax: Some(30), ..Default::default() };
        let (grown, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &params, None);
        assert_eq!((grown.data().primes.len(), grown.attempt()), (9, 0));
        let found = candidates_through(&n, &grown, tdivexp, 3);
        assert_eq!(grown.attempt(), 3);
        assert_eq!(grown.data().primes.len(), 51, "the odd primes up to 240");
        assert!(found.len() >= 4, "{} candidates", found.len());
        // among them a discriminant the first size does not have
        let (first, _) = crate::prove::pool_for(n.bit_len(), 0, &params, None);
        assert!(found.iter().any(|(d, ..)| !first.data().discs.iter().any(|disc| disc.d == *d)), "no discriminant of the larger sizes: {found:?}");
        // a pool made up to its fourth size from the start, a scan through it:
        // the same candidates, the sizes being there already
        let (whole, _) = crate::prove::pool_for(n.bit_len(), 3, &params, None);
        assert_eq!(candidates_through(&n, &whole, tdivexp, 3), found);
        // the primes and the discriminants of the first sizes come first, unchanged
        let (grown, first) = (grown.data(), first.data());
        assert_eq!(&grown.primes[..first.primes.len()], &first.primes[..]);
        assert_eq!(&grown.discs[..first.discs.len()], &first.discs[..]);
        assert!(grown.discs.len() > first.discs.len());
        assert_eq!(grown.sizes, [(9, first.discs.len()), (16, grown.sizes[1].1), (29, grown.sizes[2].1), (51, grown.discs.len())]);
        assert!(grown.sizes.windows(2).all(|pair| pair[0].1 < pair[1].1));
        assert!(grown.discs.iter().map(|disc| disc.d).collect::<HashSet<_>>().len() == grown.discs.len(), "a discriminant twice");
        // every discriminant is smooth over the primes, and its factors are indexed in them
        for disc in &grown.discs {
            for &f in &disc.fac {
                assert!(disc.d.unsigned_abs() % grown.primes[f as usize] == 0, "D = {}", disc.d);
            }
        }
        // the pool has no size past its largest one
        let (largest, _) = crate::prove::pool_for(n.bit_len(), u32::MAX, &params, None);
        assert_eq!(largest.attempt(), 11);
        assert!(!largest.enlarge() && !largest.grow_to(12));
        assert_eq!(shape(n.bit_len(), 12, params.pmax), None);
        assert_eq!(shape(n.bit_len(), 11, params.pmax).map(|shape| shape.pmax), Some(61_440));
        let mut scan = Scan::new(&n, &largest, tdivexp, 1, &CpuEngine);
        while scan.enlarge() {}
        assert_eq!(scan.size(), 11);
    }

    /// Whether the size `size` of the pool has the discriminant, as
    /// `disc::table_with` makes it.
    fn size_has(disc: &Disc, size: Shape, primes: &[u64]) -> bool {
        disc.d.unsigned_abs() <= size.dmax
            && disc.h <= size.hmax
            && (disc.o <= size.omax || disc.cost < size.costmax)
            && disc.fac.iter().all(|&f| primes[f as usize] <= size.pmax)
    }

    #[test]
    fn every_size_made_from_the_start() {
        // For a proof that does not go back: the pool has every size from the
        // start, made once.  From `BIGPOOL_BITS` on, the sizes have the same
        // range, and the pool is the one the sizes make one after the other
        // up to the last of them: the same primes, the same discriminants in
        // the same order with the same costs.
        // three sizes: making them one after the other is the dear part here
        let params = crate::prove::Params { pmax: Some(24_000), backtracks: 0, ..Default::default() };
        let growing = crate::prove::Params { pmax: Some(24_000), ..Default::default() };
        let bits = cst::BIGPOOL_BITS;
        let largest = largest_attempt(bits, params.pmax);
        assert_eq!(largest, 2);
        let (pool, _) = crate::prove::pool_for(bits, 0, &params, None);
        let data = pool.data();
        let (made, _) = crate::prove::pool_for(bits, u32::MAX, &growing, None);
        let (whole, made) = (&*data, &*made.data());
        assert_eq!((whole.sizes.len(), pool.attempt()), (largest as usize + 1, largest));
        assert_eq!((whole.primes.as_slice(), whole.sizes.as_slice()), (made.primes.as_slice(), made.sizes.as_slice()));
        let of = |data: &PoolData| data.discs.iter().map(|disc| (disc.d, disc.h, disc.o, disc.cost, disc.fac.clone())).collect::<Vec<_>>();
        assert_eq!(of(&whole), of(&made));
        assert_eq!(whole.with_prime.len(), made.with_prime.len());
        assert!(whole.with_prime.iter().zip(&made.with_prime).all(|(a, b)| a == b));
        placed_by_size(&whole, &shape_all(bits, params.pmax));
        assert!(whole.sizes.windows(2).all(|pair| pair[0].0 < pair[1].0 && pair[0].1 < pair[1].1), "a size adds nothing");
        // there is no size to make: a scan that asks for the next one gets
        // the one that is there, and nothing once it sees the last
        assert!(!pool.enlarge() && !pool.grow_to(largest + 1) && pool.attempt() == largest);
        let n = UBig::from(2u8).pow(bits as usize) - UBig::from(39u8);
        let mut scan = Scan::new(&n, &pool, cst::tune(bits).2, 1, &CpuEngine);
        assert_eq!((scan.size(), primes_seen(&scan, &pool)), (0, made.sizes[0].0));
        for size in 1..=largest as usize {
            assert!(scan.enlarge() && primes_seen(&scan, &pool) == made.sizes[size].0 && pool.attempt() == largest);
        }
        assert!(scan.at_largest() && !scan.enlarge());
    }

    /// Every discriminant is where the first size that has it puts it.
    fn placed_by_size(data: &PoolData, shapes: &[Shape]) {
        assert_eq!(shapes.len(), data.sizes.len());
        let froms = std::iter::once(0).chain(data.sizes.iter().map(|&(_, discs)| discs));
        for (k, ((_, discs), from)) in data.sizes.iter().zip(froms).enumerate() {
            for disc in &data.discs[from..*discs] {
                assert!(size_has(disc, shapes[k], &data.primes) && (k == 0 || !size_has(disc, shapes[k - 1], &data.primes)), "D = {} at size {k}", disc.d);
            }
        }
        assert_eq!(data.sizes.last().expect("a size").1, data.discs.len());
    }

    #[test]
    fn the_whole_pool_of_a_small_number() {
        // Below `BIGPOOL_BITS` the range of a size is the square of its
        // largest prime: the sizes do not have the same range, and the cost
        // of a discriminant is estimated where 4|D| is out of it.  The pool
        // with every size made from the start has each discriminant at the
        // first size that has it all the same, and what a scan finds through
        // it is what a scan finds through the pool as it grows.
        let mut rng = Rng::from_seed(13);
        let n = random_prime(&mut rng, 256);
        let params = crate::prove::Params { pmax: Some(30), backtracks: 0, ..Default::default() };
        let growing = crate::prove::Params { pmax: Some(30), ..Default::default() };
        let largest = largest_attempt(n.bit_len(), params.pmax);
        let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &params, None);
        let (grown, _) = crate::prove::pool_for(n.bit_len(), 0, &growing, None);
        assert_eq!((pool.attempt(), pool.data().sizes.len()), (largest, largest as usize + 1));
        // the size a pool is asked for does not matter
        assert_eq!(crate::prove::pool_for(n.bit_len(), 2, &params, None).0.data().sizes, pool.data().sizes);
        placed_by_size(&pool.data(), &shape_all(n.bit_len(), params.pmax));
        let found = candidates_through(&n, &pool, tdivexp, largest);
        assert_eq!(found, candidates_through(&n, &grown, tdivexp, largest));
        assert!(found.len() >= 4, "{} candidates", found.len());
    }

    /// Every size of the pool, from the first to the largest.
    fn shape_all(bits: usize, pmax: Option<u64>) -> Vec<Shape> {
        (0..=largest_attempt(bits, pmax)).map(|attempt| shape(bits, attempt, pmax).expect("a size")).collect()
    }

    #[test]
    fn scan_enlarges_the_pool() {
        // FLINT's regression case: a 1950-bit prime with n = 7 mod 8, for which few
        // discriminants are usable and which has, by chance, no prime cofactor among
        // those of the default pool: the pool has to be enlarged, not given up on.
        let text = "88363814595325262951445720094930589777897145434462564937225488250994905022645222622725601396515582699063218221298025377608393118898106025205715037109591592612870685613877007100075133857203704904169022111933792777110350644611870624711587786863084348383335529279048305428172521478762017194976755312496362372974683031007992968097665280297619129559210622475419066399613556576823984180069109344036197352261142667486746457452339168941999567662039924945596078213579199882014901965117705901630993160274997938406439568014705038962747091037015881295787311820800467719372094876330311922693956283303";
        let n: UBig = text.parse().unwrap();
        assert_eq!(n.bit_len(), 1950);
        assert_eq!(mod_small(&n, 8), 7);
        assert!(dashu_ntheory::is_probable_prime(&n));
        let params = crate::prove::Params::default();
        let (pool, tdivexp) = crate::prove::pool_for(n.bit_len(), 0, &params, None);
        let mut scan = Scan::new(&n, &pool, tdivexp, 4, &CpuEngine);
        assert!(scan.next_candidate(&mut primorial_on_demand()).is_none(), "a candidate at the default pool");
        // the second size has a cofactor, a dear one (h = 104 without Weber's
        // function: a level of degree 13 by polynomial powers): it is parked
        assert!(scan.enlarge());
        assert!(scan.next_candidate(&mut primorial_on_demand()).is_none());
        assert!(!scan.parked.is_empty() && scan.parked.iter().all(|entry| entry.cost > PATIENCE), "{:?}", scan.parked);
        // the third size: what it adds is scanned first.  Its cofactors are
        // of class numbers the first size does not admit (n = 7 mod 8 leaves
        // few discriminants), so they are parked as long as the scan has
        // something else to look at; at the end they are taken, and the dear
        // one of the second size with them: the cheapest by the score.
        assert!(scan.enlarge());
        let cand = scan.next_candidate(&mut primorial_on_demand()).expect("a candidate with the enlarged pool");
        check_candidate(&n, &pool, &cand, tdivexp);
        assert!(cand.cost <= PATIENCE, "the dear one was taken: cost {}", cand.cost);
        assert!(scan.patience == PATIENCE && !scan.parked.is_empty() && scan.parked.iter().all(|entry| entry.cost > PATIENCE));
        assert_eq!(scan.pprime, primes_seen(&scan, &pool));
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
            let plan = ring.sqrt_plan();
            for _ in 0..6 {
                let a = rng.next_below(&n) | UBig::ONE;
                let element = ring.reduce(a.clone());
                let ours = plan.sqrt(ring.reduce(a));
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
