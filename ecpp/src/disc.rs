//! The discriminant pool: the fundamental discriminants that are smooth over
//! a fixed set of small primes, with their class numbers, sorted by the
//! estimated cost of realising a step with them.
//!
//! Translated from FLINT's `disc.c`.
//!
//! A fundamental discriminant D < 0 factors as D = q0 . prod p^*, where
//! p^* = (-1)^((p-1)/2) p runs over the odd primes dividing D and q0 is 1,
//! -4, 8 or -8.  The Kronecker symbols (p^* / n), (q0 / n) are the genus
//! characters.  For prime n, n is represented by the principal form of
//! discriminant D (which is what Cornacchia decides) only if all of them are
//! 1, and then with probability 2^(g-1) / h, where g is the number of
//! characters; one over the odd part o = h / 2^(g-1) of the class number.
//!
//! So the square root of D modulo n is only ever needed when every p^*
//! dividing D is a square modulo n, and it is the product of the square
//! roots of the p^*, each computed once per n.  The pool is therefore made
//! of the discriminants that are smooth over the fixed set: their square
//! roots cost nothing beyond that set, and thousands of D's are available
//! for every n.

use crate::classpoly::kummer::DEGREES;
use crate::params::{self as cst, DISC_MAXFAC};
use crate::par;

/// One discriminant of the pool.
#[derive(Debug, Clone, PartialEq)]
pub struct Disc {
    /// The discriminant, negative and fundamental.
    pub d: i64,
    /// Its class number.
    pub h: u32,
    /// The number of genus characters: odd prime factors of D, plus one for q0.
    pub g: u8,
    /// The odd part h / 2^(g-1) of the class number.
    pub o: u32,
    /// 1, -4, 8 or -8: D = q0 . prod p^*.
    pub q0: i64,
    /// The odd primes dividing D, as indices into the pool's prime list.
    pub fac: Vec<u16>,
    /// The estimated cost of realising a step with D (the optimistic estimate, v even).
    pub cost: f64,
    /// The precision of the numerics of the class field tower, in bits, for
    /// v odd and for v even; 0 when there is no tower.
    tower_precision: [u32; 2],
    /// The precision of the numerics of H_D, in bits.
    hilbert_precision: u32,
}

impl Disc {
    /// The discriminant `d` with its class number, genus characters and odd
    /// part, and the precisions of the cost model, from the reduced forms;
    /// without the indices of its prime factors.
    #[cfg(test)]
    pub(crate) fn describe(d: i64) -> Disc {
        let abs = d.unsigned_abs();
        let h = dashu_quadratic::reduced_forms(d).len() as u32;
        // D = q0 . prod p^*, the product over the odd primes dividing D
        let mut rest = abs >> abs.trailing_zeros();
        let mut prodstar: i64 = 1;
        let mut g = u8::from(rest != abs);
        let mut p = 3u64;
        while p * p <= rest {
            if rest % p == 0 {
                rest /= p;
                prodstar *= if p % 4 == 1 { p as i64 } else { -(p as i64) };
                g += 1;
            } else {
                p += 2;
            }
        }
        if rest > 1 {
            prodstar *= if rest % 4 == 1 { rest as i64 } else { -(rest as i64) };
            g += 1;
        }
        let mut disc = Disc {
            d,
            h,
            g,
            o: (h >> (g - 1)).max(1),
            q0: -(abs as i64) / prodstar,
            fac: Vec::new(),
            cost: 0.0,
            tower_precision: [0; 2],
            hilbert_precision: 0,
        };
        let lgh = |disc: i64| {
        dashu_quadratic::reduced_forms(disc)
            .iter()
            .map(|form| { let (a, _, _) = form.to_parts(); 1.0 / i64::try_from(a).unwrap() as f64 })
            .sum()
    };
        disc.set_precisions(lgh(d), (d & 1 == 1).then(|| lgh(4 * d)));
        disc
    }

    /// The class number of the order of conductor 2 in Q(sqrt(D)), of
    /// discriminant 4D, for odd D: three times h(D) when |D| = 3 mod 8,
    /// h(D) when |D| = 1 mod 8.
    fn h4(&self) -> u32 {
        if self.d.unsigned_abs() & 7 == 3 {
            3 * self.h
        } else {
            self.h
        }
    }

    /// The precisions of the numerics, for [`cost`]: `lgh` is the sum of
    /// 1/a over the reduced forms of D and `lgh4` that over the forms of 4D
    /// when D is odd; with sqrt|D| they make the heights of H_D and H_4D.
    fn set_precisions(&mut self, lgh: f64, lgh4: Option<f64>) {
        if self.h > 1 {
            self.hilbert_precision = crate::classpoly::hilbert_precision(self.d, self.h, lgh).max(1) as u32;
            let towers = [use_tower(self, false), use_tower(self, true)]
                .map(|tower| tower.map(|tower| if tower == 4 * self.d { (tower, self.h4()) } else { (tower, self.h) }));
            for (tower, slot) in towers.into_iter().zip(self.tower_precision.iter_mut()) {
                if let Some((tower, h)) = tower {
                    let lgh = if tower == 4 * self.d { lgh4.expect("odd D") } else { lgh };
                    *slot = crate::classpoly::tower_precision(tower, h, lgh).max(1) as u32;
                }
            }
        } else {
            self.hilbert_precision = 1;
        }
    }
}

/// Whether Weber's function can serve as the class invariant: for even D
/// directly, for odd D through the order of conductor 2 (discriminant 4D)
/// when the v of 4n = t^2 + |D| v^2 is even.
pub fn use_weber(d: i64, veven: bool) -> bool {
    let abs_d = d.unsigned_abs();
    let m = abs_d >> 2;
    (abs_d & 3 == 0 && (m & 7) != 4 && (m & 7) != 0) || (abs_d & 1 != 0 && veven)
}

/// Whether the class field tower (with the Weber invariant when possible)
/// leads to a curve for this discriminant; returns the discriminant to
/// build the tower on, D or 4D.
pub fn use_tower(d: &Disc, veven: bool) -> Option<i64> {
    if d.h >= 2 && (use_weber(d.d, veven) || d.h <= 48) {
        let odd = d.d.unsigned_abs() & 1 != 0;
        Some(if odd && veven { 4 * d.d } else { d.d })
    } else {
        None
    }
}

/// A scalar multiplication on the curve at `bits` bits, in seconds: 6.2 ms
/// at 1024 bits, 274 ms at 4096.
pub(crate) fn scalar_multiplication(bits: usize) -> f64 {
    0.0062 * (bits.max(200) as f64 / 1024.0).powf(2.7)
}

/// The cost of a multiplication of complex balls at `prec` bits, in
/// microseconds, on one core: measured on this machine from 1000 to 16000
/// bits, with x = prec / 1000.
fn ball_mul(prec: f64) -> f64 {
    let x = prec / 1000.0;
    if x < 1.0 {
        5.5 * x.powf(0.6)
    } else if x <= 4.5 {
        5.2 - 0.34 * x + 0.667 * x * x
    } else {
        2.71 * x.powf(1.265)
    }
}

/// The cost of one value of Weber's function at the principal form, in
/// microseconds, by x = prec / 1000: an exponential and the eta series.
const WEBER_VALUE: [(f64, f64); 10] =
    [(0.25, 201.0), (0.5, 277.0), (1.0, 376.0), (2.0, 854.0), (3.0, 1388.0), (4.5, 2628.0), (6.0, 5339.0), (8.0, 10193.0), (12.0, 23201.0), (16.0, 42911.0)];

/// The cost of one value of j at the principal form, in microseconds, by
/// x = prec / 1000: an exponential and the theta series.
const J_VALUE: [(f64, f64); 10] =
    [(0.25, 83.0), (0.5, 112.0), (1.0, 163.0), (2.0, 315.0), (3.0, 461.0), (4.5, 821.0), (6.0, 1465.0), (8.0, 2615.0), (12.0, 4914.0), (16.0, 8151.0)];

/// The cost at `x` from a table of measured points, in a logarithmic
/// interpolation, and on the last slope beyond them.
fn between(table: &[(f64, f64)], x: f64) -> f64 {
    if x <= table[0].0 {
        return table[0].1;
    }
    let logs = |i: usize| (table[i].0.ln(), table[i].1.ln());
    let (x, mut x0, mut c0) = (x.ln(), table[0].0.ln(), table[0].1.ln());
    for i in 1..table.len() {
        let (x1, c1) = logs(i);
        if x <= x1 {
            return (c0 + (c1 - c0) * (x - x0) / (x1 - x0)).exp();
        }
        (x0, c0) = (x1, c1);
    }
    let (xp, _) = logs(table.len() - 2);
    (c0 + (c0 - logs(table.len() - 2).1) * (x - x0) / (x0 - xp)).exp()
}

/// The cost of one value of the class invariant of the fundamental
/// discriminant `d` at `prec` bits, in microseconds, on the average over
/// its reduced forms.  Weber's function: a quotient of two eta values, 1.25
/// times the principal form's, the other forms' series being longer.  j: the
/// theta series of the form (a, b) take sqrt(prec . a) terms, four
/// multiplications each; as the first coefficients grow with |D|, so does
/// their average.  Measured on H_D of 100 to 500 classes, to 15 per cent.
fn value(d: i64, prec: f64, weber: bool) -> f64 {
    let x = prec / 1000.0;
    if weber {
        1.25 * between(&WEBER_VALUE, x)
    } else {
        between(&J_VALUE, x) + 0.0202 * (d.unsigned_abs() as f64).powf(0.4) * prec.sqrt() * ball_mul(prec)
    }
}

/// The work of the Kummer values of one block of a level of degree p
/// ([`crate::classpoly::kummer::values`]): the resolvents, their p-th powers
/// and the coordinates, about p^2.8 multiplications of complex balls.
/// Measured on towers of 176 to 352 classes, from 2100 to 7800 bits.
fn kummer_block(p: usize) -> f64 {
    match p {
        5 => 200.0,
        7 => 1100.0,
        11 => 4500.0,
        _ => 4500.0,
    }
}

/// The time of the numerics of the class field tower of the fundamental
/// discriminant `d` of class number `h` at `prec` bits, in seconds: the h
/// values of the class invariant; the Kummer values of the blocks when
/// `kummer`; and the Hecke trees, (1 + 2v) (h' / p)^2 / 2 multiplications at
/// a level of degree p above h' classes and v vectors: the p coefficients
/// of the relative polynomial, and the (p - 1)^2 Kummer vectors at the
/// degrees 5 to 13.  The precision is [`crate::classpoly::tower_precision`],
/// or that the Kummer data need
/// ([`crate::classpoly::kummer_precision`]).  Measured on towers of 144 to
/// 512 classes, to 25 per cent.
fn tower_numerics(d: i64, h: u32, prec: f64, weber: bool, kummer: bool) -> f64 {
    let mul = ball_mul(prec);
    let values = h as f64 * value(d, prec, weber);
    let mut kummer_values = 0.0;
    // the levels from the top, where the largest prime factor of h lies
    let mut factors = Vec::new();
    let (mut rest, mut p) = (h, 2);
    while rest > 1 {
        while rest % p == 0 {
            rest /= p;
            factors.push(p);
        }
        p += 1;
    }
    let mut tree = 0.0;
    let mut classes = h as f64;
    for &p in factors.iter().rev() {
        let vectors = if kummer && DEGREES.contains(&(p as usize)) {
            kummer_values += (classes / p as f64) * kummer_block(p as usize);
            (p * p - p + 1) as f64
        } else {
            p as f64
        };
        tree += (1.0 + 2.0 * vectors) * (classes / p as f64).powi(2) / 2.0;
        classes /= p as f64;
    }
    (values + (kummer_values + tree) * mul) * 1e-6 + 0.001
}

/// The time of the numerics of H_D, of degree h, at `prec` bits, in
/// seconds: the h values of j (the product of the factors is one per cent
/// of it).
fn hilbert_numerics(d: i64, h: u32, prec: f64) -> f64 {
    h as f64 * value(d, prec, false) * 1e-6 + 0.001
}

/// The time of one root of a polynomial of degree 5 that splits completely,
/// by the integer products of [`crate::poly::kron`], in units of one scalar
/// multiplication, by the size of n; [`ROOT_TWENTY_THREE`] the same at the
/// degree 23, the largest degree the proofs had a level of before the
/// powers grew cheap.  A degree between the two lies on the line joining
/// them, to 20 per cent; beyond the 23, through the degree 29, a third
/// above it (measured at 4096 and 8192 bits), which puts the degree 85 at
/// four times the 23 at 4096 bits, as measured, and at half its time at
/// 8192 bits, the products growing faster from there.  With n twice as
/// large the root takes 4.3 to 6 times longer, the scalar multiplication
/// 6.5 times: in these units the root gets cheaper with the size.  Measured
/// on this machine, n = 1 (mod p) as at a level of degree p: five
/// polynomials by point up to 2048 bits, three at 4096, two at 8192, one
/// at 16384 (`poly::kron::tests::the_time_of_a_root`).
const ROOT_FIVE: [(f64, f64); 7] = [(256.0, 13.6), (512.0, 7.5), (1024.0, 5.4), (2048.0, 4.6), (4096.0, 4.2), (8192.0, 4.2), (16384.0, 2.3)];

const ROOT_TWENTY_THREE: [(f64, f64); 7] = [(256.0, 126.0), (512.0, 77.1), (1024.0, 57.5), (2048.0, 32.3), (4096.0, 19.4), (8192.0, 14.9), (16384.0, 12.3)];

/// A root of a polynomial of degree `degree` that splits completely over
/// the field of n of `bits` bits, in units of one scalar multiplication: by
/// radicals up to degree 4, from [`crate::poly::kron::BITS`] on in a degree
/// of 5 or more by the integer products ([`ROOT_FIVE`]), below by the
/// powers of `dashu-poly`, which multiplies and reduces degree-p
/// polynomials with p^2 multiplications.
pub(crate) fn root_finding(degree: u32, bits: usize) -> f64 {
    match degree {
        0 | 1 => 0.0,
        2 => 0.1,
        3 => 0.5,
        4 => 0.7,
        p if bits < crate::poly::kron::BITS => 0.3 * (p as f64).powi(2),
        p => {
            let five = between(&ROOT_FIVE, bits as f64);
            let twenty_three = between(&ROOT_TWENTY_THREE, bits as f64);
            if p <= 23 {
                five + (twenty_three - five) * (p as f64 - 5.0) / 18.0
            } else {
                twenty_three * (1.0 + (p as f64 - 23.0) / 20.0)
            }
        }
    }
}

/// Whether the tower of the fundamental discriminant `tower` of `d` can
/// carry Kummer data: not the tower of 4D of an odd D with D = 1 (mod 8).
/// Asked for, their numerators do not round to the order of K there: of
/// the 58 such towers of four proofs, 54 carry none and 4 have them at one
/// of two levels of degree 5, while the 468 towers of every other kind
/// carry them at every level of degree 5 to 13.
fn carries_data(d: &Disc, tower: i64) -> bool {
    !(tower == 4 * d.d && d.d.rem_euclid(8) == 1)
}

/// The tower of a step with n: [`use_tower`], except for odd D with v even
/// and D = 1 (mod 8), whose tower of 4D carries no Kummer data: the tower
/// of D itself, with j, has them, and is taken when the step could use
/// them, as it is for v odd — from [`cst::KUMMER_BITS`] on, n = +-1
/// (mod p) at a level of degree p, and the class number small enough for j
/// ([`use_tower`] with v odd).  The class field is the same, h(4D) = h(D);
/// only the numerics are dearer.  `nmodp2` are the residues of n modulo
/// the squares of 5, 7, 11 and 13.
pub fn step_tower(d: &Disc, veven: bool, bits: usize, nmodp2: Option<&[u64; 4]>) -> Option<i64> {
    let tower = use_tower(d, veven)?;
    if veven && !carries_data(d, tower) && use_tower(d, false) == Some(d.d) && bits >= cst::KUMMER_BITS && nmodp2.is_some_and(|nmodp2| kummer_spared(d.h, bits, nmodp2) > 0.0) {
        Some(d.d)
    } else {
        Some(tower)
    }
}

/// The class number, the invariant and the slot of [`Disc::tower_precision`]
/// of the tower of the fundamental discriminant `tower` of `d`: D or 4D
/// ([`use_tower`], [`step_tower`]).  The precision of the tower of D is in
/// the slot of v odd whatever v is, that of 4D in the slot of v even.
fn tower_of(d: &Disc, tower: i64) -> (u32, bool, usize) {
    if tower == 4 * d.d { (d.h4(), true, 1) } else { (d.h, use_weber(d.d, false), 0) }
}

/// The descent through a level of a class field tower by its Kummer data in
/// F_n, for n = 1 (mod p) with p dividing n - 1 exactly once: a primitive
/// p-th root of unity, the p-th root of A, and the (p - 1)^2 evaluations of
/// Hecke numerators, in units of one scalar multiplication.  Two powers of
/// n; 0.14 to 0.25 of a scalar multiplication from 1024 to 16384 bits, the
/// same at the degrees 5, 7, 11 and 13.  Measured on this machine
/// (`classpoly::tower::tests::the_time_of_a_kummer_descent`).
const ROOT_IN_F: f64 = 0.17;

/// The same with p^2 dividing n - 1: the p-th root is a discrete logarithm
/// in the p-Sylow subgroup, with two powers more.
const ROOT_IN_F_TWICE: f64 = 0.34;

/// The same in F_(n^2), for n = -1 (mod p) with p dividing n + 1 exactly
/// once: two powers there, one of the length of n and one of n^2, each
/// product in three of F_n; the same at every degree.  Above 4096 bits
/// about one scalar multiplication, which the powers of a degree-5
/// polynomial cost at 16384.
const ROOT_IN_F2: [(f64, f64); 6] = [(1024.0, 1.29), (2048.0, 1.17), (4096.0, 0.97), (8192.0, 1.09), (12_288.0, 1.11), (16_384.0, 1.18)];

/// The same with p^2 dividing n + 1: the discrete logarithm, two powers
/// more: two to three times the descent by the power.
const ROOT_IN_F2_TWICE: [(f64, f64); 6] = [(1024.0, 3.0), (2048.0, 2.53), (4096.0, 2.13), (8192.0, 2.5), (12_288.0, 2.59), (16_384.0, 2.7)];

/// Whether the Kummer data of a level of degree `p` serve n of the residue
/// `residue` modulo p^2: n = +-1 (mod p), the only residues they serve
/// ([`classpoly::kummer`]).
fn served(p: usize, residue: u64) -> bool {
    residue % p as u64 == 1 || residue % p as u64 == (p - 1) as u64
}

/// The price of the descent through the Kummer data of a level of degree `p`
/// for n of `bits` bits with the residue `residue` modulo p^2, which serves
/// it ([`served`]): in F_n for n = 1 (mod p) ([`ROOT_IN_F`]), in F_(n^2)
/// for n = -1 (mod p) ([`ROOT_IN_F2`]), with p^2 dividing n - 1 or n + 1
/// by the discrete logarithm ([`ROOT_IN_F_TWICE`], [`ROOT_IN_F2_TWICE`]).
pub(crate) fn kummer_root(p: usize, bits: usize, residue: u64) -> f64 {
    let in_f2 = residue % p as u64 == (p - 1) as u64;
    let twice = residue == if in_f2 { (p * p - 1) as u64 } else { 1 };
    match (in_f2, twice) {
        (false, false) => ROOT_IN_F,
        (false, true) => ROOT_IN_F_TWICE,
        (true, false) => between(&ROOT_IN_F2, bits as f64),
        (true, true) => between(&ROOT_IN_F2_TWICE, bits as f64),
    }
}

/// What the Kummer data spare at a level of degree `p` they serve, with n
/// of `bits` bits and the residue `residue` modulo p^2: the powers of its
/// polynomial, less the descent ([`root_finding`], [`kummer_root`]); nothing
/// when the descent is the dearer of the two, the polynomial being taken
/// then ([`level_cost`], `Kummer::descent`).
fn spared(p: usize, bits: usize, residue: u64) -> f64 {
    (root_finding(p as u32, bits) - kummer_root(p, bits, residue)).max(0.0)
}

/// What the Kummer data of the tower of class number `h` spare at a step
/// with n of `bits` bits, in units of one scalar multiplication: what they
/// spare at a level ([`spared`]) at every level of degree p among 5, 7, 11
/// and 13 with n = +-1 (mod p) in `nmodp2`, the residues of n modulo their
/// squares.  The bottom polynomial of degree p is not a level ([`levels`]).
fn kummer_spared(h: u32, bits: usize, nmodp2: &[u64; 4]) -> f64 {
    let bottom = (2..).find(|p| h % p == 0).expect("h > 1");
    DEGREES
        .iter()
        .copied()
        .zip(nmodp2.iter().copied())
        .filter(|&(p, residue)| served(p, residue))
        .map(|(p, residue)| {
            let (mut rest, mut levels) = (h, 0);
            while rest % p as u32 == 0 {
                rest /= p as u32;
                levels += 1;
            }
            levels -= usize::from(p as u32 == bottom);
            levels as f64 * spared(p, bits, residue)
        })
        .sum()
}

/// Whether the class field tower of `d` is built with the Kummer data for a
/// step with n of `bits` bits: from [`cst::KUMMER_BITS`] on, when one of
/// its levels has degree p among 5, 7, 11 and 13 with n = +-1 (mod p), the
/// only case in which the data serve this n ([`classpoly::kummer`]); where
/// they are built, with the Weber invariant or for a small class number;
/// and when they pay for themselves in one step: the numerics they add,
/// at the precision their numerators need ([`classpoly::kummer_precision`]),
/// cost less than the powers they spare ([`kummer_spared`]).  The tower
/// without the data being in the cache already (`plain_cached`), all the
/// numerics with them are added.  So a tower whose numerators are much
/// taller than its class polynomial, at the degree 11 with a large D, keeps
/// its powers.  `nmodp2` are the residues of n modulo the squares of these
/// primes.  The tower is that of the step ([`step_tower`]).
pub fn kummer_wanted(d: &Disc, veven: bool, bits: usize, nmodp2: &[u64; 4], plain_cached: bool) -> bool {
    if bits < cst::KUMMER_BITS {
        return false;
    }
    let Some(tower) = step_tower(d, veven, bits, Some(nmodp2)) else {
        return false;
    };
    let (h, weber, slot) = tower_of(d, tower);
    let spared = kummer_spared(h, bits, nmodp2);
    if spared <= 0.0 || !(weber || h <= 64) || !carries_data(d, tower) {
        return false;
    }
    let prec = d.tower_precision[slot];
    let with = tower_numerics(tower, h, crate::classpoly::kummer_precision(tower, h, prec as usize, weber) as f64, weber, true);
    let added = if plain_cached { with } else { with - tower_numerics(tower, h, prec as f64, weber, false) };
    added / scalar_multiplication(bits) < spared
}

/// The price of a level of degree `p` at `bits` bits: [`root_finding`],
/// less what the Kummer data spare ([`spared`]) when the level has them
/// (`kummer`: the data are built for this n, [`kummer_wanted`]) and n
/// serves them; from [`cst::KUMMER_BITS`] on, the data being priced below
/// it whatever a tower in the cache holds.
fn level_cost(p: u32, bits: usize, nmodp2: Option<&[u64; 4]>, kummer: bool) -> f64 {
    let powering = root_finding(p, bits);
    let residue = DEGREES.iter().copied().zip(nmodp2.into_iter().flatten().copied()).find(|&(degree, _)| degree == p as usize).map(|(_, residue)| residue);
    match residue {
        Some(residue) if bits >= cst::KUMMER_BITS && kummer && served(p as usize, residue) => powering - spared(p as usize, bits, residue),
        _ => powering,
    }
}

/// The price of the levels of a tower of class number `h`: one
/// [`level_cost`] per prime factor, except for the bottom polynomial, whose
/// degree is the smallest prime factor of h (the composition series puts
/// the large primes on top): always by its powers, there being no level
/// below to carry Kummer data.
fn levels(h: u32, bits: usize, nmodp2: Option<&[u64; 4]>, kummer: bool) -> f64 {
    let mut cost = 0.0;
    let mut p: u32 = 2;
    let mut rest = h;
    let mut bottom = true;
    while rest > 1 {
        while rest % p == 0 {
            rest /= p;
            cost += level_cost(p, bits, if bottom { None } else { nmodp2 }, kummer);
            bottom = false;
        }
        p += 1;
    }
    cost
}

/// Whether the levels of the tower of `d` are descended through the Kummer
/// data for a step with n: those in the cache serve whatever they cost
/// (`cached`, as for [`cost`]); a tower to build gets them when they pay
/// for themselves ([`kummer_wanted`]).
pub(crate) fn kummer_used(d: &Disc, veven: bool, bits: usize, nmodp2: Option<&[u64; 4]>, cached: Option<bool>) -> bool {
    match cached {
        Some(true) => nmodp2.is_some(),
        _ => nmodp2.is_some_and(|nmodp2| kummer_wanted(d, veven, bits, nmodp2, cached == Some(false))),
    }
}

/// Estimated cost of realising a step with D for n, in units of one scalar
/// multiplication on the curve at the size of the number: the twists, the
/// class polynomial numerics, and the root findings of the descent, each
/// level of a class field tower being one.  The constants are measured on
/// this implementation (a release build on one core of a Xeon Gold 6462C),
/// see [`scalar_multiplication`], [`tower_numerics`] and [`root_finding`].
///
/// `cached` says what the cache holds of the class polynomial numerics of
/// D: `None` nothing, `Some(kummer)` the tower of the step
/// ([`step_tower`]), with its Kummer data or without.  `nmodp2`, the
/// residues of n modulo the squares of 5, 7, 11 and 13, tell the levels the
/// Kummer data of the tower serve ([`kummer_wanted`]) and what the descent
/// through them costs there ([`kummer_root`]): the less of it and of the
/// powers ([`level_cost`]); without them every level costs its powers, and
/// the tower is priced without the data.  The bottom polynomial of the
/// tower has the smallest prime factor of the class number for its degree:
/// it is always by its powers.
pub fn cost(d: &Disc, veven: bool, bits: usize, cached: Option<bool>, nmodp2: Option<&[u64; 4]>) -> f64 {
    // the twists are tried in turn: 2 for an ordinary D, a full scalar
    // multiplication and the second one in half of the cases.  For D = -3
    // and -4 the characters predict the twist first (the realisation
    // measured no fallbacks at 22551 to 41007 bits): one scalar
    // multiplication, no tries
    let mut cost = match d.d {
        -3 | -4 => 1.0,
        _ => 1.5,
    };
    if d.h == 1 {
        return cost;
    }
    let kummer = kummer_used(d, veven, bits, nmodp2, cached);
    let numerics = if let Some(tower) = step_tower(d, veven, bits, nmodp2) {
        // The class field tower.  Odd D with v even goes through the order
        // of conductor 2, of discriminant 4D: three times the class number
        // for |D| = 3 mod 8; the same for |D| = 1 mod 8.
        let (h, weber, slot) = tower_of(d, tower);
        let numerics = if cached == Some(true) || (cached.is_some() && !kummer) {
            0.0
        } else {
            let mut prec = d.tower_precision[slot];
            if kummer {
                prec = crate::classpoly::kummer_precision(tower, h, prec as usize, weber) as u32;
            }
            tower_numerics(tower, h, prec as f64, weber, kummer)
        };
        cost += levels(h, bits, nmodp2, kummer);
        numerics
    } else {
        // No tower (j and h > 48): a root of the factor of H_D over the
        // genus field, of degree o, else of H_D itself.  Both need the
        // numerics of H_D.
        cost += root_finding(if d.g >= 2 { d.o } else { d.h }, bits);
        if cached.is_some() {
            0.0
        } else {
            hilbert_numerics(d.d, d.h, d.hilbert_precision as f64)
        }
    };
    cost + numerics / scalar_multiplication(bits)
}

/// The optimistic estimate (v even, numerics not cached, 4000 bits) used to
/// order and admit the pool.
pub fn pool_cost(d: &Disc) -> f64 {
    cost(d, true, 4000, None, None)
}

/// The sum of 1/a over the proper reduced forms of the discriminant -`abs`
/// (4D for an odd fundamental D), of proper class number `h`, when `abs` is
/// beyond the range of [`class_data`]: 0.55 h^0.78 ln(A)^2.43 / sqrt(abs),
/// A = sqrt(abs/3) being the largest first coefficient.  A least squares
/// fit on 2^19 <= abs <= 2^24 and 20 <= h(D) <= 400, as in the pool: within
/// 10 per cent for nine discriminants out of ten, and 25 per cent at most
/// ([`class_data`] says which forms are counted).
fn estimated_lgh(abs: u64, h: u32) -> f64 {
    let abs = abs as f64;
    0.55 * (h as f64).powf(0.78) * (abs / 3.0).sqrt().ln().powf(2.43) / abs.sqrt()
}

/// A slot of the sieve of [`class_data`]: the class number and its sum, kept
/// together so that a form is one access to memory.
#[derive(Clone, Copy)]
#[repr(C)]
struct Classes {
    h: u16,
    lgh: f32,
}

/// The class numbers h(-d) for 0 < d <= dmax, d = 0 or 1 mod 4 (the others
/// are left at 0), and the sums of 1/a over the reduced forms, which with
/// sqrt(d) make the height of H_(-d): what the precision of the class
/// polynomial numerics is made of, hence the cost of a discriminant
/// ([`Disc::set_precisions`]).
///
/// Every reduced form is counted, imprimitive ones included: for a
/// fundamental d they are the class group; for 4d, d odd, the forms of d
/// come besides the h(4d) proper ones.  A count is kept at 65535 when it
/// passes it: no discriminant of a pool has such a class number.
///
/// Class numbers are obtained by counting the reduced forms (a, b, c) of
/// discriminant b^2 - 4ac = -d, i.e. |b| <= a <= c with b >= 0 when |b| = a
/// or a = c, in one pass over all (a, b, c): for fixed (a, b) the
/// discriminants 4ac - b^2, c >= a, form an arithmetic progression with
/// step 4a.  The range of d is processed in chunks that fit in a cache, as
/// in Enge's CM library, on every thread there are
/// ([`crate::par::default_threads`]): the chunks are independent, and the
/// sieve is what making a pool costs, once.  (Enumerating the forms of
/// every discriminant of the pool instead takes minutes: `reduced_forms`
/// walks all a up to sqrt(|D|/3).)
pub fn class_data(dmax: u64) -> (Vec<u16>, Vec<f32>) {
    const CHUNK: u64 = 1 << 16;
    let parts = par::map((dmax / CHUNK) as usize + 1, par::default_threads(), |k| {
        let lo = k as u64 * CHUNK;
        let hi = (lo + CHUNK).min(dmax + 1);
        let mut chunk = vec![Classes { h: 0, lgh: 0.0 }; (hi - lo) as usize];
        sieve_chunk(&mut chunk, lo);
        let h = chunk.iter().map(|slot| slot.h).collect::<Vec<u16>>();
        let lgh = chunk.iter().map(|slot| slot.lgh).collect::<Vec<f32>>();
        (h, lgh)
    });
    let mut h = Vec::with_capacity(dmax as usize + 1);
    let mut lgh = Vec::with_capacity(dmax as usize + 1);
    for (hs, ls) in parts {
        h.extend(hs);
        lgh.extend(ls);
    }
    (h, lgh)
}

/// The forms of the discriminants -d for lo <= d < lo + chunk.len() counted
/// into `chunk` ([`class_data`]).
fn sieve_chunk(chunk: &mut [Classes], lo: u64) {
    let hi = lo + chunk.len() as u64;
    // a form has 4ac - b^2 >= 3a^2: none of this chunk's has a past sqrt(hi / 3)
    let amax = (hi / 3).isqrt() + 1;
    for a in 1..=amax {
        let step = 4 * a;
        let aa = 4 * a * a;
        // every form found adds 1/a to lgh
        let inv = 1f32 / a as f32;
        // b = 0 and b = a: once each, c >= a
        for b in [0u64, a] {
            let d0 = aa - b * b;
            if d0 >= hi {
                continue;
            }
            let mut d = if d0 < lo {
                d0 + step * (lo - d0).div_ceil(step)
            } else {
                d0
            };
            while d < hi {
                let slot = &mut chunk[(d - lo) as usize];
                slot.h = slot.h.saturating_add(1);
                slot.lgh += inv;
                d += step;
            }
        }
        // 0 < b < a: c = a once, c > a twice (b and -b); only the b whose c = a form is below hi count
        let bmin = if aa <= hi { 1 } else { (aa - hi).isqrt() + 1 };
        for b in bmin..a {
            let d0 = aa - b * b;
            let mut d = d0;
            if d0 >= lo {
                let slot = &mut chunk[(d0 - lo) as usize];
                slot.h = slot.h.saturating_add(1);
                slot.lgh += inv;
                d += step;
            } else {
                d += step * (lo - d0).div_ceil(step);
            }
            while d < hi {
                let slot = &mut chunk[(d - lo) as usize];
                slot.h = slot.h.saturating_add(2);
                slot.lgh += inv + inv;
                d += step;
            }
        }
    }
}
/// The pool: the fundamental discriminants D, -dmax <= D < 0, whose odd
/// prime factors are among `primes` (odd, increasing), with class number at
/// most `hmax` and odd part at most `omax`, or else with a cheap realisation
/// (cost below `costmax`); sorted by number of twists (D = -3, -4 first),
/// then odd part, then cost, then |D|.
#[cfg(test)]
pub fn table(primes: &[u64], dmax: u64, hmax: u32, omax: u32, costmax: f64) -> Vec<Disc> {
    table_with(&class_data(dmax), primes, dmax, hmax, omax, costmax)
}

/// [`table`] from the class numbers and the sums of 1/a of [`class_data`] for
/// a range that covers `dmax`: a pool that is enlarged does not sieve again.
pub(crate) fn table_with(classes: &(Vec<u16>, Vec<f32>), primes: &[u64], dmax: u64, hmax: u32, omax: u32, costmax: f64) -> Vec<Disc> {
    let (h, lgh) = classes;
    assert!(h.len() > dmax as usize && lgh.len() == h.len(), "the class numbers do not cover dmax");
    let h = &h[..=dmax as usize];
    let lgh = &lgh[..=dmax as usize];
    let lgh = |abs_d: u64| lgh[abs_d as usize] as f64;

    // rem[d] = d with the 2's and the primes of the set divided out: the
    // smooth d are told from the others without factoring them.  Past the
    // range of a u32 there is no such table, and the factoring below decides.
    let rem = (dmax <= u32::MAX as u64).then(|| {
        let mut rem: Vec<u32> = (0..=dmax as u32).collect();
        for r in rem.iter_mut().skip(2).step_by(2) {
            while *r % 2 == 0 {
                *r /= 2;
            }
        }
        for &p in primes {
            for r in rem.iter_mut().skip(p as usize).step_by(p as usize) {
                while *r as u64 % p == 0 {
                    *r /= p as u32;
                }
            }
        }
        rem
    });

    let mut table = Vec::new();
    for abs_d in 3..=dmax {
        let hd = h[abs_d as usize];
        if hd == 0 || hd as u32 > hmax || rem.as_ref().is_some_and(|rem| rem[abs_d as usize] != 1) {
            continue;
        }
        // fundamental: -d = 1 mod 4 squarefree, or -d = 4m with m = 2, 3 mod 4 squarefree
        let m = match (abs_d % 4, (abs_d / 4) % 4) {
            (3, _) => abs_d,
            (0, 1 | 2) => abs_d / 4,
            _ => continue,
        };
        // factor m; its odd part must be squarefree
        let mut m = m;
        let mut fac = Vec::new();
        let mut prodstar: i64 = 1;
        if m % 2 == 0 {
            m /= 2;
        }
        for (i, &p) in primes.iter().enumerate() {
            if m <= 1 {
                break;
            }
            if m % p == 0 {
                if fac.len() == DISC_MAXFAC {
                    m = 0;
                    break;
                }
                m /= p;
                if m % p == 0 {
                    m = 0;
                    break;
                }
                fac.push(i as u16);
                prodstar *= if p % 4 == 1 { p as i64 } else { -(p as i64) };
            }
        }
        if m != 1 {
            continue;
        }
        let q0 = -(abs_d as i64) / prodstar;
        let g = fac.len() as u8 + u8::from(q0 != 1);
        // o = h / 2^(g-1), rounded up (h is divisible by 2^(g-1) for fundamental D)
        let mut o = hd;
        for _ in 1..g {
            o = o.div_ceil(2);
        }
        let mut disc = Disc {
            d: -(abs_d as i64),
            h: hd as u32,
            g,
            o: o.max(1) as u32,
            q0,
            fac,
            cost: 0.0,
            tower_precision: [0; 2],
            hilbert_precision: 0,
        };
        // the sum of 1/a over the proper forms of 4D: the sieve's sum without
        // the forms (2a, 2b, 2c) of D it includes; estimated when 4|D| is out
        // of its range
        let lgh4 = (abs_d & 1 == 1).then(|| {
            if 4 * abs_d <= dmax {
                lgh(4 * abs_d) - lgh(abs_d) / 2.0
            } else {
                estimated_lgh(4 * abs_d, if abs_d & 7 == 3 { 3 * hd } else { hd } as u32)
            }
        });
        // admitted if the genus factor is small, or if the class field tower is cheap
        disc.set_precisions(lgh(abs_d), lgh4);
        let cost = pool_cost(&disc);
        if disc.o > omax && cost.partial_cmp(&costmax) != Some(std::cmp::Ordering::Less) {
            continue;
        }
        table.push(Disc { cost, ..disc });
    }

    table.sort_unstable_by(|a, b| {
        let twists = |d: &Disc| match d.d {
            -3 => 0,
            -4 => 1,
            _ => 2,
        };
        (twists(a), a.o)
            .cmp(&(twists(b), b.o))
            .then_with(|| a.cost.total_cmp(&b.cost))
            .then_with(|| a.d.unsigned_abs().cmp(&b.d.unsigned_abs()))
    });
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use cst::KUMMER_BITS;

    /// The fundamental discriminants and class numbers PARI computes (tests/data).
    fn pari() -> Vec<(i64, u32)> {
        let text = include_str!("../tests/data/class-numbers.txt");
        text.lines()
            .filter(|line| !line.starts_with('#') && !line.is_empty())
            .map(|line| {
                let (d, h) = line.split_once(' ').unwrap();
                (d.parse().unwrap(), h.parse().unwrap())
            })
            .collect()
    }

    #[test]
    fn class_numbers_against_pari() {
        let reference = pari();
        let (h, _) = class_data(10_000);
        for (d, expected) in &reference {
            assert_eq!(h[d.unsigned_abs() as usize] as u32, *expected, "D = {d}");
        }
        // the non-fundamental ones are not needed, but 1, 2 mod 4 are never discriminants
        for d in (1..10_000u64).filter(|d| d % 4 == 1 || d % 4 == 2) {
            assert_eq!(h[d as usize], 0, "d = {d}");
        }
        // the same numbers when the range is cut into several chunks, and PARI's values
        // for a few discriminants just above the first chunk boundary (2^18)
        let (h2, _) = class_data((1 << 18) + 20);
        for (d, expected) in [(3u64, 1), (4, 1), (23, 3), (262_139, 211), (262_147, 55), (262_151, 565), (262_159, 364)] {
            assert_eq!(h2[d as usize], expected, "d = {d}");
        }
        assert_eq!(h2[262_141], 0, "1 mod 4 is never a discriminant");
    }

    #[test]
    fn pool_structure() {
        let primes = dashu_ntheory::primes_up_to(100);
        let odd: Vec<u64> = primes.iter().skip(1).map(|&p| p as u64).collect();
        let pool = table(&odd, 10_000, 100, 16, 0.0);
        assert!(!pool.is_empty());
        let reference = pari();
        let mut seen = std::collections::HashSet::new();
        for d in &pool {
            assert!(seen.insert(d.d), "{} twice", d.d);
            let abs_d = d.d.unsigned_abs();
            assert!((3..=10_000).contains(&abs_d));
            // fundamental, smooth, and the factorisation D = q0 . prod p^*
            let expected_h = reference.iter().find(|&&(dd, _)| dd == d.d).map(|&(_, h)| h).expect("fundamental");
            assert_eq!(d.h, expected_h, "D = {}", d.d);
            let mut product = d.q0 as i128;
            for &i in &d.fac {
                let p = odd[i as usize];
                product *= if p % 4 == 1 { p as i128 } else { -(p as i128) };
            }
            assert_eq!(product, d.d as i128, "D = {}", d.d);
            assert!(matches!(d.q0, 1 | -4 | 8 | -8));
            assert_eq!(d.g as usize, d.fac.len() + usize::from(d.q0 != 1));
            let mut o = d.h;
            for _ in 1..d.g {
                o = o.div_ceil(2);
            }
            assert_eq!(d.o, o.max(1));
            assert!(d.o <= 16 || d.cost < 20.0);
            // the smallest D's with many units come first
        }
        // sorted by twists, odd part, cost, |D|
        for pair in pool.windows(2) {
            let (a, b) = (&pair[0], &pair[1]);
            let ta = match a.d {
                -3 => 0,
                -4 => 1,
                _ => 2,
            };
            let tb = match b.d {
                -3 => 0,
                -4 => 1,
                _ => 2,
            };
            assert!(
                (ta, a.o, a.cost, a.d.unsigned_abs()) <= (tb, b.o, b.cost, b.d.unsigned_abs()),
                "{a:?} before {b:?}"
            );
        }
        assert_eq!(pool[0].d, -3);
        assert_eq!(pool[1].d, -4);
        assert_eq!(pool[0].h, 1);
        // D = -7 . 1: the only genus character is p^* = -7 itself, and h = 1
        assert!(pool.iter().any(|d| d.d == -7 && d.h == 1 && d.g == 1 && d.o == 1 && d.q0 == 1 && d.fac == vec![2]));
        // D = -20 = (-4) . 5
        assert!(pool.iter().any(|d| d.d == -20 && d.h == 2 && d.g == 2 && d.o == 1 && d.q0 == -4 && d.fac == vec![1]));
        // D = -24 = 8 . (-3)^*
        assert!(pool.iter().any(|d| d.d == -24 && d.q0 == 8 && d.fac == vec![0]));
        // the big pool admits discriminants with a large odd part when the tower is cheap
        let small = table(&odd, 10_000, 100, 16, 0.0).len();
        let big = table(&odd, 10_000, 100, 16, crate::params::DISC_COST_MAX).len();
        assert!(big > small, "{big} vs {small}");
        // the class number bound
        assert!(table(&odd, 10_000, 2, 16, 0.0).iter().all(|d| d.h <= 2));
    }

    /// The cost without its numerics: the twists and the levels of `h` at
    /// `bits` bits for the residues `nmodp2` of n (`degree` 0), or of one
    /// root of degree `degree`.
    fn skeleton(h: u32, degree: u32, twists: f64, bits: usize, nmodp2: Option<&[u64; 4]>, kummer: bool) -> f64 {
        twists + levels(h, bits, nmodp2, kummer) + root_finding(degree, bits)
    }

    /// The tower numerics at 4096 bits for the residues `nmodp2` of n,
    /// with the Kummer data when they pay for themselves there.
    fn numerics(d: &Disc, veven: bool, nmodp2: Option<&[u64; 4]>) -> f64 {
        let tower = step_tower(d, veven, 4096, nmodp2).expect("a tower");
        let (h, weber, slot) = tower_of(d, tower);
        let kummer = nmodp2.is_some_and(|nmodp2| kummer_wanted(d, veven, 4096, nmodp2, false));
        let mut prec = d.tower_precision[slot];
        if kummer {
            prec = crate::classpoly::kummer_precision(tower, h, prec as usize, weber) as u32;
        }
        tower_numerics(tower, h, prec as f64, weber, kummer) / scalar_multiplication(4096)
    }

    /// The residues of n modulo 25, 49, 121 and 169.  n = 1 (mod p) with p
    /// dividing n - 1 exactly once: a Kummer descent in F_n at every such
    /// level.
    const KUMMER: [u64; 4] = [6, 8, 12, 14];
    /// n = 1 (mod p^2): the same, by a discrete logarithm in the p-Sylow subgroup.
    const KUMMER_TWICE: [u64; 4] = [1, 1, 1, 1];
    /// n = -1 (mod p) with p dividing n + 1 exactly once: in F_(n^2).
    const KUMMER_MINUS: [u64; 4] = [4, 6, 10, 12];
    /// n = -1 (mod p^2): in F_(n^2), by the discrete logarithm.
    const KUMMER_MINUS_TWICE: [u64; 4] = [24, 48, 120, 168];
    /// n = 2 (mod 5), 7, 11 and 13: the powers everywhere.
    const POWERING: [u64; 4] = [2, 2, 2, 2];

    #[test]
    fn described_discriminants() {
        // D = q0 . prod p^*: the genus characters and the odd part of the class number
        let d = Disc::describe(-20);
        assert_eq!((d.h, d.g, d.o, d.q0), (2, 2, 1, -4));
        let d = Disc::describe(-24);
        assert_eq!((d.h, d.q0), (2, 8));
        let d = Disc::describe(-15);
        assert_eq!((d.h, d.g, d.o, d.q0), (2, 2, 1, 1));
        let d = Disc::describe(-3);
        assert_eq!((d.h, d.g, d.o, d.q0), (1, 1, 1, 1));
        // the same as the pool says; the cost too, the sums of 1/a coming
        // from the sieve here and from the forms there (4D is estimated by
        // the pool when 4|D| > 10^4: to a factor of 2 then)
        let odd = dashu_ntheory::primes_up_to(500).into_iter().skip(1).map(u64::from).collect::<Vec<_>>();
        for d in table(&odd, 10_000, 100, 16, 1e9).iter().filter(|d| d.d.unsigned_abs() & 1 == 1) {
            let described = Disc::describe(d.d);
            assert_eq!((&described.h, described.g, described.o, described.q0), (&d.h, d.g, d.o, d.q0), "D = {}", d.d);
            let (exact, pooled) = (pool_cost(&described), d.cost);
            if 4 * d.d.unsigned_abs() <= 10_000 {
                assert!((exact - pooled).abs() < 1e-9 * exact, "D = {}: {exact} vs {pooled}", d.d);
            } else {
                assert!(exact <= 2.0 * pooled + 1e-9 && pooled <= 2.0 * exact + 1e-9, "D = {}: {exact} vs {pooled}", d.d);
            }
        }
    }

    #[test]
    fn sums_of_reciprocal_a() {
        let (h, lgh) = class_data(1 << 20);
        let sum = |disc: i64| {
            dashu_quadratic::reduced_forms(disc)
                .iter()
                .map(|form| { let (a, _, _) = form.to_parts(); 1.0 / i64::try_from(a).unwrap() as f64 })
                .sum::<f64>()
        };
        for (d, classes) in pari().into_iter().chain([(-1003, 0), (-509_096, 0)]) {
            let (count, all) = (h[d.unsigned_abs() as usize], lgh[d.unsigned_abs() as usize] as f64);
            // a fundamental discriminant has no imprimitive forms
            assert_eq!(count as usize, dashu_quadratic::reduced_forms(d).len(), "D = {d}");
            if classes != 0 {
                assert_eq!(count as u32, classes, "D = {d}");
            }
            assert!((all - sum(d)).abs() < 1e-4 * all.max(1.0), "D = {d}: {all}");
        }
        // the order of conductor 2 of an odd fundamental D: its proper class
        // number is 3h when |D| = 3 mod 8, h when |D| = 1 mod 8, and the
        // sieve counts the forms of D besides, as (2a, 2b, 2c); from 2^19 on,
        // where the pool starts estimating, the estimate of the sum over the
        // proper forms agrees to 25 per cent either way
        let mut squarefree = vec![true; 1 << 18];
        for p in dashu_ntheory::primes_up_to(512) {
            let p2 = p as usize * p as usize;
            for m in squarefree.iter_mut().skip(p2).step_by(p2) {
                *m = false;
            }
        }
        let (mut least, mut most, mut checked) = (f64::MAX, 0.0f64, 0);
        for d in (23u64..(1 << 18) - 100).step_by(2).filter(|d| d % 4 == 3 && squarefree[*d as usize]) {
            let (h1, all) = (h[d as usize], h[4 * d as usize] - h[d as usize]);
            assert_eq!(all, if d % 8 == 3 { 3 * h1 } else { h1 }, "D = -{d}");
            if !(20..=400).contains(&h1) || 4 * d < 1 << 19 {
                continue;
            }
            // the forms of D come as imprimitive forms (2a, 2b, 2c) of 4D
            let exact = (lgh[4 * d as usize] - lgh[d as usize] / 2.0) as f64;
            let ratio = exact / estimated_lgh(4 * d, all as u32);
            least = least.min(ratio);
            most = most.max(ratio);
            checked += 1;
        }
        assert!(checked > 1000);
        assert!((0.75..=1.25).contains(&least) && (0.75..=1.25).contains(&most), "{least:.3} to {most:.3}");
    }

    #[test]
    fn the_price_of_a_kummer_descent() {
        // n = +-1 (mod p), read from the residue modulo p^2: the only
        // residues the data serve
        for (p, residue) in [(5usize, 6u64), (5, 1), (5, 4), (5, 24), (13, 14), (13, 168), (13, 12)] {
            assert!(served(p, residue), "n = {residue} mod {}", p * p);
        }
        for (p, residue) in [(5usize, 2u64), (5, 22), (13, 11), (13, 0)] {
            assert!(!served(p, residue), "n = {residue} mod {}", p * p);
        }
        // the field by n = +-1 (mod p), the discrete logarithm by p^2
        // dividing n -/+ 1; the same at every degree
        for p in [5usize, 7, 11, 13] {
            let p2 = (p * p) as u64;
            assert_eq!(kummer_root(p, 4096, 1 + p as u64), ROOT_IN_F);
            assert_eq!(kummer_root(p, 4096, 1), ROOT_IN_F_TWICE);
            assert_eq!(kummer_root(p, 4096, (p - 1) as u64), between(&ROOT_IN_F2, 4096.0));
            assert_eq!(kummer_root(p, 4096, p2 - 1), between(&ROOT_IN_F2_TWICE, 4096.0));
        }
        // the prices measured at 4096 bits, to a quarter: 37 ms in F_n and
        // 91 ms by the logarithm (0.14 to 0.25 of a scalar multiplication
        // from 1024 to 16384 bits in F_n), 0.25 s in F_(n^2)
        let at = scalar_multiplication(4096);
        assert!((ROOT_IN_F * at / 0.037 - 1.0).abs() < 0.25 && (ROOT_IN_F_TWICE * at / 0.091 - 1.0).abs() < 0.25);
        assert!((between(&ROOT_IN_F2, 4096.0) * at / 0.252 - 1.0).abs() < 0.2);
        // the descent in F_(n^2) by the logarithm against the powers of a
        // degree-5 polynomial: the data at 8192 bits, the polynomial at 16384
        assert!(kummer_root(5, 8192, 24) < root_finding(5, 8192) && kummer_root(5, 16_384, 24) > root_finding(5, 16_384));
        assert!((spared(5, 8192, 24) - (root_finding(5, 8192) - kummer_root(5, 8192, 24))).abs() < 1e-12);
        assert_eq!(spared(5, 16_384, 24), 0.0);
        // a level the data serve costs the less of the two; the powers
        // without the data, unserved, below KUMMER_BITS, or at the bottom
        let (residues, powers) = ([24, 2, 2, 2], root_finding(5, 4096));
        assert!((level_cost(5, 4096, Some(&residues), true) - (powers - spared(5, 4096, 24))).abs() < 1e-12);
        assert_eq!(level_cost(5, 4096, Some(&residues), false), powers);
        assert_eq!(level_cost(5, 4096, Some(&POWERING), true), powers);
        assert_eq!(level_cost(5, 4096, None, true), powers);
        assert_eq!(level_cost(5, KUMMER_BITS - 1, Some(&residues), true), root_finding(5, KUMMER_BITS - 1));
        assert!((levels(25, 4096, Some(&residues), true) - (root_finding(5, 4096) + powers - spared(5, 4096, 24))).abs() < 1e-12);
        // what a tower spares: h = 25 its one level of degree 5 for n = -1 (mod 25), h = 50 its two
        assert!((kummer_spared(25, 4096, &[24, 2, 2, 2]) - spared(5, 4096, 24)).abs() < 1e-12);
        assert!((kummer_spared(50, 4096, &[24, 2, 2, 2]) - 2.0 * spared(5, 4096, 24)).abs() < 1e-12);
        assert!((kummer_spared(25, 4096, &[4, 2, 2, 2]) - spared(5, 4096, 4)).abs() < 1e-12);
    }

    #[test]
    fn the_kummer_data_pay_for_themselves() {
        // The numerators at the degree 11 are much taller than the class
        // polynomial: 7819 bits where 4500 do for the polynomials of
        // -990120 (h = 352 = 2^5 . 11), 14.5 s of numerics where 1.3 s do.
        // The descent spares 9 scalar multiplications (2.7 s at 4096 bits):
        // the data do not pay for themselves in one step.
        let d = Disc::describe(-990120);
        assert_eq!((d.h, use_weber(d.d, false), d.tower_precision), (352, true, [4500, 4500]));
        assert_eq!(crate::classpoly::kummer_precision(-990120, 352, 4500, true), 7819);
        // n = 1 (mod 121): in F_n, by a discrete logarithm
        assert_eq!(kummer_spared(352, 4096, &[2, 2, 1, 2]), spared(11, 4096, 1));
        assert!(!kummer_wanted(&d, false, 3000, &[2, 2, 1, 2], false));
        assert!(!kummer_wanted(&d, false, 4096, &[2, 2, 1, 2], false));
        // at the degree 13 (h = 312 = 2^3 . 3 . 13) they did while the powers
        // were dashu-poly's, sparing 49.7 scalar multiplications: 4.9 s of
        // numerics more, against 1.9 of them (the descent in F_(n^2), n = 12
        // mod 169: 0.6 s at 4096 bits), no more
        let d = Disc::describe(-3690520);
        assert_eq!((d.h, crate::classpoly::kummer_precision(-3690520, 312, 2398, true)), (312, 5250));
        assert_eq!(kummer_spared(312, 4096, &[2, 2, 2, 12]), spared(13, 4096, 12));
        assert!(!kummer_wanted(&d, false, 3000, &[2, 2, 2, 12], false));
        assert!(!kummer_wanted(&d, false, 4096, &[2, 2, 2, 12], false));
        // nor by the logarithm, at twice the price
        assert!(!kummer_wanted(&d, false, 4096, &KUMMER_MINUS_TWICE, false));
        // at the degree 7 (h = 336 = 2^4 . 3 . 7): 1.9 s more of numerics
        // against 5.6 scalar multiplications of roots: 0.7 s at 3000 bits,
        // 1.7 s at 4096 bits
        let d = Disc::describe(-1996332);
        assert_eq!(d.h, 336);
        assert!(!kummer_wanted(&d, false, 3000, &[2, 1, 2, 2], false));
        assert!(!kummer_wanted(&d, false, 4096, &[2, 1, 2, 2], false));
        // a small tower pays at the degree 13: h = 26 = 2 . 13, in F_n or in
        // F_(n^2), p^2 dividing n + 1 or not
        let d = Disc::describe(-1256);
        assert_eq!((d.h, use_weber(d.d, false)), (26, true));
        assert!(kummer_wanted(&d, false, 3000, &[2, 2, 2, 12], false));
        assert!(kummer_wanted(&d, false, 4096, &[2, 2, 2, 12], false));
        assert!(kummer_wanted(&d, false, 3000, &KUMMER_MINUS_TWICE, false));
        assert!(kummer_wanted(&d, false, 16_384, &KUMMER_MINUS_TWICE, false));
        // the residues decide: n = 3 (mod 7) has the powers whatever the cost
        assert!(!kummer_wanted(&d, false, 8192, &[2, 3, 2, 2], false));
        // without the Weber invariant, only a small class number has the data
        let d = Disc::describe(-284359);
        assert_eq!((d.h, use_weber(d.d, false)), (336, false));
        assert!(!kummer_wanted(&d, false, 4096, &KUMMER, false));
        // the small towers: the level of degree 5 of h = 10, the tower of D = -143 with j
        let d = Disc::describe(-143);
        assert_eq!((d.h, use_tower(&d, false)), (10, Some(-143)));
        assert!(kummer_wanted(&d, false, KUMMER_BITS, &KUMMER, false) && kummer_wanted(&d, false, KUMMER_BITS, &KUMMER, true));
        // h = 5 (D = -47): the class polynomial is the bottom of the tower,
        // of degree 5; no level carries the data
        let d = Disc::describe(-47);
        assert!(!kummer_wanted(&d, false, KUMMER_BITS, &KUMMER, false));
    }

    #[test]
    fn costs() {
        // h = 1: only the twists, and the characters predict those of -3 and -4
        assert_eq!(cost(&Disc::describe(-7), false, 4096, None, None), 1.5);
        assert_eq!(cost(&Disc::describe(-3), false, 4096, None, None), 1.0);
        assert_eq!(cost(&Disc::describe(-4), false, 4096, None, None), 1.0);
        let at = |bits: usize| scalar_multiplication(bits);
        let average = |h: u32, twists: f64| skeleton(h, 0, twists, 4096, None, false);

        // D = -47, h = 5: a tower of one level of degree 5.  With v odd it is
        // the tower of D with j; with v even that of 4D = -188, which has the
        // same class number (47 = 7 mod 8), with Weber's function.
        let d = Disc::describe(-47);
        assert_eq!((d.h, d.g, d.o), (5, 1, 5));
        let (with_j, with_weber) = (cost(&d, false, 4096, None, None), cost(&d, true, 4096, None, None));
        assert_eq!(use_tower(&d, false), Some(-47));
        assert_eq!(use_tower(&d, true), Some(-188));
        assert_eq!(Disc::describe(-188).h, 5);
        assert!((with_j - average(5, 1.5) - numerics(&d, false, None)).abs() < 1e-9);
        assert!((with_weber - average(5, 1.5) - numerics(&d, true, None)).abs() < 1e-9);
        // the numerics of these small towers are nothing against a step (the
        // Weber values cost twice the j values at 100 bits)
        assert!((with_j - with_weber).abs() < 0.01);
        // the numerics weigh more at 1000 bits, and nothing once cached
        assert!(cost(&d, false, 1000, None, None) > with_j);
        assert!((cost(&d, false, 1000, Some(false), None) - skeleton(5, 0, 1.5, 1000, None, false)).abs() < 1e-12);
        // The class polynomial is the bottom of the tower, of degree 5: no
        // level carries Kummer data, and the root is by the powers whatever
        // n is, small as the numerators of the data would be (345 bits for 208).
        assert_eq!((d.tower_precision[0], crate::classpoly::kummer_precision(-47, 5, d.tower_precision[0] as usize, false)), (208, 345));
        assert!(!kummer_wanted(&d, false, 4096, &KUMMER, false));
        assert_eq!(cost(&d, false, 4096, None, Some(&KUMMER)), with_j);
        assert!(tower_numerics(-47, 5, 3000.0, false, true) > tower_numerics(-47, 5, 3000.0, false, false));
        assert!((cost(&d, false, 4096, Some(true), Some(&KUMMER)) - skeleton(5, 0, 1.5, 4096, Some(&KUMMER), true)).abs() < 1e-12);
        // h = 25: the bottom polynomial of degree 5 by its powers, the level
        // of degree 5 by the Kummer data for n = 1 (mod 25)
        let d25 = Disc::describe(-479);
        assert_eq!(d25.h, 25);
        assert!(!kummer_wanted(&d25, false, 4096, &POWERING, false) && kummer_wanted(&d25, false, 4096, &KUMMER_TWICE, false));
        assert!((kummer_spared(25, 4096, &KUMMER_TWICE) - spared(5, 4096, 1)).abs() < 1e-12);
        assert!((cost(&d25, false, 4096, None, Some(&KUMMER_TWICE)) - (skeleton(25, 0, 1.5, 4096, Some(&KUMMER_TWICE), true) + numerics(&d25, false, Some(&KUMMER_TWICE)))).abs() < 1e-9);

        // Odd D with v even and D = 1 (mod 8): the tower of 4D carries no
        // Kummer data, the tower of D itself does; a step that could use
        // them takes the tower of D ([`step_tower`]), the class field being
        // the same: h(4D) = h(D) = 10 for D = -143.
        let d = Disc::describe(-143);
        assert_eq!(Disc::describe(-572).h, 10);
        assert_eq!(use_tower(&d, true), Some(-572));
        assert_eq!(step_tower(&d, true, 4096, Some(&KUMMER)), Some(-143));
        assert_eq!(step_tower(&d, true, 4096, Some(&POWERING)), Some(-572));
        assert_eq!(step_tower(&d, true, KUMMER_BITS - 1, Some(&KUMMER)), Some(-572));
        assert_eq!(step_tower(&d, false, 4096, Some(&KUMMER)), Some(-143));
        // only for D = 1 (mod 8), and only while j is admitted (h <= 48):
        // beyond, the tower of 4D is taken without the data, and priced so
        let d = Disc::describe(-41683);
        assert_eq!((d.h, step_tower(&d, true, 4096, Some(&[2, 2, 2, 12]))), (26, Some(-166732)));
        let d = Disc::describe(-44367);
        assert_eq!((d.h, step_tower(&d, true, 4096, Some(&KUMMER))), (100, Some(-177468)));
        assert!(!kummer_wanted(&d, true, 4096, &KUMMER, false));
        let with_data = cost(&d, true, 4096, None, Some(&KUMMER));
        assert!((with_data - skeleton(100, 0, 1.5, 4096, None, false) - numerics(&d, true, None)).abs() < 1e-9);
        // the price follows the tower: the numerics of j at the precision
        // of the data, and the level by a p-th root
        let d = Disc::describe(-143);
        let through = cost(&d, true, 4096, None, Some(&KUMMER));
        let data = kummer_wanted(&d, true, 4096, &KUMMER, false);
        assert!((through - skeleton(10, 0, 1.5, 4096, Some(&KUMMER), data) - numerics(&d, true, Some(&KUMMER))).abs() < 1e-9);
        assert!(through < cost(&d, true, 4096, None, Some(&POWERING)));

        // a Weber tower of h = 20 = 2^2 . 5: two levels of degree 2 and one of
        // degree 5, a Kummer descent for n = -1 (mod 5)
        let d = Disc { h: 20, g: 3, o: 5, ..Disc::describe(-40) };
        assert!(use_weber(d.d, false));
        assert!((cost(&d, false, 4096, None, None) - (average(20, 1.5) + numerics(&d, false, None))).abs() < 1e-12);
        let minus = KUMMER_MINUS;
        let data = kummer_wanted(&d, false, 4096, &minus, false);
        assert!(data);
        assert!((cost(&d, false, 4096, None, Some(&minus)) - (skeleton(20, 0, 1.5, 4096, Some(&minus), data) + numerics(&d, false, Some(&minus)))).abs() < 1e-12);
        // the tower without the data in the cache: they are added when the
        // numerics with them cost less than the roots they spare
        let again = kummer_wanted(&d, false, 4096, &minus, true);
        assert!(again);
        let data_bits = crate::classpoly::kummer_precision(d.d, 20, d.tower_precision[0] as usize, true);
        let with = tower_numerics(d.d, 20, data_bits as f64, true, true) / at(4096);
        assert!((cost(&d, false, 4096, Some(false), Some(&minus)) - (skeleton(20, 0, 1.5, 4096, Some(&minus), again) + if again { with } else { 0.0 })).abs() < 1e-12);
        assert!((cost(&d, false, 4096, Some(true), Some(&minus)) - skeleton(20, 0, 1.5, 4096, Some(&minus), true)).abs() < 1e-12);
        // the prices measured for the two degrees, the line between them at
        // the degree 11; dashu-poly's below the size of the products
        assert!((root_finding(5, 4096) - 4.2).abs() < 1e-9 && (root_finding(23, 4096) - 19.4).abs() < 1e-9);
        assert!((root_finding(11, 4096) - 4.2 - (19.4 - 4.2) / 3.0).abs() < 1e-9);
        // beyond: through the degree 29
        assert!((root_finding(29, 4096) - 19.4 * 1.3).abs() < 1e-9 && (root_finding(85, 4096) - 19.4 * 4.1).abs() < 1e-9);
        assert_eq!(root_finding(5, 100), 7.5);
        assert_eq!(root_finding(3, 16_384), 0.5);

        // odd D with v even: the tower of the order of conductor 2, of three
        // times the class number for |D| = 3 mod 8
        let d = Disc::describe(-59);
        assert_eq!(d.h, 3);
        assert_eq!(Disc::describe(-236).h, 9);
        assert_eq!(use_tower(&d, true), Some(-236));
        assert!((cost(&d, true, 4096, None, None) - (average(9, 1.5) + numerics(&d, true, None))).abs() < 1e-9);
        // with v odd there is no Weber invariant for odd D: the tower of D with j
        assert!((cost(&d, false, 4096, Some(false), None) - average(3, 1.5)).abs() < 1e-12);
        // for |D| = 7 mod 8 the order of conductor 2 has the same class number
        let d = Disc::describe(-23);
        assert_eq!(d.h, 3);
        assert_eq!(use_tower(&d, true), Some(-92));
        assert!((cost(&d, true, 4096, Some(false), None) - average(3, 1.5)).abs() < 1e-12);

        // a class number with a prime factor above 13 is dear: the level of degree 17
        let d = Disc::describe(-383);
        assert_eq!((d.h, d.o), (17, 17));
        assert!((cost(&d, false, 4096, None, None) - (average(17, 1.5) + numerics(&d, false, None))).abs() < 1e-9);
        // 17 is beyond the degrees of the Kummer data: the powers whatever n is
        assert_eq!(cost(&d, false, 4096, None, Some(&KUMMER)), cost(&d, false, 4096, None, None));
        assert_eq!(use_tower(&d, false), Some(-383));
        // with many odd classes and no small class number, no tower either: the
        // numerics of H_D and a root of the genus factor, of degree 85
        let d = Disc { h: 170, g: 2, o: 85, ..d };
        assert_eq!(use_tower(&d, false), None);
        let numerics = hilbert_numerics(d.d, 170, d.hilbert_precision as f64) / at(4096);
        assert!((cost(&d, false, 4096, None, None) - (skeleton(0, 85, 1.5, 4096, None, false) + numerics)).abs() < 1e-9);
        // a single genus: a root of H_D itself
        let d = Disc { g: 1, o: 170, ..d };
        assert!((cost(&d, false, 4096, Some(false), None) - skeleton(0, 170, 1.5, 4096, None, false)).abs() < 1e-9);

        // the numerics grow with the class number and the precision, faster than the trees
        assert!(tower_numerics(-1, 384, 3000.0, true, false) > 5.0 * tower_numerics(-1, 96, 3000.0, true, false));
        assert!(tower_numerics(-1, 384, 9000.0, true, false) > 5.0 * tower_numerics(-1, 384, 3000.0, true, false));
        // At one precision the values of Weber's function cost what the values
        // of j cost; a Weber tower is cheaper by its precision, smaller by
        // the height factor.
        assert!(value(-509096, 2000.0, false) > value(-509096, 2000.0, true));
        let tower = tower_numerics(-1, 64, 2000.0, true, false);
        let values = 64.0 * 1.25 * between(&WEBER_VALUE, 2.0) * 1e-6 + 0.001;
        assert!(tower / values > 1.3 && tower / values < 1.5);
        // the Kummer data make the levels of degree 5 to 13 dearer: h = 390 =
        // 2 . 3 . 5 . 13 has one of 5 and one of 13, h = 400 = 2^4 . 5^2 two
        // of 5, h = 96 = 2^5 . 3 none.  With the data the tower of h = 390
        // costs about five times the plain one, the tower of h = 400 about
        // 2.7 times (measured: 4.6 and 2.5)
        let plain = |h| tower_numerics(-1, h, 3000.0, true, false);
        assert!(tower_numerics(-1, 390, 3000.0, true, true) > 4.0 * plain(390));
        let with = tower_numerics(-1, 400, 3000.0, true, true);
        assert!(with > 2.0 * plain(400) && with < 4.0 * plain(400));
        // the Kummer values of the level of degree 13 outweigh those of the two levels of degree 5
        assert!(tower_numerics(-1, 390, 3000.0, true, true) > with);
        assert_eq!(tower_numerics(-1, 96, 3000.0, true, true), plain(96));
        // the towers and the H_D that were measured for the model, to 25
        // per cent (a fifth of it is the precision the Kummer data need,
        // which [`crate::classpoly::kummer_precision`] estimates)
        for (d, h, prec, weber, kummer, time) in [
            (-1996332, 336, 2982.0, true, false, 0.806),
            (-1996332, 336, 3596.0, true, true, 2.68),
            (-236040, 176, 2103.0, true, false, 0.238),
            (-236040, 176, 3806.0, true, true, 1.67),
            (-3690520, 312, 2398.0, true, false, 0.466),
            (-3690520, 312, 5250.0, true, true, 5.38),
            (-990120, 352, 4500.0, true, false, 1.34),
            (-990120, 352, 7819.0, true, true, 14.46),
            (-284359, 336, 29_662.0, false, false, 46.7),
        ] {
            let model = tower_numerics(d, h, prec, weber, kummer);
            assert!((model / time - 1.0).abs() < 0.25, "D = {d}, {prec} bits: {model:.3} s for {time} s");
        }
        for (d, h, prec, time) in [(-30488, 100, 4423.0, 0.224), (-91544, 230, 10_533.0, 3.58), (-509096, 500, 26_196.0, 54.9)] {
            let model = hilbert_numerics(d, h, prec);
            assert!((model / time - 1.0).abs() < 0.2, "H_{d}: {model:.3} s for {time} s");
        }
        assert!((at(1024) - 0.0062).abs() < 1e-12 && (at(4096) / at(1024) - 4.0f64.powf(2.7)).abs() < 1e-9);
    }

    #[test]
    fn when_there_is_a_tower() {
        // the tower needs h >= 2 and Weber or a small class number
        let d = Disc { d: -23, h: 3, g: 1, o: 3, q0: -23, fac: vec![7], cost: 0.0, tower_precision: [0; 2], hilbert_precision: 0 };
        assert_eq!(use_tower(&d, false), Some(-23));
        assert_eq!(use_tower(&Disc { h: 1, ..d.clone() }, false), None);
        assert_eq!(use_tower(&Disc { h: 100, ..d }, false), None);
        // odd D with v even: the tower is built on 4D
        let d = Disc { d: -7, h: 1, g: 1, o: 1, q0: -7, fac: vec![2], cost: 0.0, tower_precision: [0; 2], hilbert_precision: 0 };
        assert!(!use_weber(-7, false) && use_weber(-7, true));
        let e = Disc { h: 4, ..d };
        assert_eq!(use_tower(&e, true), Some(-28));
        assert_eq!(use_tower(&e, false), Some(-7));
        assert!(!use_weber(-32, true) && !use_weber(-16, true) && use_weber(-8, false));
    }
}



