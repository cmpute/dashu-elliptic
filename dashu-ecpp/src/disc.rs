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

use crate::params::DISC_MAXFAC;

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
        let h = crate::qfb::reduced_forms(d).len() as u32;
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
        let lgh = |disc: i64| crate::qfb::reduced_forms(disc).iter().map(|form| 1.0 / form.a as f64).sum();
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

/// The cost of a complex multiplication of balls at `prec` bits, in
/// microseconds.
fn ball_mul(prec: f64) -> f64 {
    (15.6 * (prec / 10_000.0).powf(1.33)).max(1.4)
}

/// The cost of `CBall::exp_pi_i` at `prec` bits, in microseconds.
fn ball_exp(prec: f64) -> f64 {
    if prec < 3000.0 {
        398.0 * (prec / 3000.0).powf(1.3)
    } else {
        6500.0 * (prec / 10_000.0).powf(2.4)
    }
}

/// The time of the numerics of the class field tower of class number `h`
/// at `prec` bits, in seconds: the h values, an exponential and 60
/// multiplications each (150 with j, for the theta series), and the Hecke
/// trees, (1 + 2p) (h' / p)^2 / 2 multiplications at a level of degree p
/// above h' classes.  Measured on towers of 12 to 512 classes, to a factor
/// of 2.
fn tower_numerics(h: u32, prec: f64, weber: bool) -> f64 {
    let (mul, exp) = (ball_mul(prec), ball_exp(prec));
    let values = h as f64 * (exp + if weber { 60.0 } else { 150.0 } * mul);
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
        tree += (1.0 + 2.0 * p as f64) * (classes / p as f64).powi(2) / 2.0;
        classes /= p as f64;
    }
    (values + 5.0 * tree * mul) * 1e-6 + 0.001
}

/// The time of the numerics of H_D, of degree h, at `prec` bits, in
/// seconds: the h values of j and the product of the factors.
fn hilbert_numerics(h: u32, prec: f64) -> f64 {
    let (mul, exp) = (ball_mul(prec), ball_exp(prec));
    (h as f64 * (exp + 150.0 * mul) + 1.6 * (h as f64).powi(2) * mul) * 1e-6 + 0.001
}

/// A root of a polynomial of degree `degree` that splits completely, in
/// units of one scalar multiplication: by radicals up to degree 4, by powers
/// above (`dashu-poly` multiplies and reduces degree-p polynomials with
/// p^2 multiplications).
fn root_finding(degree: u32) -> f64 {
    match degree {
        1 => 0.0,
        2 => 0.1,
        3 => 0.5,
        4 => 0.7,
        p => 0.3 * (p as f64).powi(2),
    }
}

/// Estimated cost of realising a step with D, in units of one scalar
/// multiplication on the curve at the size of the number: the twists, the
/// class polynomial numerics, and the root findings of the descent, each
/// level of a class field tower being one.  The constants are measured on
/// this implementation (a release build on one core of a Xeon Gold 6462C),
/// see [`scalar_multiplication`], [`tower_numerics`] and [`root_finding`].
///
/// There is no descent by Kummer theory, which in FLINT makes a level of
/// prime degree p a single p-th root when n = +-1 (mod p); and the tower is
/// always tried first, so its price is not capped by that of the genus
/// factor, as FLINT's is.  `cached` says that the class polynomial
/// numerics of D are already in the cache.
pub fn cost(d: &Disc, veven: bool, bits: usize, cached: bool) -> f64 {
    // the twists are tried in turn: 6 for D = -3, 4 for D = -4, 2 else; a
    // full scalar multiplication each, the last one in half of the cases
    let mut cost = match d.d {
        -3 => 1.0 + 3.5,
        -4 => 1.0 + 2.5,
        _ => 1.5,
    };
    if d.h == 1 {
        return cost;
    }
    let weber = use_weber(d.d, veven);
    let numerics = if let Some(tower) = use_tower(d, veven) {
        // The class field tower.  Odd D with v even goes through the order
        // of conductor 2, of discriminant 4D: three times the class number
        // for |D| = 3 mod 8; the same for |D| = 1 mod 8.
        let mut h = if tower == 4 * d.d { d.h4() } else { d.h };
        let tower = tower_numerics(h, d.tower_precision[usize::from(veven)] as f64, weber);
        let mut p: u32 = 2;
        while h > 1 {
            while h % p == 0 {
                h /= p;
                cost += root_finding(p);
            }
            p += 1;
        }
        tower
    } else {
        // No tower (j and h > 48): a root of the factor of H_D over the
        // genus field, of degree o, else of H_D itself.  Both need the
        // numerics of H_D.
        cost += root_finding(if d.g >= 2 { d.o } else { d.h });
        hilbert_numerics(d.h, d.hilbert_precision as f64)
    };
    if cached {
        cost
    } else {
        cost + numerics / scalar_multiplication(bits)
    }
}

/// The optimistic estimate (v even, numerics not cached, 4000 bits) used to
/// order and admit the pool.
pub fn pool_cost(d: &Disc) -> f64 {
    cost(d, true, 4000, false)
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
/// come besides the h(4d) proper ones.
///
/// Class numbers are obtained by counting the reduced forms (a, b, c) of
/// discriminant b^2 - 4ac = -d, i.e. |b| <= a <= c with b >= 0 when |b| = a
/// or a = c, in one pass over all (a, b, c): for fixed (a, b) the
/// discriminants 4ac - b^2, c >= a, form an arithmetic progression with
/// step 4a.  The range of d is processed in chunks that fit in the cache, as
/// in Enge's CM library.  (Enumerating the forms of every discriminant of
/// the pool instead takes minutes: `reduced_forms` walks all a up to
/// sqrt(|D|/3).)
pub fn class_data(dmax: u64) -> (Vec<u16>, Vec<f32>) {
    let mut sieve = vec![Classes { h: 0, lgh: 0.0 }; dmax as usize + 1];
    let amax = ((dmax as f64 / 3.0).sqrt() as u64) + 1;
    const CHUNK: u64 = 1 << 16;
    let mut lo = 0u64;
    while lo <= dmax {
        let hi = (lo + CHUNK).min(dmax + 1);
        let chunk = &mut sieve[lo as usize..hi as usize];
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
                    slot.h += 1;
                    slot.lgh += inv;
                    d += step;
                }
            }
            // 0 < b < a: c = a once, c > a twice (b and -b)
            for b in 1..a {
                let d0 = aa - b * b;
                if d0 >= hi {
                    continue;
                }
                let mut d = d0;
                if d0 >= lo {
                    let slot = &mut chunk[(d0 - lo) as usize];
                    slot.h += 1;
                    slot.lgh += inv;
                    d += step;
                } else {
                    d += step * (lo - d0).div_ceil(step);
                }
                while d < hi {
                    let slot = &mut chunk[(d - lo) as usize];
                    slot.h += 2;
                    slot.lgh += inv + inv;
                    d += step;
                }
            }
        }
        lo = hi;
    }
    let h = sieve.iter().map(|slot| slot.h).collect();
    let lgh = sieve.iter().map(|slot| slot.lgh).collect();
    (h, lgh)
}

/// The pool: the fundamental discriminants D, -dmax <= D < 0, whose odd
/// prime factors are among `primes` (odd, increasing), with class number at
/// most `hmax` and odd part at most `omax`, or else with a cheap realisation
/// (cost below `costmax`); sorted by number of twists (D = -3, -4 first),
/// then odd part, then cost, then |D|.
pub fn table(primes: &[u64], dmax: u64, hmax: u32, omax: u32, costmax: f64) -> Vec<Disc> {
    let (h, lgh) = class_data(dmax);
    let lgh = |abs_d: u64| lgh[abs_d as usize] as f64;

    // rem[d] = d with the 2's and the primes of the set divided out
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

    let mut table = Vec::new();
    for abs_d in 3..=dmax {
        let hd = h[abs_d as usize];
        if hd == 0 || hd as u32 > hmax || rem[abs_d as usize] != 1 {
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
        let primes = crate::nt::sieve::primes_up_to(100);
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

    /// The cost without its numerics: the twists and the root findings of
    /// the levels of `h` (`degree` 0), or of one root of degree `degree`.
    fn skeleton(h: u32, degree: u32, twists: f64) -> f64 {
        let mut cost = twists;
        let mut p = 2;
        let mut rest = h;
        while rest > 1 {
            while rest % p == 0 {
                rest /= p;
                cost += root_finding(p);
            }
            p += 1;
        }
        cost + root_finding(degree)
    }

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
        let odd = crate::nt::sieve::primes_up_to(500).into_iter().skip(1).map(u64::from).collect::<Vec<_>>();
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
        let sum = |disc: i64| crate::qfb::reduced_forms(disc).iter().map(|form| 1.0 / form.a as f64).sum::<f64>();
        for (d, classes) in pari().into_iter().chain([(-1003, 0), (-509_096, 0)]) {
            let (count, all) = (h[d.unsigned_abs() as usize], lgh[d.unsigned_abs() as usize] as f64);
            // a fundamental discriminant has no imprimitive forms
            assert_eq!(count as usize, crate::qfb::reduced_forms(d).len(), "D = {d}");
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
        for p in crate::nt::sieve::primes_up_to(512) {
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
    fn costs() {
        // h = 1: only the twists
        assert_eq!(cost(&Disc::describe(-7), false, 4096, false), 1.5);
        assert_eq!(cost(&Disc::describe(-3), false, 4096, false), 4.5);
        assert_eq!(cost(&Disc::describe(-4), false, 4096, false), 3.5);
        let at = |bits: usize| scalar_multiplication(bits);

        // D = -47, h = 5: a tower of one level of degree 5.  With v odd it is
        // the tower of D with j; with v even that of 4D = -188, which has the
        // same class number (47 = 7 mod 8), with Weber's function.
        let d = Disc::describe(-47);
        assert_eq!((d.h, d.g, d.o), (5, 1, 5));
        let (with_j, with_weber) = (cost(&d, false, 4096, false), cost(&d, true, 4096, false));
        assert_eq!(use_tower(&d, false), Some(-47));
        assert_eq!(use_tower(&d, true), Some(-188));
        assert_eq!(Disc::describe(-188).h, 5);
        let numerics = tower_numerics(5, d.tower_precision[0] as f64, false) / at(4096);
        assert!((with_j - skeleton(5, 0, 1.5) - numerics).abs() < 1e-9);
        let numerics = tower_numerics(5, d.tower_precision[1] as f64, true) / at(4096);
        assert!((with_weber - skeleton(5, 0, 1.5) - numerics).abs() < 1e-9);
        assert!(with_weber < with_j);
        // the numerics weigh more at 1000 bits, and nothing once cached
        assert!(cost(&d, false, 1000, false) > with_j);
        assert!((cost(&d, false, 1000, true) - skeleton(5, 0, 1.5)).abs() < 1e-12);

        // a Weber tower of h = 20 = 2^2 . 5: two levels of degree 2 and one of
        // degree 5, a polynomial powering whatever n is (there is no Kummer
        // descent)
        let d = Disc { h: 20, g: 3, o: 5, ..Disc::describe(-40) };
        assert!(use_weber(d.d, false));
        let numerics = tower_numerics(20, d.tower_precision[1] as f64, true) / at(4096);
        assert!((cost(&d, false, 4096, false) - (skeleton(20, 0, 1.5) + numerics)).abs() < 1e-12);
        assert!((cost(&d, false, 4096, true) - skeleton(20, 0, 1.5)).abs() < 1e-12);
        assert_eq!(root_finding(5), 7.5);

        // odd D with v even: the tower of the order of conductor 2, of three
        // times the class number for |D| = 3 mod 8
        let d = Disc::describe(-59);
        assert_eq!(d.h, 3);
        assert_eq!(Disc::describe(-236).h, 9);
        assert_eq!(use_tower(&d, true), Some(-236));
        let numerics = tower_numerics(9, d.tower_precision[1] as f64, true) / at(4096);
        assert!((cost(&d, true, 4096, false) - (skeleton(9, 0, 1.5) + numerics)).abs() < 1e-9);
        // with v odd there is no Weber invariant for odd D: the tower of D with j
        assert!((cost(&d, false, 4096, true) - skeleton(3, 0, 1.5)).abs() < 1e-12);
        // for |D| = 7 mod 8 the order of conductor 2 has the same class number
        let d = Disc::describe(-23);
        assert_eq!(d.h, 3);
        assert_eq!(use_tower(&d, true), Some(-92));
        assert!((cost(&d, true, 4096, true) - skeleton(3, 0, 1.5)).abs() < 1e-12);

        // a class number with a prime factor above 13 is dear: the level of degree 17
        let d = Disc::describe(-383);
        assert_eq!((d.h, d.o), (17, 17));
        let numerics = tower_numerics(17, d.tower_precision[0] as f64, false) / at(4096);
        assert!((cost(&d, false, 4096, false) - (skeleton(17, 0, 1.5) + numerics)).abs() < 1e-9);
        assert_eq!(use_tower(&d, false), Some(-383));
        // with many odd classes and no small class number, no tower either: the
        // numerics of H_D and a root of the genus factor, of degree 85
        let d = Disc { h: 170, g: 2, o: 85, ..d };
        assert_eq!(use_tower(&d, false), None);
        let numerics = hilbert_numerics(170, d.hilbert_precision as f64) / at(4096);
        assert!((cost(&d, false, 4096, false) - (skeleton(0, 85, 1.5) + numerics)).abs() < 1e-9);
        // a single genus: a root of H_D itself
        let d = Disc { g: 1, o: 170, ..d };
        assert!((cost(&d, false, 4096, true) - skeleton(0, 170, 1.5)).abs() < 1e-9);

        // the numerics grow with the class number and the precision, faster than the trees
        assert!(tower_numerics(384, 3000.0, true) > 8.0 * tower_numerics(96, 3000.0, true));
        assert!(tower_numerics(384, 9000.0, true) > 5.0 * tower_numerics(384, 3000.0, true));
        assert!(tower_numerics(64, 2000.0, false) > tower_numerics(64, 2000.0, true));
        assert!(hilbert_numerics(500, 26_000.0) > 10.0 * hilbert_numerics(230, 11_000.0));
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



