//! The number theory of one ECPP step, shared by the `ecpp_*` examples:
//! the curve of a Heegner discriminant, Cornacchia's algorithm, and the
//! candidates a number gives.

// every example uses another part of it
#![allow(dead_code)]

use std::str::FromStr;

use dashu_base::math::SquareRoot;
use dashu_int::ops::{BitTest, DivRem};
use dashu_monty_cuda::{host, UBig};

pub fn env(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .map(|v| v.parse().expect(name))
        .unwrap_or(default)
}

/// |D| and −j(D) in decimal, for the discriminants D ≡ 3 (mod 4) of class
/// number 1 (the Heegner numbers).
pub const DISCRIMINANTS: [(u64, &str); 6] = [
    (7, "3375"),
    (11, "32768"),
    (19, "884736"),
    (43, "884736000"),
    (67, "147197952000"),
    (163, "262537412640768000"),
];

/// splitmix64, so that the run can be repeated.
pub struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A random number of `bits` bits with the top and bottom bits set.
    pub fn odd(&mut self, bits: usize) -> UBig {
        let mut n = UBig::from(0u8);
        for i in 0..bits.div_ceil(64) {
            n |= UBig::from(self.next()) << (64 * i);
        }
        // the top word may hold more bits than asked for
        n &= (UBig::from(1u8) << bits) - UBig::from(1u8);
        n.set_bit(bits - 1);
        n.set_bit(0);
        n
    }

    pub fn prime(&mut self, bits: usize) -> UBig {
        loop {
            let n = self.odd(bits);
            if host::is_probable_prime(&n) {
                return n;
            }
        }
    }

    pub fn below(&mut self, n: &UBig) -> UBig {
        loop {
            let x = self.odd(n.bit_len());
            if &x < n {
                return x;
            }
        }
    }
}

// ---- the number theory of the step ----------------------------------------

/// A square root of a mod the odd prime p, when a is a square there
/// (Tonelli–Shanks).
pub fn sqrt_mod(a: &UBig, p: &UBig) -> Option<UBig> {
    let one = UBig::ONE;
    if a.is_zero() {
        return Some(a.clone());
    }
    let minus_one = p - &one;
    if host::pow_mod(a, &(&minus_one >> 1), p) != one {
        return None;
    }
    // p − 1 = q · 2^s
    let (mut q, mut s) = (minus_one.clone(), 0usize);
    while !q.bit(0) {
        q >>= 1;
        s += 1;
    }
    // a quadratic non-residue
    let mut z = UBig::from(2u8);
    while host::pow_mod(&z, &(&minus_one >> 1), p) != minus_one {
        z += &one;
    }
    let (mut m, mut c) = (s, host::pow_mod(&z, &q, p));
    let mut t = host::pow_mod(a, &q, p);
    let half = &q + &one;
    let mut r = host::pow_mod(a, &(half >> 1), p);
    while t != one {
        // the least i > 0 with t^(2^i) = 1
        let (mut i, mut t2) = (0usize, t.clone());
        while t2 != one {
            t2 = &t2 * &t2 % p;
            i += 1;
        }
        let mut b = c;
        for _ in 0..m - i - 1 {
            b = &b * &b % p;
        }
        m = i;
        c = &b * &b % p;
        t = &t * &c % p;
        r = &r * &b % p;
    }
    Some(r)
}

/// The trace of a curve with complex multiplication by the order of
/// discriminant −d over the field of p primes, when (−d/p) = 1: a t with
/// t² − 4p = −d·B² for some B, so |t| ≤ 2√p.  The sign is not fixed here.
///
/// Cornacchia's algorithm as a lattice reduction.  With r² = −d (mod p),
/// the (x, y) with x ≡ r·y (mod p) make a lattice, and x² + dy² is a
/// multiple of p on it.  A solution has its vector there: 4p = A² + dB²
/// gives the norm 4p (and t = A), p = A² + dB² the norm p (and t = 2A).
/// Gauss reduction leaves a pair b1, b2 for which every vector of norm at
/// most 4p is b1, b2 or b1 ± b2.
pub fn cm_trace(d: &UBig, p: &UBig) -> Option<UBig> {
    use dashu_int::IBig;
    use dashu_int::Sign;
    let r = sqrt_mod(&(p - d % p), p)?;
    let d = IBig::from(d.clone());
    let (mut b1, mut b2) = (
        (IBig::from(p.clone()), IBig::from(0u8)),
        (IBig::from(r), IBig::from(1u8)),
    );
    let norm = |v: &(IBig, IBig)| -> IBig { &v.0 * &v.0 + &d * &v.1 * &v.1 };
    let dot = |a: &(IBig, IBig), b: &(IBig, IBig)| -> IBig { &a.0 * &b.0 + &d * &a.1 * &b.1 };
    let two = IBig::from(2u8);
    loop {
        // b2 -= mu · b1, mu the integer nearest to <b1, b2> / |b1|²
        let (len, d12) = (norm(&b1), dot(&b1, &b2));
        let (mu, rem) = d12.div_rem(&len);
        let far = &rem * &two;
        let mu = if far >= len {
            mu + 1
        } else if -far >= len {
            mu - 1
        } else {
            mu
        };
        b2 = (&b2.0 - &mu * &b1.0, &b2.1 - &mu * &b1.1);
        if norm(&b2) < norm(&b1) {
            std::mem::swap(&mut b1, &mut b2);
        } else {
            break;
        }
    }
    let (p_i, four_p) = (IBig::from(p.clone()), IBig::from(p.clone()) * 4);
    [
        b1.clone(),
        b2.clone(),
        (&b1.0 + &b2.0, &b1.1 + &b2.1),
        (&b1.0 - &b2.0, &b1.1 - &b2.1),
    ]
    .into_iter()
    .find_map(|v| {
        let t = if v.0.sign() == Sign::Negative {
            -&v.0
        } else {
            v.0.clone()
        };
        match norm(&v) {
            n if n == four_p => Some(UBig::try_from(t).expect("positive")),
            n if n == p_i => Some(UBig::try_from(t * &two).expect("positive")),
            _ => None,
        }
    })
}

/// m divided by its powers of the primes below 10⁵: the cofactor and what
/// was taken out.
pub fn strip_small_primes(m: &UBig) -> (UBig, UBig) {
    const LIMIT: u64 = 100_000;
    let mut sieve = vec![true; LIMIT as usize];
    let mut q = m.clone();
    let mut s = UBig::ONE;
    for p in 2..LIMIT {
        if sieve[p as usize] {
            let mut multiple = p * p;
            while multiple < LIMIT {
                sieve[multiple as usize] = false;
                multiple += p;
            }
            let p = UBig::from(p);
            loop {
                let (d, r) = (&q).div_rem(&p);
                if !r.is_zero() {
                    break;
                }
                q = d;
                s = &s * &p;
            }
        }
    }
    (q, s)
}

/// A point of a short Weierstrass curve over F_p in affine coordinates;
/// None is the point at infinity.
pub type Point = Option<(UBig, UBig)>;

pub fn ec_add(p: &Point, q: &Point, a: &UBig, n: &UBig) -> Point {
    let (Some((x1, y1)), Some((x2, y2))) = (p, q) else {
        return if p.is_none() { q.clone() } else { p.clone() };
    };
    let slope = if x1 == x2 {
        if y1 != y2 {
            // P + (−P)
            return None;
        }
        let num = x1 * x1 % n * 3u32 + a;
        let num = &num % n;
        let den = y1 << 1;
        num * host::invert_mod(&den, n)? % n
    } else {
        let num = (y2 + n - y1) % n;
        let den = (x2 + n - x1) % n;
        num * host::invert_mod(&den, n)? % n
    };
    let x3 = &slope * &slope % n;
    let x3 = &x3 + n + n - x1 - x2;
    let x3 = &x3 % n;
    let y3 = &slope * &(x1 + n - &x3) % n;
    let y3 = &y3 + n - y1;
    Some((x3, &y3 % n))
}

pub fn ec_mul(p: &Point, k: &UBig, a: &UBig, n: &UBig) -> Point {
    let mut r: Point = None;
    for i in (0..k.bit_len()).rev() {
        r = ec_add(&r, &r, a, n);
        if k.bit(i) {
            r = ec_add(&r, p, a, n);
        }
    }
    r
}

/// A candidate D with its curve, a point on it, the order m and the
/// scalar s = m / q.
#[derive(Clone)]
pub struct Candidate {
    pub d: u64,
    /// the order is N + 1 − A; else the twist's, N + 1 + A
    pub minus: bool,
    pub a: UBig,
    pub b: UBig,
    pub point: Point,
    pub order: UBig,
    pub s: UBig,
    pub q: UBig,
}

impl Candidate {
    pub fn side(&self) -> &'static str {
        if self.minus {
            "N + 1 − A"
        } else {
            "N + 1 + A"
        }
    }
}

/// The candidates of n: for every D with (−D/N) = 1 and a Cornacchia
/// solution, both signs of A whose order m = q·s has a cofactor q above
/// (N^{1/4} + 1)² that is probably prime.
pub fn candidates_of(n: &UBig, rng: &mut Rng) -> Vec<Candidate> {
    let one = UBig::ONE;
    let root4 = n.sqrt().sqrt();
    let bound = &root4 + &one;
    let bound = &bound * &bound;
    let (c1728, three, two) = (UBig::from(1728u32), UBig::from(3u32), UBig::from(2u32));
    let mut out = Vec::new();
    for &(d, minus_j) in &DISCRIMINANTS {
        let d_big = UBig::from(d);
        // (−D/N) = 1?
        let minus_d = (n - &d_big) % n;
        let half = (n - &one) >> 1;
        if host::pow_mod(&minus_d, &half, n) != one {
            continue;
        }
        let Some(big_a) = cm_trace(&d_big, n) else {
            println!("  D = −{d}: (−D/N) = 1 but no Cornacchia solution");
            continue;
        };
        // the curve with j = j(D): a = −3j(j − 1728), b = −2j(j − 1728)²
        let magnitude = UBig::from_str(minus_j).expect("j(D)") % n;
        let j = n - &magnitude;
        let j1728 = &j + n - &c1728;
        let t = &j * &j1728 % n;
        let two_n = n + n;
        let three_t = &t * &three % n;
        let two_t = &t * &j1728 % n * &two % n;
        let (a, b) = ((&two_n - &three_t) % n, (&two_n - &two_t) % n);
        // a point: x with x³ + ax + b a square
        let mut point: Point = None;
        while point.is_none() {
            let x = rng.below(n);
            let x3 = &x * &x % n * &x % n;
            let w = (x3 + &a * &x % n + &b) % n;
            if let Some(y) = sqrt_mod(&w, n) {
                point = Some((x, y));
            }
        }
        for minus in [true, false] {
            let order = if minus {
                n + &one - &big_a
            } else {
                n + &one + &big_a
            };
            let (q, s) = strip_small_primes(&order);
            if q > bound && host::is_probable_prime(&q) {
                out.push(Candidate {
                    d,
                    minus,
                    a: a.clone(),
                    b: b.clone(),
                    point: point.clone(),
                    order,
                    s,
                    q,
                });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// For an odd prime p with (−d/p) = 1 a trace exists, and the one found
    /// has 4p − t² = d times a square; without the symbol there is none.
    #[test]
    fn cm_traces() {
        let one = UBig::ONE;
        let mut found = 0;
        for p in 3u64..20_000 {
            let p = UBig::from(p);
            if !host::is_probable_prime(&p) {
                continue;
            }
            for &(d, _) in &DISCRIMINANTS {
                let d = UBig::from(d);
                let symbol = host::pow_mod(&(&p - &d % &p), &((&p - &one) >> 1), &p);
                let t = cm_trace(&d, &p);
                if symbol != one {
                    assert!(t.is_none(), "p = {p}, d = {d}: a trace without (−d/p) = 1");
                    continue;
                }
                let t = t.unwrap_or_else(|| panic!("p = {p}, d = {d}: no trace"));
                let rest = &p * 4u32 - &t * &t;
                assert!(rest >= UBig::from(0u8), "p = {p}, d = {d}");
                let rest = &rest % &d;
                assert_eq!(
                    &rest.sqrt() * &rest.sqrt(),
                    rest,
                    "p = {p}, d = {d}, t = {t}"
                );
                found += 1;
            }
        }
        assert!(found > 1000);
    }
}
