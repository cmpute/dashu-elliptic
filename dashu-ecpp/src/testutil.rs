//! Helpers of the tests.

use std::path::Path;

use dashu_base::BitTest as _;

use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_base::Sign;
use dashu_int::{IBig, UBig};

use crate::Rng;

/// A prime represented by the principal form of the discriminant d < 0,
/// which therefore splits completely in its ring class field:
/// n = x^2 + |d| y^2 / 4 for d = 0 (mod 4), n = x^2 + x y + (1 + |d|) y^2 / 4
/// otherwise; the first one with x = `start` or above.
pub(crate) fn splitting_prime(d: i64, y: u64, start: u64) -> UBig {
    let (c, cross) = if d % 4 == 0 { ((-d / 4) as u128, 0) } else { (((1 - d) / 4) as u128, 1) };
    let y = u128::from(y);
    (start..start + 1_000_000)
        .map(|x| {
            let x = u128::from(x);
            UBig::from(x * x + cross * x * y + c * y * y)
        })
        .find(dashu_ntheory::is_probable_prime)
        .expect("a prime of the principal form")
}

/// A prime of exactly `bits` bits represented by the principal form of the
/// discriminant d < 0, n = x^2 + |d| y^2 / 4 or x^2 + x y + (1 + |d|) y^2 / 4,
/// in the class `residue` modulo `modulus`: x runs in a class modulo
/// `modulus`, for y = 1, 2, ... until a prime turns up.
pub(crate) fn splitting_prime_of_size(d: i64, bits: usize, modulus: u64, residue: u64) -> UBig {
    let (c, cross) = if d % 4 == 0 { ((-d / 4) as u64, 0u64) } else { (((1 - d) / 4) as u64, 1) };
    // from there x^2 is between 2^(bits-1) and 2^bits: (3/4 2^(bits/2))^2
    let base = UBig::from(3u8) << (bits / 2 - 2);
    let step = UBig::from(modulus);
    let below = crate::scan::mod_small(&base, modulus);
    for y in 1u64.. {
        let value = |x: &UBig| x * x + UBig::from(cross * y) * x + UBig::from(c * y * y);
        // n(x) = n(x0) (mod modulus) for x = x0 (mod modulus)
        let class = |x: u64| (x * x + cross * y * x + c * y * y) % modulus;
        for x0 in (0..modulus).filter(|&x| class(x) == residue) {
            // the smallest x >= base in the class of x0
            let start = &base + UBig::from((x0 + modulus - below) % modulus);
            let mut x = start;
            for _ in 0..400 {
                let n = value(&x);
                if n.bit_len() == bits && n.bit(0) && dashu_ntheory::is_probable_prime(&n) {
                    assert_eq!(crate::scan::mod_small(&n, modulus), residue);
                    return n;
                }
                x += &step;
            }
        }
    }
    unreachable!()
}

/// The contents of the test data file `name` of `tests/data`, read when the
/// test runs.  `None`, with a note, when the file is not there: the two
/// largest vectors are not in git, and README says how to get them back.
pub(crate) fn data(name: &str) -> Option<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data").join(name);
    match std::fs::read_to_string(&path) {
        Ok(text) => Some(text),
        Err(_) => {
            eprintln!("{} is missing: nothing to compare with (README says how to get it)", path.display());
            None
        }
    }
}

/// f(x) for a polynomial with ascending coefficients modulo the modulus of `ring`.
pub(crate) fn evaluate<'a>(ring: &'a MontgomeryRepr, f: &[Montgomery<'a>], x: &Montgomery<'a>) -> Montgomery<'a> {
    let mut acc = ring.reduce(0u8);
    for c in f.iter().rev() {
        acc = &acc * x + c;
    }
    acc
}
/// The prime discriminants of the fundamental discriminant d, as the scan
/// lists them: the p^* of its odd prime factors, then q0.
pub(crate) fn pstar(d: i64) -> Vec<i64> {
    let mut odd = d.unsigned_abs();
    while odd % 2 == 0 {
        odd /= 2;
    }
    let mut pstar = Vec::new();
    let mut p = 3u64;
    while p * p <= odd {
        while odd % p == 0 {
            pstar.push(if p % 4 == 1 { p as i64 } else { -(p as i64) });
            odd /= p;
        }
        p += 2;
    }
    if odd > 1 {
        pstar.push(if odd % 4 == 1 { odd as i64 } else { -(odd as i64) });
    }
    let q0 = d / pstar.iter().product::<i64>();
    if q0 != 1 {
        pstar.push(q0);
    }
    pstar
}

/// A small step for the tests: a prime n of about 13 bits and the curve
/// (a, b) over F_n, of order m = k q with q its largest prime factor, large
/// enough for the verifier ((q^(1/4) - 1)^4 > n), and with an order distinct
/// from that of its quadratic twist; `square` and `nonsquare` are abscissas
/// whose l = t^3 + a t + b is a square modulo n (the point (t l, l^2) has
/// the order m) and a non-square (the point lies on the twist).
pub(crate) struct SmallStep {
    pub n: u64,
    pub a: u64,
    pub b: u64,
    /// The order m of the curve.
    pub order: u64,
    /// Its largest prime factor q.
    pub q: u64,
    pub square: u64,
    pub nonsquare: u64,
}

pub(crate) fn small_step(rng: &mut Rng) -> SmallStep {
    use crate::cert::{Certificate, Curve, Step};
    use dashu_base::SquareRoot as _;
    use crate::scan::jacobi_u64;

    let primes: Vec<u64> = crate::nt::sieve::primes_up_to(8192).into_iter().filter(|&p| p >= 4099).map(u64::from).collect();
    loop {
        let n = primes[(rng.next_u64() % primes.len() as u64) as usize];
        let a = rng.next_u64() % n;
        let b = rng.next_u64() % n;
        // #E = n + 1 + sum chi(x^3 + a x + b)
        let l = |t: u64| (t * t % n * t + a * t + b) % n;
        let order = (n as i64 + 1 + (0..n).map(|x| jacobi_u64(l(x), n) as i64).sum::<i64>()) as u64;
        // the largest prime factor
        let (mut rest, mut q, mut p) = (order, 1, 2u64);
        while p * p <= rest {
            while rest % p == 0 {
                q = p;
                rest /= p;
            }
            p += 1;
        }
        q = q.max(rest);
        let root = UBig::from(q).sqrt().to_string().parse::<u64>().unwrap();
        if root < 2 || (root - 1).pow(4) <= n || order == n + 1 {
            continue;
        }
        let step = |t: u64| Certificate {
            n: UBig::from(n),
            steps: vec![Step::Ec {
                s: UBig::from(order / q),
                w: IBig::from(n as i64 + 1 - order as i64),
                curve: Curve::Ab { a: IBig::from(a as i64), b: IBig::from(b as i64) },
                t: UBig::from(t),
            }],
            discriminants: Vec::new(),
        };
        // an abscissa with l a square whose point has the order m (not one
        // dividing k), and one with l a non-square whose point has not
        let (mut square, mut nonsquare) = (None, None);
        for t in 0..n {
            match jacobi_u64(l(t), n) {
                1 if square.is_none() && crate::verify::verify(&UBig::from(n), &step(t)).is_ok() => square = Some(t),
                -1 if nonsquare.is_none() && crate::verify::verify(&UBig::from(n), &step(t)).is_err() => nonsquare = Some(t),
                _ => {}
            }
            if square.is_some() && nonsquare.is_some() {
                break;
            }
        }
        if let (Some(square), Some(nonsquare)) = (square, nonsquare) {
            return SmallStep { n, a, b, order, q, square, nonsquare };
        }
    }
}

/// The representative of x modulo the odd n with the smaller absolute value.
pub(crate) fn centred(x: IBig, n: &UBig) -> IBig {
    let n = n.as_ibig();
    let mut r = &x % n;
    if r.sign() == Sign::Negative {
        r += n;
    }
    if &r + &r > *n {
        r -= n;
    }
    r
}
