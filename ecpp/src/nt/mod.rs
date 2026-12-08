//! Number-theory tools that neither dashu-int nor dashu-extras provide.

pub mod lucas;
pub mod sieve;
pub mod trees;

use dashu_base::{BitTest as _, ExtendedGcd, UnsignedAbs as _};
use dashu_int::{IBig, Sign, UBig};
use num_modular::ModularSymbols as _;

/// The inverse of `a` modulo `n > 1`, when `gcd(a, n) = 1`; the result is in `0..n`.
pub fn inverse_mod(a: &UBig, n: &UBig) -> Option<UBig> {
    let (g, x, _) = ExtendedGcd::gcd_ext(a, n);
    if !g.is_one() {
        return None;
    }
    // a x = g (mod n); x reduced to 0..n (the remainder of a negative x has its sign)
    let modulus = n.as_ibig();
    let mut x = &x % modulus;
    if x.sign() == Sign::Negative {
        x += modulus;
    }
    Some(x.unsigned_abs())
}

/// The Jacobi symbol `(a / n)` for a possibly negative `a` and an odd `n > 1`.
///
/// dashu-int's `ModularSymbols` only takes `UBig` numerators; the sign is
/// split off here: `(a / n) = (-1 / n) . (|a| / n)`.
pub fn jacobi_i64(a: i64, n: &UBig) -> i8 {
    debug_assert!(n.bit(0) && n.bit_len() > 1, "the Jacobi symbol needs an odd n > 1");
    let mut symbol = UBig::from(a.unsigned_abs()).kronecker(n);
    if a < 0 && n.bit(1) {
        // (-1 / n) = (-1)^((n - 1) / 2)
        symbol = -symbol;
    }
    symbol
}

/// The Jacobi symbol `(a / n)` for any integer `a` and an odd `n > 1`: -1, 0
/// or 1; `None` when `n` is even or below 3.
pub fn jacobi_ibig(a: &IBig, n: &UBig) -> Option<i8> {
    if !n.bit(0) || n.bit_len() < 2 {
        return None;
    }
    let mut symbol = a.unsigned_abs().checked_jacobi(n)?;
    if a.sign() == Sign::Negative && n.bit(1) {
        // (-1 / n) = (-1)^((n - 1) / 2)
        symbol = -symbol;
    }
    Some(symbol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::point::tests::prime as random_prime;
    use crate::Rng;

    #[test]
    fn inverse() {
        let mut rng = Rng::from_seed(5);
        for _ in 0..50 {
            let n = random_prime(&mut rng, 64);
            let a = rng.next_below(&n) | UBig::ONE;
            let inverse = inverse_mod(&a, &n).expect("n is prime and a is odd");
            assert_eq!(&a * inverse % &n, UBig::ONE);
        }
        assert_eq!(inverse_mod(&UBig::from(4u8), &UBig::from(6u8)), None);
        assert_eq!(inverse_mod(&UBig::from(0u8), &UBig::from(7u8)), None);
        assert_eq!(inverse_mod(&UBig::from(3u8), &UBig::from(7u8)), Some(UBig::from(5u8)));
        assert_eq!(inverse_mod(&UBig::from(5u8), &UBig::from(7u8)), Some(UBig::from(3u8)));
        assert_eq!(inverse_mod(&UBig::from(1u8), &UBig::from(7u8)), Some(UBig::from(1u8)));
    }

    #[test]
    fn signed_jacobi() {
        let n = UBig::from(1000003u64);
        let minus_one = (n.clone() - UBig::ONE).checked_jacobi(&n).unwrap();
        assert_eq!(minus_one, -1);
        for a in [3i64, 5, 7, 11, 13, 101, 123456789] {
            let magnitude = UBig::from(a as u64).checked_jacobi(&n).unwrap();
            assert_eq!(jacobi_i64(a, &n), magnitude, "a = {a}");
            assert_eq!(jacobi_i64(-a, &n), -magnitude, "a = -{a}");
        }
        assert_eq!(jacobi_i64(-1, &UBig::from(5u8)), 1);
        assert_eq!(jacobi_i64(-1, &UBig::from(7u8)), -1);
        assert_eq!(jacobi_i64(0, &UBig::from(7u8)), 0);
        // Euler's criterion
        let p = UBig::from(1_000_003u64 * 2 + 1);
        if dashu_ntheory::is_probable_prime(&p) {
            let ring = dashu_int::monty::MontgomeryRepr::new(p.clone());
            let half = (&p - UBig::ONE) >> 1usize;
            for a in [-98765i64, -17, -2, -1, 1, 2, 17, 98765] {
                let euler = ring.reduce(dashu_int::IBig::from(a)).pow(&half).residue();
                assert_eq!(jacobi_i64(a, &p), if euler == UBig::ONE { 1 } else { -1 }, "a = {a}");
            }
        }
    }
}
