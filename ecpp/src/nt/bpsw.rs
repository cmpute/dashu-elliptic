//! The two halves of the Baillie–PSW test, apart: a strong Miller–Rabin
//! round to base 2, and the strong Lucas test with Selfridge's parameters.
//!
//! [`dashu_ntheory::is_probable_prime`] runs both, one after the other, and
//! does not let them be had apart.  The scan of a step has a use for that: it
//! tests cofactors by the hundred, and all but a few fail the first half,
//! which is the cheaper; the second is run later, on the one cofactor of each
//! level that the chain keeps ([`crate::realise`]).  The Lucas sequence is
//! dashu-int's ([`MontgomeryRepr::lucas_uv`]).
//!
//! Both take an odd `n` without small prime factors (what the callers hand
//! them); every prime passes both, and a number that passes both is what
//! `is_probable_prime` calls a probable prime.

use dashu_base::{BitTest as _, Gcd, SquareRootRem as _};
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::UBig;
use num_modular::ModularSymbols as _;

/// `n − 1` as d·2^s with d odd, for the odd `n`: what the strong tests
/// are run on.
pub(crate) fn odd_part(n: &UBig) -> (UBig, usize) {
    let n_minus_1 = n - UBig::from(1u8);
    let s = n_minus_1.trailing_zeros().expect("n is odd");
    (&n_minus_1 >> s, s)
}

/// Whether the odd `n` is a strong probable prime to base 2: with
/// n − 1 = d·2^s and d odd, 2^d is ±1 modulo n, or its square is −1
/// some fewer than s times.
pub fn strong_probable_prime_to_base_2(n: &UBig) -> bool {
    let ring = MontgomeryRepr::new(n.clone());
    let (d, s) = odd_part(n);
    strong_to_base_2_from(&ring, ring.reduce(2u8).pow(&d), s)
}

/// The strong test to base 2 from its first power on: whether `x` = 2^d is
/// ±1 modulo n, or one of its first s − 1 squares is −1 (n − 1 = d·2^s, d
/// odd).  The power is what costs, and it may have been computed anywhere,
/// on the GPU included; what follows it is s squares at most, on the
/// elements of `ring`.
pub(crate) fn strong_to_base_2_from(ring: &MontgomeryRepr, mut x: Montgomery<'_>, s: usize) -> bool {
    let one = ring.reduce(1u8);
    let minus_one = -&one;
    if x == one || x == minus_one {
        return true;
    }
    for _ in 1..s {
        x = x.sqr();
        if x == minus_one {
            return true;
        }
    }
    false
}

/// Whether the odd `n` above 3 passes the strong Lucas test with Selfridge's
/// method-A parameters: `U_d ≡ 0 (mod n)`, or `V_(d·2^r) ≡ 0 (mod n)` for
/// some r < s, where n + 1 = d·2^s and d is odd.  False for a number that is
/// a square or shares a factor with the parameter's discriminant, which is
/// composite; and for a prime above 3, true.
pub fn strong_lucas_probable_prime(n: &UBig) -> bool {
    // a square is composite, and no D has Jacobi symbol −1 modulo it: the
    // search for D would run to its limit
    if n.sqrt_rem().1.is_zero() {
        return false;
    }
    let Some(q) = selfridge_q(n) else {
        return false;
    };
    let ring = MontgomeryRepr::new(n.clone());
    let n_plus_1 = n + UBig::from(1u8);
    let s = n_plus_1.trailing_zeros().expect("n is odd");
    let (u, mut v, mut qk) = ring.lucas_uv(1, q, &(&n_plus_1 >> s));
    if u.is_zero() {
        return true;
    }
    // V_(d·2^(r+1)) = V_(d·2^r)^2 − 2·Q^(d·2^r)
    for _ in 0..s {
        if v.is_zero() {
            return true;
        }
        let (v_squared, qk_squared) = (v.sqr(), qk.sqr());
        v = v_squared - qk.dbl();
        qk = qk_squared;
    }
    false
}

/// The Q of Selfridge's method-A parameters for the odd `n`: D is the first
/// of 5, −7, 9, −11, … (D ≡ 1 modulo 4) with Jacobi symbol (D/n) = −1, and
/// Q = (1 − D)/4, P being 1.  `None` when a D turns up a factor of `n`, and
/// when the limit is reached (a square, which is composite).
fn selfridge_q(n: &UBig) -> Option<i32> {
    /// The D the search stops at: the least non-residue is among the first
    /// few for nearly every number, and a number without one among its units
    /// (a square) must not be searched to the end.
    const D_LIMIT: u64 = 10_000_000;

    // (−D/n) = (−1/n)·(D/n), and (−1/n) = −1 exactly for n ≡ 3 (mod 4)
    let minus_one_over_n: i8 = if n.bit(1) { -1 } else { 1 };
    let (mut d_abs, mut negative) = (5u64, false);
    loop {
        let jacobi = UBig::from(d_abs).checked_jacobi(n).expect("n is odd");
        let signed = if negative { minus_one_over_n * jacobi } else { jacobi };
        if signed == -1 {
            let d = if negative { -(d_abs as i64) } else { d_abs as i64 };
            return Some(((1 - d) / 4) as i32);
        }
        if signed == 0 && Gcd::gcd(&UBig::from(d_abs), n) < *n {
            // a proper factor of n
            return None;
        }
        if d_abs > D_LIMIT {
            return None;
        }
        d_abs += 2;
        negative = !negative;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;

    fn bpsw_here(n: &UBig) -> bool {
        strong_probable_prime_to_base_2(n) && strong_lucas_probable_prime(n)
    }

    /// Primes pass both halves, and what passes both is what
    /// `is_probable_prime` says.
    #[test]
    fn primes_pass_both_halves() {
        let mut rng = Rng::from_seed(29);
        for &bits in &[5usize, 17, 31, 32, 33, 64, 65, 100, 333, 1024] {
            for _ in 0..5 {
                let p = crate::point::tests::prime(&mut rng, bits);
                assert!(bpsw_here(&p), "{bits} bits: {p}");
                assert_eq!(bpsw_here(&p), dashu_ntheory::is_probable_prime(&p));
            }
        }
        // every residue of n modulo 8, at the word boundaries, and the shapes
        // the closed forms of the powers are for: 2^k − 1 and 2^k + 1
        for &e in &[31usize, 32, 33, 61, 64, 107, 127, 521, 607, 1279] {
            let power = UBig::from(2u8).pow(e);
            for n in [&power - UBig::from(1u8), &power + UBig::from(1u8), &power - UBig::from(3u8)] {
                assert_eq!(bpsw_here(&n), dashu_ntheory::is_probable_prime(&n), "{n}");
            }
        }
    }

    /// The two halves apart are the two halves together: on primes, on odd
    /// numbers with and without large factors, on products of two primes and
    /// on squares, each half says what it says within `is_probable_prime`'s
    /// verdict.
    #[test]
    fn the_halves_are_the_whole() {
        let mut rng = Rng::from_seed(30);
        let (mut passing, mut failing) = (0, 0);
        for &bits in &[17usize, 64, 65, 200, 700] {
            for _ in 0..20 {
                let odd = rng.next_below(&((UBig::from(1u8) << bits) - UBig::from(2u8))) | UBig::from(1u8);
                let product = crate::point::tests::prime(&mut rng, bits / 2) * crate::point::tests::prime(&mut rng, bits - bits / 2);
                let square = crate::point::tests::prime(&mut rng, bits / 2).sqr();
                for n in [&crate::point::tests::prime(&mut rng, bits), &odd, &product, &square] {
                    let here = bpsw_here(n);
                    assert_eq!(here, dashu_ntheory::is_probable_prime(n), "{n}");
                    if here { passing += 1 } else { failing += 1 }
                }
            }
        }
        // the 100 primes pass, and so do the random numbers that happen to be prime
        assert!(passing >= 100, "numbers that pass: {passing}");
        assert!(failing >= 250, "numbers that fail: {failing}");
    }

    /// A strong pseudoprime to base 2 passes the first half and fails the
    /// second: the first terms of the sequence, and the Mersenne numbers
    /// 2^p − 1 for p an odd prime, which all pass a strong test to base 2,
    /// prime or not (the order of 2 divides p and 2^(p−1) ≡ 1 modulo p, so
    /// 2^d ≡ 1 with d = 2^(p−1) − 1).
    #[test]
    fn strong_pseudoprimes_to_base_2() {
        let small: Vec<UBig> = [2047u64, 3277, 4033, 4681, 8321, 15841, 29341, 42799, 49141, 52633, 65281, 80581, 85489, 88357, 90751, 104653, 130561]
            .iter()
            .map(|&n| UBig::from(n))
            .collect();
        for n in small {
            assert!(strong_probable_prime_to_base_2(&n), "{n}");
            assert!(!strong_lucas_probable_prime(&n), "{n}");
        }
        for &p in &[11usize, 23, 29, 37, 41, 43, 47, 53, 59, 67, 71, 73, 79, 83, 97, 101, 103, 109, 113, 131, 151, 199, 211, 233, 239, 251, 257, 277, 283, 331, 373, 467, 587, 683, 997, 1103] {
            let mersenne = UBig::from(2u8).pow(p) - UBig::from(1u8);
            let whole = dashu_ntheory::is_probable_prime(&mersenne);
            assert!(strong_probable_prime_to_base_2(&mersenne), "2^{p} − 1");
            assert_eq!(strong_lucas_probable_prime(&mersenne), whole, "2^{p} − 1");
        }
    }
}
