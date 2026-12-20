//! The few number-theory tools kept here: the modular inverse, measured
//! faster than its alternatives (see [`inverse_mod`]); the two halves of the
//! Baillie–PSW test apart ([`bpsw`]), which dashu-ntheory runs only
//! together; and the Lucas sequence of the N+1 steps.  The sieve, the
//! product and remainder trees, the primality test and next_prime are
//! dashu-ntheory's; the symbols are dashu-int's `ModularSymbols`.

pub mod bpsw;
pub mod lucas;
pub mod trees;

use dashu_int::fast_div::ConstDivisor;
use dashu_int::UBig;

/// The inverse of `a` modulo `n > 1`, when `gcd(a, n) = 1`; the result is in `0..n`.
///
/// The ring's `inv` runs the same Lehmer extended gcd as `ExtendedGcd::gcd_ext`
/// would, but computes one Bézout coefficient instead of two; measured 1.1 to
/// 1.2 times faster at 1024 to 10000 bits.  Unlike the gcd it reports `None`
/// for the degenerate modulus 1 too (where every inverse would be 0), which
/// the callers treat as "no radical, split the polynomial otherwise".
pub fn inverse_mod(a: &UBig, n: &UBig) -> Option<UBig> {
    let ring = ConstDivisor::new(n.clone());
    ring.reduce(a.clone()).inv().map(|inverse| inverse.residue())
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
}
