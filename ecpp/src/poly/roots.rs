//! A root of a polynomial that splits completely modulo the prime n: the
//! splits-completely root finding of dashu-poly (`FpPoly::root_split`,
//! radicals in degrees 2 to 4, random splitting above), over the Montgomery
//! ring the descent works in.

use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::UBig;
use dashu_poly::fp::FpMontyRing;

/// Why no root was found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RootError {
    /// The polynomial is constant, or the root finding found nothing.
    NotFound,
    /// A coefficient had no inverse modulo n, or n is not a probable prime.
    NotInvertible,
    /// The class field tower cannot be used for n, and H_D is much larger
    /// than the polynomial the step was priced at: the candidate is given up.
    TooExpensive,
}

/// The certified prime-field surface over `ring`: `None` when `n` does not
/// pass `is_probable_prime` (the callers read that as "n is composite").
pub(crate) fn fp_ring(ring: &MontgomeryRepr) -> Option<FpMontyRing<'_>> {
    FpMontyRing::new(ring)
}

/// One root of the monic polynomial `f` over the certified ring `fp`, whose
/// coefficients are given ascending; f is assumed to split completely
/// modulo n.
pub(crate) fn root_of<'a>(fp: &FpMontyRing<'a>, f: &[Montgomery<'a>]) -> Result<UBig, RootError> {
    fp.poly(f.to_vec()).root_split().map(|root| root.residue()).ok_or(RootError::NotFound)
}

/// f(root) == 0, f given by its ascending coefficients.
pub(crate) fn is_root<'a>(ring: &'a MontgomeryRepr, f: &[Montgomery<'a>], root: &Montgomery<'a>) -> bool {
    let mut acc = ring.reduce(0u8);
    for c in f.iter().rev() {
        acc = &acc * root + c;
    }
    acc.is_zero()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The smallest prime above 10^9 in the class `class` modulo 9.
    fn prime_in_class(class: u64) -> u64 {
        let mut p = 1_000_000_000u64;
        loop {
            p = dashu_ntheory::next_prime(&UBig::from(p)).to_string().parse().expect("below 2^64");
            if p % 9 == class {
                return p;
            }
        }
    }

    /// prod (X - r) modulo the small prime p, ascending.
    fn product<'a>(ring: &'a MontgomeryRepr, roots: &[u64]) -> Vec<Montgomery<'a>> {
        let p = ring.reduce(1u8).modulus().to_string().parse::<u64>().unwrap();
        let mut out = vec![1u64];
        for &r in roots {
            let mut next = vec![0u64; out.len() + 1];
            for (i, &c) in out.iter().enumerate() {
                next[i] = (next[i] + c * (p - r)) % p;
                next[i + 1] = (next[i + 1] + c) % p;
            }
            out = next;
        }
        out.into_iter().map(|c| ring.reduce(c)).collect()
    }

    fn evaluate<'a>(ring: &'a MontgomeryRepr, f: &[Montgomery<'a>], x: &Montgomery<'a>) -> Montgomery<'a> {
        let mut acc = ring.reduce(0u8);
        for c in f.iter().rev() {
            acc = &acc * x + c;
        }
        acc
    }

    #[test]
    fn roots_of_products_of_linear_factors() {
        // n = 1 mod 3 with every 3-adic valuation of n - 1 (1, 4, 7 mod 9), n = 2, 5 mod 9 (cube roots
        // in F_(n^2)), and n = 8 mod 9, where Cardano goes to the extension as well
        let mut rng = crate::Rng::from_seed(11);
        for class in [1u64, 2, 4, 5, 7, 8] {
            let p = prime_in_class(class);
            let ring = MontgomeryRepr::new(UBig::from(p));
            let fp = fp_ring(&ring).expect("a prime");
            for degree in 1..=9usize {
                for _ in 0..12 {
                    let roots: Vec<u64> = (0..degree).map(|_| rng.next_u64() % p).collect();
                    let f = product(&ring, &roots);
                    let root = root_of(&fp, &f).unwrap();
                    assert!(evaluate(&ring, &f, &ring.reduce(root)).is_zero(), "p = {p}, degree {degree}");
                }
            }
        }
    }

    #[test]
    fn roots_of_hilbert_class_polynomials_modulo_n() {
        let data = crate::classpoly::ClassData::new();
        for (d, y, start) in [(-23i64, 40u64, 1u64), (-47, 10, 21), (-71, 6, 2001), (-79, 4, 1001), (-239, 2, 10_000_001)] {
            let n = crate::testutil::splitting_prime(d, y, start);
            let ring = MontgomeryRepr::new(n.clone());
            let fp = fp_ring(&ring).expect("a prime");
            let h = data.hilbert(d).unwrap();
            let f = crate::poly::monic_mod(&ring, &h).unwrap();
            assert_eq!(f.len() - 1, dashu_quadratic::reduced_forms(d).len());
            // every root is a root of H_D modulo n
            for _ in 0..3 {
                let root = root_of(&fp, &f).unwrap();
                assert!(evaluate(&ring, &f, &ring.reduce(root)).is_zero(), "D = {d}");
            }
        }
    }

    #[test]
    fn a_polynomial_without_roots_is_reported() {
        // x^2 + 1 over p = 3 (mod 4) has no root
        let ring = MontgomeryRepr::new(UBig::from(1_000_000_007u64));
        let fp = fp_ring(&ring).expect("a prime");
        let f = vec![ring.reduce(1u8), ring.reduce(0u8), ring.reduce(1u8)];
        assert_eq!(root_of(&fp, &f), Err(RootError::NotFound));
        let constant = vec![ring.reduce(1u8)];
        assert_eq!(root_of(&fp, &constant), Err(RootError::NotFound));
    }
}
