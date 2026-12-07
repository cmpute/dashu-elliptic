//! Lucas sequences modulo n.
//!
//! V_k(P, Q) is the Lucas sequence of the second kind: V_0 = 2, V_1 = P,
//! V_k = P V_{k-1} - Q V_{k-2}.  It is needed for the N+1 steps of Primo's
//! certificates.

use dashu_base::BitTest as _;
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::UBig;

/// V_k(P, Q) modulo the modulus of `ring`, for any k >= 0.
///
/// The usual ladder keeps (V_j, V_{j+1}, Q^j) while the bits of k are read
/// from the most significant one:
///
/// - j -> 2j: V_2j = V_j^2 - 2 Q^j, V_(2j+1) = V_j V_(j+1) - P Q^j, Q^2j = (Q^j)^2
/// - j -> 2j+1: V_(2j+1) = V_j V_(j+1) - P Q^j, V_(2j+2) = V_(j+1)^2 - 2 Q^(j+1)
///
/// starting from j = 0, i.e. (2, P, 1).  No division is involved.
pub fn lucas_v<'a>(ring: &'a MontgomeryRepr, p: &Montgomery<'a>, q: &Montgomery<'a>, k: &UBig) -> Montgomery<'a> {
    let one = ring.reduce(1u8);
    let two = ring.reduce(2u8);
    // (v_j, v_{j+1}, q^j)
    let (mut v0, mut v1, mut qj) = (two.clone(), p.clone(), one);
    for i in (0..k.bit_len()).rev() {
        let (v0_squared, v1_squared) = (v0.sqr(), v1.sqr());
        if k.bit(i) {
            // j -> 2j + 1
            let even = &v0 * &v1 - &(qj.clone() * p);
            let odd = v1_squared - &(&(&qj * q) * &two);
            qj = qj.sqr() * q;
            v0 = even;
            v1 = odd;
        } else {
            // j -> 2j
            let even = v0_squared - &(&qj * &two);
            let odd = &v0 * &v1 - &(&qj * p);
            qj = qj.sqr();
            v0 = even;
            v1 = odd;
        }
    }
    v0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Rng;
    use num_modular::ModularSymbols as _;

    #[test]
    fn against_the_recurrence() {
        let mut rng = Rng::from_seed(23);
        for &modulus in &[101u64, 1009, 1_000_003, 1_000_000_000_003] {
            let modulus = UBig::from(modulus);
            let ring = MontgomeryRepr::new(modulus.clone());
            for _ in 0..20 {
                let p = rng.next_below(&modulus);
                let q = rng.next_below(&modulus);
                // V_k by the recurrence, in plain integers
                let (mut previous, mut current) = (UBig::from(2u8), p.clone());
                let (mp, mq) = (ring.reduce(p.clone()), ring.reduce(q.clone()));
                let mut k = UBig::ZERO;
                for _ in 0..64 {
                    assert_eq!(lucas_v(&ring, &mp, &mq, &k).residue(), &previous % &modulus, "k = {k}");
                    // V_(k+1) = P V_k - Q V_(k-1)
                    let next = (p.clone() * &current + q.clone() * (&modulus - &previous % &modulus)) % &modulus;
                    (previous, current) = (current, next);
                    k += UBig::ONE;
                }
                // large indices: the sequence is periodic... compare with a shift of 2^40
                let big = &UBig::from(2u8).pow(40) + UBig::from(12345u32);
                // V_(k + m) for a period m is V_k again when Q = 1 and (P^2 - 4) / modulus = -1
                // (rank of apparition divides modulus + 1): a special case checked here
                let one = UBig::ONE;
                if q == one {
                    let d = &p * &p - UBig::from(4u8);
                    if d.checked_jacobi(&modulus) == Some(-1) {
                        let period = &modulus + &one;
                        let shifted = &big % &period;
                        assert_eq!(lucas_v(&ring, &mp, &mq, &big).residue(), lucas_v(&ring, &mp, &mq, &shifted).residue());
                    }
                }
            }
        }
    }
}
