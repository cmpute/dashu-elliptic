//! Number theory on the host, with dashu: what the GPU does not do.
//!
//! A ladder ends with projective points (X : Z); [`recover`] brings them to
//! affine coordinates and names the factors that stop it.  [`gcd`],
//! [`invert_mod`] and [`pow_mod`] are the primitives to use around them.


use dashu_base::Gcd;
use dashu_ntheory::Inversion;
use dashu_int::ops::BitTest;
use dashu_int::UBig;

/// A projective point (x : z) mod N after [`recover`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Point {
    /// z was invertible mod N: the affine x-coordinate x · z⁻¹ mod N.
    Affine(UBig),
    /// z was not invertible mod N and gcd(z, N) is not N: a proper factor
    /// of N.
    Factor(UBig),
    /// z ≡ 0 mod N: the point at infinity.
    Zero,
}

/// gcd(a, b).
pub fn gcd(a: &UBig, b: &UBig) -> UBig {
    a.gcd(b)
}

/// a⁻¹ mod n, when a and n are coprime (None otherwise; and for n ≤ 1).
pub fn invert_mod(a: &UBig, n: &UBig) -> Option<UBig> {
    if *n <= UBig::ONE {
        return None;
    }
    let ring = dashu_int::fast_div::ConstDivisor::new(n.clone());
    ring.reduce(a.clone()).inv().map(|inverse| inverse.residue())
}

/// base^exp mod n.  An odd n above 1 goes through dashu's Montgomery ring,
/// an even one through its fast division.  Panics when n is 0.
pub fn pow_mod(base: &UBig, exp: &UBig, n: &UBig) -> UBig {
    let base = base % n;
    if *n <= UBig::ONE {
        return UBig::from(0u8);
    }
    if n.bit(0) {
        let ring = dashu_int::monty::MontgomeryRepr::new(n.clone());
        ring.reduce(base).pow(exp).residue()
    } else {
        let ring = dashu_int::fast_div::ConstDivisor::new(n.clone());
        let (mut result, mut factor) = (UBig::ONE, base);
        for i in 0..exp.bit_len() {
            if exp.bit(i) {
                result = &result * &factor % &ring;
            }
            factor = &factor * &factor % &ring;
        }
        result % &ring
    }
}

/// Brings the projective points `(xs[i] : zs[i])` mod n back to affine
/// coordinates: x · z⁻¹ mod n where z is invertible, the point at infinity
/// where z ≡ 0 mod n, and gcd(z, n) where z is neither.
///
/// One modular inverse serves the whole batch (dashu-ntheory's
/// `invert_batch`); when their product is not coprime to n, the batch is
/// bisected until the instances that are not are found, the non-invertible
/// ones carrying their gcd.  `xs` and `zs` must have the same length; the
/// values may be of any size, they are taken mod n.
pub fn recover(xs: &[UBig], zs: &[UBig], n: &UBig) -> Vec<Point> {
    assert_eq!(xs.len(), zs.len(), "recover: one z for every x");
    if *n <= UBig::ONE {
        return vec![Point::Zero; xs.len()];
    }
    let inversions = dashu_ntheory::invert_batch(zs, n);
    xs.iter()
        .zip(&inversions)
        .map(|(x, inversion)| match inversion {
            Inversion::Inverse(z_inverse) => Point::Affine(x * z_inverse % n),
            Inversion::NonInvertible(g) if g == n => Point::Zero,
            Inversion::NonInvertible(g) => Point::Factor(g.clone()),
        })
        .collect()
}

/// [`recover`] for a batch whose instances have a modulus each: instance i
/// is taken mod `moduli[i % moduli.len()]`, as in a ring made by
/// [`Device::ring_per_modulus`](crate::Device::ring_per_modulus).  One
/// modular inverse serves the instances of every modulus.
///
/// `xs` and `zs` must have the same length, and `moduli` must not be empty.
pub fn recover_per_modulus(xs: &[UBig], zs: &[UBig], moduli: &[UBig]) -> Vec<Point> {
    assert_eq!(xs.len(), zs.len(), "recover: one z for every x");
    assert!(!moduli.is_empty(), "recover: at least one modulus");
    let mut out = vec![Point::Zero; xs.len()];
    for (c, modulus) in moduli.iter().enumerate() {
        let mine: Vec<usize> = (c..xs.len()).step_by(moduli.len()).collect();
        if mine.is_empty() {
            continue;
        }
        let of = |v: &[UBig]| mine.iter().map(|&i| v[i].clone()).collect::<Vec<_>>();
        let points = recover(&of(xs), &of(zs), modulus);
        for (i, point) in mine.into_iter().zip(points) {
            out[i] = point;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::Rng;

    #[test]
    fn gcd_invert_pow() {
        let (a, b) = (UBig::from(462u32), UBig::from(1071u32));
        assert_eq!(gcd(&a, &b), UBig::from(21u32));
        let n = UBig::from(101u32);
        assert_eq!(invert_mod(&UBig::from(6u32), &n), Some(UBig::from(17u32)));
        assert_eq!(invert_mod(&UBig::from(10u32), &UBig::from(100u32)), None);
        assert_eq!(invert_mod(&UBig::from(3u32), &UBig::from(1u32)), None);
        assert_eq!(invert_mod(&UBig::from(0u8), &n), None);

        // small cases by brute force, odd and even moduli, zero exponents
        for m in [2u32, 7, 8, 9, 10, 101] {
            let (m, a_max) = (UBig::from(m), m);
            for a in 0..a_max {
                let a = UBig::from(a);
                for e in 0..12u32 {
                    let mut want = UBig::from(1u8);
                    for _ in 0..e {
                        want = &want * &a % &m;
                    }
                    assert_eq!(pow_mod(&a, &UBig::from(e), &m), want, "{a}^{e} mod {m}");
                }
            }
        }
        // large operands reduce first
        let m = UBig::from(1_000_003u32);
        let a = &m * UBig::from(77u32) + UBig::from(5u32);
        assert_eq!(
            pow_mod(&a, &UBig::from(3u32), &m),
            pow_mod(&UBig::from(5u32), &UBig::from(3u32), &m)
        );
        // random large ones, against square-and-multiply with %
        let mut rng = Rng::new(7);
        for bits in [64, 200, 1000] {
            let m = rng.odd_ubig(bits);
            let a = rng.below(&m);
            let e = rng.ubig(bits / 2);
            let mut want = UBig::from(1u8);
            for i in (0..e.bit_len()).rev() {
                want = &want * &want % &m;
                if e.bit(i) {
                    want = &want * &a % &m;
                }
            }
            assert_eq!(pow_mod(&a, &e, &m), want);
            let m = &m * 2u32;
            let a = rng.below(&m);
            let mut want = UBig::from(1u8);
            for i in (0..e.bit_len()).rev() {
                want = &want * &want % &m;
                if e.bit(i) {
                    want = &want * &a % &m;
                }
            }
            assert_eq!(pow_mod(&a, &e, &m), want);
        }
    }

    #[test]
    fn recover_points() {
        use crate::test_util::inverse;
        let (p, q) = (UBig::from(101u32), UBig::from(10_003u32));
        let n = &p * &q;
        let mut rng = Rng::new(8);
        let plain = |x: &UBig, z: &UBig| Point::Affine(x * inverse(z, &n) % &n);
        assert!(recover(&[], &[], &n).is_empty());

        // the odd ones at the ends, in the middle, and together
        for bad in [
            vec![],
            vec![0usize],
            vec![7],
            vec![11],
            vec![0, 11],
            vec![3, 4],
            vec![0, 5, 11],
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
        ] {
            let len = 12;
            let xs: Vec<UBig> = (0..len).map(|_| rng.below(&n)).collect();
            // random z that are invertible; the odd ones are put in below
            let mut zs: Vec<UBig> = (0..len)
                .map(|_| loop {
                    let z = rng.below(&n);
                    if gcd(&z, &n) == UBig::ONE {
                        break z;
                    }
                })
                .collect();
            let mut want: Vec<Point> = xs.iter().zip(&zs).map(|(x, z)| plain(x, z)).collect();
            for (j, &i) in bad.iter().enumerate() {
                (zs[i], want[i]) = match j % 3 {
                    0 => (UBig::from(0u8), Point::Zero),
                    1 => (&p * 3u32, Point::Factor(p.clone())),
                    _ => (&n * 5u32, Point::Zero),
                };
            }
            let got = recover(&xs, &zs, &n);
            assert_eq!(got, want, "bad at {bad:?}");
        }
        // values are taken mod n
        let (x, z) = (UBig::from(5u32), &n + UBig::from(2u32));
        assert_eq!(
            recover(&[x], &[z], &n),
            vec![plain(&UBig::from(5u32), &UBig::from(2u32))]
        );
    }

    #[test]
    fn recover_points_per_modulus() {
        use crate::test_util::inverse;
        // the instances take the moduli in turn: 1001, 10007, 1001, ...
        let (a, b) = (UBig::from(1001u32), UBig::from(10_007u32));
        let moduli = [a.clone(), b.clone()];
        // per instance: its modulus, and a z below it
        let zs: Vec<(&UBig, UBig)> = vec![
            (&a, UBig::from(0u8)),   // the point at infinity
            (&b, &b * 3u32),         // zero mod a multiple
            (&a, UBig::from(77u32)), // a factor: 7 · 11
            (&b, UBig::from(9u32)),  // invertible
            (&a, UBig::from(13u32)), // a factor
            (&b, UBig::from(5u32)),  // invertible
            (&a, UBig::from(9u32)),  // invertible
        ];
        let xs: Vec<UBig> = (0..7).map(|i| UBig::from(3 + i as u32)).collect();
        let plain = |i: usize| Point::Affine(&xs[i] * inverse(&zs[i].1, zs[i].0) % zs[i].0);
        let want: Vec<Point> = vec![
            Point::Zero,
            Point::Zero,
            Point::Factor(UBig::from(77u32)),
            plain(3),
            Point::Factor(UBig::from(13u32)),
            plain(5),
            plain(6),
        ];
        let zs: Vec<UBig> = zs.into_iter().map(|(m, z)| z % m).collect();
        assert_eq!(recover_per_modulus(&xs, &zs, &moduli), want);
        // four moduli change which instance takes which, and the last one
        // has no instance at all: every instance against a recover of its own
        let four = [a, b, UBig::from(7u32), UBig::from(9u32)];
        let got = recover_per_modulus(&xs, &zs, &four);
        for i in 0..xs.len() {
            assert_eq!(
                got[i],
                recover(&xs[i..i + 1], &zs[i..i + 1], &four[i % 4])[0],
                "instance {i}"
            );
        }
        assert!(recover_per_modulus(&[], &[], &moduli).is_empty());
        // one modulus: [`recover`] itself
        let single = [UBig::from(10_007u32)];
        assert_eq!(
            recover_per_modulus(&xs, &zs, &single),
            recover(&xs, &zs, &single[0])
        );
    }
}
