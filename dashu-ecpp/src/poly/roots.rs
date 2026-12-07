//! A root of a polynomial that splits completely modulo the prime n.
//!
//! Translated from FLINT's `roots.c`: by radicals in degree 2, 3 and 4 (a few
//! square and cube roots, instead of a powering of a polynomial modulo the
//! polynomial, which costs about ten times more at these degrees), else by
//! random splitting.

use dashu_base::BitTest as _;
use dashu_int::monty::{Montgomery, MontgomeryRepr};
use dashu_int::UBig;
use dashu_poly::PolyInCtx;

use crate::nt::inverse_mod;
use crate::rng::Rng;

/// Why no root was found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RootError {
    /// The polynomial is constant, or 30 random splittings found nothing.
    NotFound,
    /// A coefficient had no inverse modulo n.
    NotInvertible,
    /// The class field tower cannot be used for n, and H_D is much larger
    /// than the polynomial the step was priced at: the candidate is given up.
    TooExpensive,
}

/// A polynomial, ascending, monic unless said otherwise, without trailing zeros.
type Poly<'a> = Vec<Montgomery<'a>>;

fn cube<'a>(x: &Montgomery<'a>) -> Montgomery<'a> {
    &(x * x) * x
}

/// A root of the monic polynomial `f`, whose coefficients modulo n are given
/// ascending; f is assumed to split completely modulo n.
pub(crate) fn poly_root<'a>(ring: &'a MontgomeryRepr, f: &[Montgomery<'a>], rng: &mut Rng) -> Result<UBig, RootError> {
    let n = ring.reduce(1u8).modulus().clone();
    let mut g: Poly<'a> = f.to_vec();
    let mut tries = 0;
    while g.len() >= 2 {
        if g.len() == 2 {
            // g = x + g[0]
            return Ok((&ring.reduce(0u8) - &g[0]).residue());
        }
        if g.len() <= 5 {
            if let Some(root) = radicals(ring, &g, rng, &n) {
                return Ok(root);
            }
        }
        if tries == 30 {
            break;
        }
        tries += 1;
        if let Some(part) = split(ring, &g, rng, &n)? {
            g = monic(&part)?;
        }
    }
    Err(RootError::NotFound)
}

/// The polynomial divided by its leading coefficient.
fn monic<'a>(p: &[Montgomery<'a>]) -> Result<Poly<'a>, RootError> {
    let leading = p.last().expect("nonzero polynomial");
    // a leading coefficient that is not a unit means n is not prime
    match leading.inv() {
        Some(inverse) => Ok(p.iter().map(|c| c * &inverse).collect()),
        None => Err(RootError::NotInvertible),
    }
}

/// gcd(g, (x + r)^((n-1)/2) - 1) for a random r, made monic, when it is a
/// proper factor of `g` (the smaller of it and the cofactor); `None` when
/// r did not split g.
fn split<'a>(ring: &'a MontgomeryRepr, g: &Poly<'a>, rng: &mut Rng, n: &UBig) -> Result<Option<Poly<'a>>, RootError> {
    let one = ring.reduce(1u8);
    let ctx = PolyInCtx::from_vec(ring, g.to_vec());
    let base = PolyInCtx::monomial_coeff(ring, one.clone(), 1).add(&PolyInCtx::constant(ring, ring.reduce(rng.next_below(n))));
    let exponent = (n - UBig::ONE) >> 1usize;
    let power = base.powmod(&exponent, &ctx).map_err(|_| RootError::NotInvertible)?;
    let gcd = power.sub(&PolyInCtx::constant(ring, one)).gcd_mod(&ctx).map_err(|_| RootError::NotInvertible)?;
    if gcd.len() < 2 || gcd.len() >= g.len() {
        return Ok(None);
    }
    // 2 deg(gcd) > deg(g): take the cofactor instead
    let part = if 2 * gcd.len() > g.len() + 1 { ctx.div(&gcd).map_err(|_| RootError::NotInvertible)? } else { gcd };
    Ok(Some(monic(part.coeffs())?))
}

/// A root of the monic polynomial of degree 2 to 4, ascending coefficients
/// c0, ..., cd, by radicals.
fn radicals<'a>(ring: &'a MontgomeryRepr, f: &Poly<'a>, rng: &mut Rng, n: &UBig) -> Option<UBig> {
    let degree = f.len() - 1;
    let n9 = crate::scan::mod_small(n, 9);
    if degree >= 3 && n9 % 3 != 1 && n9 != 2 && n9 != 5 {
        // the cube roots are taken in F_n when n = 1 (mod 3), in F_(n^2) when n = 2, 5 (mod 9)
        return None;
    }
    let c = |i: usize| f[i].clone();
    let root = match degree {
        2 => quadratic(ring, c(1), c(0)),
        3 => cubic(ring, c(2), c(1), c(0), rng, n),
        _ => quartic(ring, c(3), c(2), c(1), c(0), rng, n),
    }?;
    Some(root.residue())
}

/// f(root) == 0, f given by its ascending coefficients.
fn is_root<'a>(ring: &'a MontgomeryRepr, f: &[Montgomery<'a>], root: &Montgomery<'a>) -> bool {
    let mut acc = ring.reduce(0u8);
    for c in f.iter().rev() {
        acc = &acc * root + c;
    }
    acc.is_zero()
}

/// A root of x^2 + c1 x + c0.
fn quadratic<'a>(ring: &'a MontgomeryRepr, c1: Montgomery<'a>, c0: Montgomery<'a>) -> Option<Montgomery<'a>> {
    let four = ring.reduce(4u8);
    let d = c1.sqr() - c0 * &four;
    let r = d.sqrt()?;
    Some((r - c1) * &ring.reduce(2u8).inv()?)
}

/// w^3 = z for a cube z, modulo the prime n = 1 (mod 3): Adleman, Manders
/// and Miller for 3.
fn cube_root<'a>(ring: &'a MontgomeryRepr, z: &Montgomery<'a>, rng: &mut Rng, n: &UBig) -> Option<Montgomery<'a>> {
    if z.is_zero() {
        return Some(z.clone());
    }
    let one = ring.reduce(1u8);
    let is_one = |x: &Montgomery| *x == one;
    let three = UBig::from(3u8);
    // n - 1 = 3^s t
    let mut t = n.clone() - UBig::ONE;
    let mut s = 0usize;
    while (&t % &three).is_zero() {
        t = &t / &three;
        s += 1;
    }
    if s == 0 {
        return None;
    }
    // w = z^e with 3e = 1 (mod t): then w^3 = z y^k, where y = z^t
    let e = inverse_mod(&three, &t)?;
    let w = z.pow(&e);
    let y = z.pow(&t);
    if is_one(&y) {
        return Some(w);
    }
    // y^k is in the 3-Sylow subgroup, and a cube there
    let k = (&e * &three - UBig::ONE) / &t;
    let y = y.pow(&k);
    // G = g^t has the order 3^s for a non-cube g
    let mut generator = None;
    for _ in 0..100 {
        let g = ring.reduce(rng.next_below(n)).pow(&t);
        let mut power = g.clone();
        for _ in 0..s - 1 {
            power = cube(&power);
        }
        if !is_one(&power) {
            generator = Some(g);
            break;
        }
    }
    let generator = generator?;
    // the discrete logarithm of y = G^(3m) to the base G, digit by digit
    let inverse = generator.inv()?;
    let mut m = UBig::ZERO;
    for k in 0..s {
        let mut cur = inverse.pow(&m) * &y;
        for _ in 0..s - 1 - k {
            cur = cube(&cur);
        }
        // an element of order 3
        let mut power = generator.clone();
        for _ in 0..s - 1 {
            power = cube(&power);
        }
        let mut digit = 0u32;
        while !is_one(&cur) && digit < 3 {
            // multiply by power^2 = power^(-1)
            cur = &(&cur * &power) * &power;
            digit += 1;
        }
        if digit == 3 {
            return None;
        }
        m += three.pow(k) * digit;
    }
    if (&m % &three).is_zero() {
        let m = &m / &three;
        let w = w * inverse.pow(&m);
        return (cube(&w) == *z).then_some(w);
    }
    None
}

/// F_(n^2) = F_n[s] / (s^2 + 3), where -3 is not a square when n = 2 (mod 3): a + b s.
type F2<'a> = (Montgomery<'a>, Montgomery<'a>);

fn f2_mul<'a>(x: &F2<'a>, y: &F2<'a>, three: &Montgomery<'a>) -> F2<'a> {
    ((&x.0 * &y.0) - &(&x.1 * &y.1) * three, &x.0 * &y.1 + &x.1 * &y.0)
}

fn f2_pow<'a>(x: &F2<'a>, e: &UBig, zero: &Montgomery<'a>, one: &Montgomery<'a>, three: &Montgomery<'a>) -> F2<'a> {
    let mut acc = (one.clone(), zero.clone());
    for i in (0..e.bit_len()).rev() {
        acc = f2_mul(&acc, &acc, three);
        if e.bit(i) {
            acc = f2_mul(&acc, x, three);
        }
    }
    acc
}

/// u^3 = z in F_(n^2) for n = 2, 5 (mod 9): 3 divides n^2 - 1 exactly once,
/// so the cube root of a cube z is z^e with 3e = 1 (mod (n^2 - 1)/3).
fn cube_root_f2<'a>(ring: &'a MontgomeryRepr, z: &F2<'a>, n: &UBig) -> Option<F2<'a>> {
    let (zero, one, three) = (ring.reduce(0u8), ring.reduce(1u8), ring.reduce(3u8));
    let order = (n * n - UBig::ONE) / UBig::from(3u8);
    let e = inverse_mod(&UBig::from(3u8), &order)?;
    let u = f2_pow(z, &e, &zero, &one, &three);
    let cube = f2_mul(&f2_mul(&u, &u, &three), &u, &three);
    (cube.0 == z.0 && cube.1 == z.1).then_some(u)
}

/// A root of x^3 + c2 x^2 + c1 x + c0 (Cardano).
fn cubic<'a>(
    ring: &'a MontgomeryRepr,
    c2: Montgomery<'a>,
    c1: Montgomery<'a>,
    c0: Montgomery<'a>,
    rng: &mut Rng,
    n: &UBig,
) -> Option<Montgomery<'a>> {
    let (zero, two, four, three) = (ring.reduce(0u8), ring.reduce(2u8), ring.reduce(4u8), ring.reduce(3u8));
    // x = y - c2 / 3: y^3 + p y + q, with p = c1 - c2^2 / 3 and q = 2 c2^3 / 27 - c1 c2 / 3 + c0
    let i3 = three.inv()?;
    let shift = &c2 * &i3;
    let p = &c1 - &c2 * &shift;
    let shift3 = &shift.sqr() * &shift;
    let q = &shift3 + &shift3 - &c1 * &shift + &c0;
    let check = |x: &Montgomery<'a>| {
        let one = ring.reduce(1u8);
        is_root(ring, &[c0.clone(), c1.clone(), c2.clone(), one], x)
    };

    if p.is_zero() {
        // y^3 = -q
        let t = &zero - &q;
        let u = if crate::scan::mod_small(n, 3) == 1 {
            cube_root(ring, &t, rng, n)?
        } else {
            // cube roots are unique: t^e with 3e = 1 (mod n - 1)
            t.pow(&inverse_mod(&UBig::from(3u8), &(n.clone() - UBig::ONE))?)
        };
        let x = u - shift;
        return check(&x).then_some(x);
    }

    if crate::scan::mod_small(n, 3) != 1 {
        // n = 2 (mod 3): the resolvent z = -q/2 + sqrt(disc) s / 18 lies in F_(n^2), with
        // disc = -(4 p^3 + 27 q^2); the conjugate of a cube root u of z being -p / (3u),
        // y = u + conj(u) = 2 Re(u)
        let disc = &(&p.sqr() * &p) * &four + &(q.sqr()) * &ring.reduce(27u8);
        let disc = (&zero - &disc).sqrt()?;
        let za = &zero - &q * &two.inv()?;
        let zb = &disc * &ring.reduce(18u8).inv()?;
        let u = cube_root_f2(ring, &(za, zb), n)?;
        let x = &u.0 + &u.0 - shift;
        return check(&x).then_some(x);
    }

    // u^3 = (-q + sqrt(q^2 + 4 p^3 / 27)) / 2, v = -p / (3u)
    let i27 = ring.reduce(27u8).inv()?;
    let t = &(&p.sqr() * &p) * &four * &i27;
    let t = q.sqr() + t;
    let t = t.sqrt()?;
    let t = &t - &q;
    let mut t = &t * &two.inv()?;
    if t.is_zero() {
        // the other sign
        t = &zero - &q;
    }
    let u = cube_root(ring, &t, rng, n)?;
    if u.is_zero() {
        return None;
    }
    let v = &p * &(&three * &u).inv()?;
    let x = &u - &v - shift;
    check(&x).then_some(x)
}

/// A root of x^4 + c3 x^3 + c2 x^2 + c1 x + c0 (Ferrari).
fn quartic<'a>(
    ring: &'a MontgomeryRepr,
    c3: Montgomery<'a>,
    c2: Montgomery<'a>,
    c1: Montgomery<'a>,
    c0: Montgomery<'a>,
    rng: &mut Rng,
    n: &UBig,
) -> Option<Montgomery<'a>> {
    let (zero, two) = (ring.reduce(0u8), ring.reduce(2u8));
    let i2 = two.inv()?;
    // x = y - c3 / 4: y^4 + p y^2 + q y + r, with p = c2 - 6 shift^2,
    // q = c1 - 2 c2 shift + 8 shift^3 and r = c0 - c1 shift + c2 shift^2 - 3 shift^4
    let shift = &c3 * &i2 * &i2;
    let shift2 = shift.sqr();
    let p = &c2 - &(shift2.clone() * &ring.reduce(6u8));
    let c2_shift = &c2 * &shift;
    let q = &shift2 * &shift * &ring.reduce(8u8);
    let q = &q - &c2_shift;
    let q = &q - &c2_shift;
    let q = &q + &c1;
    let r = &zero - &(shift2.sqr() * &ring.reduce(3u8));
    let r = &r + &c2 * &shift2;
    let r = &r - &c1 * &shift;
    let r = &r + &c0;
    let check = |x: &Montgomery<'a>| {
        let one = ring.reduce(1u8);
        is_root(ring, &[c0.clone(), c1.clone(), c2.clone(), c3.clone(), one], x)
    };

    if q.is_zero() {
        // biquadratic: y^2 is a root of z^2 + p z + r
        let t = quadratic(ring, p.clone(), r.clone())?;
        let t = t.sqrt()?;
        let x = &t - shift;
        return check(&x).then_some(x);
    }

    // The resolvent m^3 + p m^2 + (p^2 / 4 - r) m - q^2 / 8 = 0 gives
    // y^4 + p y^2 + q y + r = (y^2 + p/2 + m)^2 - (sqrt(2m) y - q / (2 sqrt(2m)))^2
    let a1 = &p.sqr() * &i2 * &i2 - &r;
    let a0 = &zero - &(&q.sqr() * &i2 * &i2 * &i2);
    let m = cubic(ring, p.clone(), a1, a0, rng, n)?;
    if m.is_zero() {
        return None;
    }
    let s = (&m + &m).sqrt()?;
    // y^2 - s y + (p/2 + m + q/(2s)) = 0, else the other factor y^2 + s y + (p/2 + m - q/(2s))
    let t = &q * &(&s + &s).inv()?;
    let u = &p * &i2;
    let u = &u + &m;
    let u = &u + &t;
    let x = match quadratic(ring, &zero - &s, u.clone()) {
        Some(x) => x,
        None => quadratic(ring, s, &(&u - &t) - &t)?,
    };
    let x = &x - shift;
    check(&x).then_some(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nt::sieve::is_prime_u64;

    /// The smallest prime above 10^9 in the class `class` modulo 9.
    fn prime_in_class(class: u64) -> u64 {
        (1_000_000_000u64..).find(|&p| p % 9 == class && is_prime_u64(p)).unwrap()
    }

    /// prod (X - r) modulo the small prime p, ascending.
    fn product<'a>(ring: &'a MontgomeryRepr, roots: &[u64]) -> Poly<'a> {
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
        let mut rng = Rng::from_seed(11);
        // n = 1 mod 3 with every 3-adic valuation of n - 1 (1, 4, 7 mod 9), n = 2, 5 mod 9 (cube roots
        // in F_(n^2)), and n = 8 mod 9, where the radicals are refused and the generic method
        // takes degrees 3 and 4 as well
        let mut radical_paths = 0;
        for class in [1u64, 2, 4, 5, 7, 8] {
            let p = prime_in_class(class);
            let ring = MontgomeryRepr::new(UBig::from(p));
            for degree in 1..=9usize {
                for _ in 0..12 {
                    let roots: Vec<u64> = (0..degree).map(|_| rng.next_u64() % p).collect();
                    let f = product(&ring, &roots);
                    let root = poly_root(&ring, &f, &mut rng).unwrap();
                    assert!(evaluate(&ring, &f, &ring.reduce(root)).is_zero(), "p = {p}, degree {degree}");
                    if degree <= 4 {
                        radical_paths += 1;
                    }
                }
            }
        }
        assert!(radical_paths > 200);
    }

    #[test]
    fn roots_of_hilbert_class_polynomials_modulo_n() {
        let mut rng = Rng::from_seed(5);
        let data = crate::classpoly::ClassData::new();
        for (d, y, start) in [(-23i64, 40u64, 1u64), (-47, 10, 21), (-71, 6, 2001), (-79, 4, 1001), (-239, 2, 10_000_001)] {
            let n = crate::testutil::splitting_prime(d, y, start);
            let ring = MontgomeryRepr::new(n.clone());
            let h = data.hilbert(d).unwrap();
            let f: Poly<'_> = crate::poly::monic_mod(&ring, &h).unwrap();
            assert_eq!(f.len() - 1, crate::qfb::reduced_forms(d).len());
            // every root is a root of H_D modulo n
            for _ in 0..3 {
                let root = poly_root(&ring, &f, &mut rng).unwrap();
                assert!(evaluate(&ring, &f, &ring.reduce(root)).is_zero(), "D = {d}");
            }
        }
    }

    #[test]
    fn a_polynomial_without_roots_is_reported() {
        let mut rng = Rng::from_seed(3);
        // x^2 + 1 over p = 3 (mod 4) has no root
        let ring = MontgomeryRepr::new(UBig::from(1_000_000_007u64));
        let f: Poly<'_> = vec![ring.reduce(1u8), ring.reduce(0u8), ring.reduce(1u8)];
        assert_eq!(poly_root(&ring, &f, &mut rng), Err(RootError::NotFound));
        let constant: Poly<'_> = vec![ring.reduce(1u8)];
        assert_eq!(poly_root(&ring, &constant, &mut rng), Err(RootError::NotFound));
    }
}
